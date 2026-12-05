// SPDX-License-Identifier: AGPL-3.0-or-later
package com.moxie.vision;

import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.URI;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.time.Instant;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;

/**
 * A small internal HTTP service that runs two open models on pictures it is given as raw pixels. It never receives
 * image files (nothing to parse), keeps nothing, and makes no network calls of its own.
 *
 * <pre>
 *   GET  /health                               200 when both models are loaded
 *   POST /v1/detect?size=S[&min=M][&classes=..] body: S*S*3 bytes RGB -> NudeNet anchors (JSON)
 *   POST /v1/embed                             body: 224*224*3 bytes RGB -> SigLIP2 image embedding (JSON)
 *   POST /v1/frames?count=N[&max=M]            body: a video file -> N still frames as JPEG (JSON, base64)
 * </pre>
 *
 * Settings (environment): VISION_MODELS (directory, default /models), VISION_PORT (8090), VISION_BIND (0.0.0.0),
 * VISION_THREADS (CPU threads per inference, 1), VISION_CONCURRENCY (inferences at once, 2), VISION_FFMPEG and
 * VISION_FFPROBE (ffmpeg, ffprobe), VISION_MAX_VIDEO_MB (100), VISION_MAX_VIDEO_SECONDS (300), VISION_WORK (/tmp).
 * Videos are the only files it reads: see {@link Frames} for how ffmpeg is fenced in.
 */
public final class VisionServer {

    private static final long WAIT_FOR_SLOT_SECONDS = 10;
    private static final float DEFAULT_MIN = 0.1f;
    private static final int DEFAULT_FRAMES = 5;
    private static final int DEFAULT_FRAME_SIDE = 1280;
    private static final long PROCESS_SECONDS = 20;

    /** Video frames: what ffmpeg needs and the limits on what it is given. */
    record VideoSettings(boolean available, String ffmpeg, String ffprobe, long maxBytes, double maxSeconds,
                         Path work) {
        static VideoSettings off() {
            return new VideoSettings(false, "ffmpeg", "ffprobe", 0, 0, Path.of(System.getProperty("java.io.tmpdir")));
        }
    }

    private final Detector detector;
    private final Embedder embedder;
    private final Semaphore slots;
    private final Semaphore frameSlots = new Semaphore(1, true); // one video at a time: decoding is the heavy part
    private final VideoSettings video;
    private final Map<String, String> fingerprints;
    private final AtomicLong served = new AtomicLong();
    private final AtomicLong failed = new AtomicLong();
    private final Instant started = Instant.now();

    VisionServer(Detector detector, Embedder embedder, int concurrency, Map<String, String> fingerprints) {
        this(detector, embedder, concurrency, fingerprints, VideoSettings.off());
    }

    VisionServer(Detector detector, Embedder embedder, int concurrency, Map<String, String> fingerprints,
                 VideoSettings video) {
        this.detector = detector;
        this.embedder = embedder;
        this.slots = new Semaphore(concurrency, true);
        this.fingerprints = fingerprints;
        this.video = video;
    }

    public static void main(String[] args) throws Exception {
        Path models = Path.of(env("VISION_MODELS", "/models"));
        int port = Integer.parseInt(env("VISION_PORT", "8090"));
        String bind = env("VISION_BIND", "0.0.0.0");
        int threads = Integer.parseInt(env("VISION_THREADS", "1"));
        int concurrency = Integer.parseInt(env("VISION_CONCURRENCY", "2"));

        log("Verifying models in " + models);
        Path nudenet = ModelFile.NUDENET.verifiedIn(models);
        Path siglip = ModelFile.SIGLIP2.verifiedIn(models);
        OrtEnvironment env = OrtEnvironment.getEnvironment();
        // ONNX Runtime 1.32 sends usage telemetry to Microsoft unless told not to (ORT_DISABLE_TELEMETRY=1 in compose
        // stops it before the library starts; there is no network here either).
        env.setTelemetry(false);
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();
        options.setIntraOpNumThreads(threads);
        options.setInterOpNumThreads(1);
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT);
        Detector detector = new Detector(env, nudenet, options);
        Embedder embedder = new Embedder(env, siglip, options);
        Path work = Path.of(env("VISION_WORK", System.getProperty("java.io.tmpdir")));
        String ffmpeg = env("VISION_FFMPEG", "ffmpeg");
        String ffprobe = env("VISION_FFPROBE", "ffprobe");
        boolean framesOn = Frames.available(ffmpeg, ffprobe, work);
        VideoSettings video = new VideoSettings(framesOn, ffmpeg, ffprobe,
                Long.parseLong(env("VISION_MAX_VIDEO_MB", "100")) * 1024 * 1024,
                Double.parseDouble(env("VISION_MAX_VIDEO_SECONDS", "300")), work);
        log(framesOn ? "Video frames on (ffmpeg found)" : "Video frames OFF: ffmpeg/ffprobe not found");
        VisionServer vision = new VisionServer(detector, embedder, concurrency, Map.of(
                "nudenet", ModelFile.NUDENET.sha256().substring(0, 12),
                "siglip2", ModelFile.SIGLIP2.sha256().substring(0, 12)), video);

        HttpServer server = HttpServer.create(new InetSocketAddress(bind, port), 32);
        ExecutorService pool = Executors.newFixedThreadPool(Math.max(2, concurrency * 2));
        server.setExecutor(pool);
        server.createContext("/", vision::handle);
        server.start();
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
            log("Stopping");
            server.stop(2);
            pool.shutdown();
            try {
                detector.close();
                embedder.close();
            } catch (Exception ignored) {
                // exiting anyway
            }
        }));
        log("Ready on " + bind + ":" + port + " (threads per inference " + threads + ", at once " + concurrency + ")");
    }

    void handle(HttpExchange exchange) {
        try {
            URI uri = exchange.getRequestURI();
            String path = uri.getPath();
            String method = exchange.getRequestMethod();
            switch (path) {
                case "/health" -> {
                    if ("HEAD".equals(method)) { // container health checks (wget --spider)
                        exchange.sendResponseHeaders(200, -1);
                        return;
                    }
                    if (!"GET".equals(method)) {
                        reply(exchange, 405, "{\"error\":\"method\"}");
                        return;
                    }
                    reply(exchange, 200, health());
                }
                case "/v1/detect" -> {
                    if (!"POST".equals(method)) {
                        reply(exchange, 405, "{\"error\":\"method\"}");
                        return;
                    }
                    detect(exchange, query(uri.getRawQuery()));
                }
                case "/v1/embed" -> {
                    if (!"POST".equals(method)) {
                        reply(exchange, 405, "{\"error\":\"method\"}");
                        return;
                    }
                    embed(exchange);
                }
                case "/v1/frames" -> {
                    if (!"POST".equals(method)) {
                        reply(exchange, 405, "{\"error\":\"method\"}");
                        return;
                    }
                    frames(exchange, query(uri.getRawQuery()));
                }
                default -> reply(exchange, 404, "{\"error\":\"not found\"}");
            }
        } catch (BadRequest e) {
            failed.incrementAndGet();
            replyQuietly(exchange, e.status, "{\"error\":" + Json.string(e.getMessage()) + "}");
        } catch (Exception | LinkageError e) {
            failed.incrementAndGet();
            log("Failed: " + e);
            replyQuietly(exchange, 500, "{\"error\":\"internal\"}");
        } finally {
            exchange.close(); // after the reply: closing first would drop it
        }
    }

    /** An error reply; nothing more to do if the client is gone or a reply was already started. */
    private static void replyQuietly(HttpExchange exchange, int status, String json) {
        try {
            reply(exchange, status, json);
        } catch (IOException | RuntimeException ignored) {
            // the connection is closed with the exchange
        }
    }

    private void detect(HttpExchange exchange, Map<String, String> query) throws Exception {
        int size = parseInt(query.get("size"), "size");
        if (!Detector.validSize(size)) {
            throw new BadRequest(400, "size must be a multiple of " + Detector.STRIDE + " between "
                    + Detector.MIN_SIZE + " and " + Detector.MAX_SIZE);
        }
        float min = query.containsKey("min") ? parseFloat(query.get("min"), "min") : DEFAULT_MIN;
        if (!(min >= 0.01f && min <= 1f)) {
            throw new BadRequest(400, "min must be between 0.01 and 1");
        }
        int[] classes = classes(query.get("classes"));
        byte[] rgb = body(exchange, 3 * size * size);
        List<Detector.Anchor> anchors = inSlot(() -> detector.detect(rgb, size, min, classes));
        StringBuilder json = new StringBuilder(64 + anchors.size() * 200);
        json.append("{\"size\":").append(size).append(",\"anchors\":[");
        for (int i = 0; i < anchors.size(); i++) {
            Detector.Anchor a = anchors.get(i);
            json.append(i == 0 ? "[" : ",[");
            Json.floats(json, a.box());
            json.append(',');
            Json.floats(json, a.scores());
            json.append(']');
        }
        json.append("]}");
        served.incrementAndGet();
        reply(exchange, 200, json.toString());
    }

    private void embed(HttpExchange exchange) throws Exception {
        byte[] rgb = body(exchange, 3 * Embedder.SIZE * Embedder.SIZE);
        float[] embedding = inSlot(() -> embedder.embed(rgb));
        StringBuilder json = new StringBuilder(embedding.length * 14 + 32);
        json.append("{\"embedding\":[");
        Json.floats(json, embedding);
        json.append("]}");
        served.incrementAndGet();
        reply(exchange, 200, json.toString());
    }

    /** Still frames of a video: probed and fenced in by {@link Frames}, kept only while this request runs. */
    private void frames(HttpExchange exchange, Map<String, String> query) throws Exception {
        if (!video.available()) {
            throw new BadRequest(501, "video frames unavailable");
        }
        int count = query.containsKey("count") ? parseInt(query.get("count"), "count") : DEFAULT_FRAMES;
        if (count < 1 || count > Frames.MAX_COUNT) {
            throw new BadRequest(400, "count must be between 1 and " + Frames.MAX_COUNT);
        }
        int maxSide = query.containsKey("max") ? parseInt(query.get("max"), "max") : DEFAULT_FRAME_SIDE;
        if (maxSide < 160 || maxSide > 2048) {
            throw new BadRequest(400, "max must be between 160 and 2048");
        }
        long length = declaredLength(exchange);
        if (length <= 0) {
            throw new BadRequest(400, "empty body");
        }
        if (length > video.maxBytes()) {
            throw new BadRequest(413, "video larger than " + video.maxBytes() + " bytes");
        }
        if (!frameSlots.tryAcquire(WAIT_FOR_SLOT_SECONDS, TimeUnit.SECONDS)) {
            throw new BadRequest(503, "busy");
        }
        Path work = null;
        try {
            work = java.nio.file.Files.createTempDirectory(video.work(), "frames-");
            Path file = work.resolve("video");
            copyExactly(exchange.getRequestBody(), file, length);
            Frames.Probe probe;
            List<Frames.Frame> frames;
            try {
                probe = Frames.probe(video.ffprobe(), file, work, PROCESS_SECONDS, video.maxSeconds());
                frames = Frames.extract(video.ffmpeg(), file, probe, count, maxSide, work, PROCESS_SECONDS);
            } catch (Frames.Unreadable e) {
                throw new BadRequest(422, e.getMessage());
            }
            StringBuilder json = new StringBuilder(256 + frames.size() * 200_000);
            json.append("{\"codec\":").append(Json.string(probe.codec()))
                    .append(",\"width\":").append(probe.width()).append(",\"height\":").append(probe.height())
                    .append(",\"duration\":").append(String.format(java.util.Locale.ROOT, "%.3f", probe.duration()))
                    .append(",\"frames\":[");
            java.util.Base64.Encoder base64 = java.util.Base64.getEncoder();
            for (int i = 0; i < frames.size(); i++) {
                Frames.Frame f = frames.get(i);
                json.append(i == 0 ? "" : ",").append("{\"t\":")
                        .append(String.format(java.util.Locale.ROOT, "%.3f", f.time()))
                        .append(",\"jpeg\":\"").append(base64.encodeToString(f.jpeg())).append("\"}");
            }
            json.append("]}");
            served.incrementAndGet();
            reply(exchange, 200, json.toString());
        } finally {
            frameSlots.release();
            deleteQuietly(work);
        }
    }

    private static long declaredLength(HttpExchange exchange) {
        String declared = exchange.getRequestHeaders().getFirst("Content-Length");
        if (declared == null) {
            throw new BadRequest(411, "Content-Length required");
        }
        try {
            return Long.parseLong(declared.trim());
        } catch (NumberFormatException e) {
            throw new BadRequest(400, "bad Content-Length");
        }
    }

    /** Exactly {@code length} bytes of the body into {@code file}; a short body is refused. */
    private static void copyExactly(InputStream in, Path file, long length) throws IOException {
        try (OutputStream out = java.nio.file.Files.newOutputStream(file)) {
            byte[] buffer = new byte[64 * 1024];
            long left = length;
            while (left > 0) {
                int n = in.read(buffer, 0, (int) Math.min(buffer.length, left));
                if (n < 0) {
                    throw new BadRequest(400, "body ended early");
                }
                out.write(buffer, 0, n);
                left -= n;
            }
        }
    }

    private static void deleteQuietly(Path dir) {
        if (dir == null) {
            return;
        }
        try (java.util.stream.Stream<Path> files = java.nio.file.Files.walk(dir)) {
            files.sorted(java.util.Comparator.reverseOrder()).forEach(f -> {
                try {
                    java.nio.file.Files.deleteIfExists(f);
                } catch (IOException ignored) {
                    // tmpfs: gone with the container at worst
                }
            });
        } catch (IOException ignored) {
            // nothing more to do
        }
    }

    private String health() {
        return "{\"status\":\"UP\",\"models\":{\"nudenet\":" + Json.string(fingerprints.get("nudenet"))
                + ",\"siglip2\":" + Json.string(fingerprints.get("siglip2")) + "},\"frames\":" + video.available()
                + ",\"served\":" + served.get()
                + ",\"failed\":" + failed.get() + ",\"since\":" + Json.string(started.toString()) + "}";
    }

    @FunctionalInterface
    interface Inference<T> {
        T run() throws Exception;
    }

    /** At most VISION_CONCURRENCY inferences at once; a request that cannot get a slot in time is told to retry. */
    private <T> T inSlot(Inference<T> work) throws Exception {
        if (!slots.tryAcquire(WAIT_FOR_SLOT_SECONDS, TimeUnit.SECONDS)) {
            throw new BadRequest(503, "busy");
        }
        try {
            return work.run();
        } finally {
            slots.release();
        }
    }

    /** Exactly {@code expected} bytes, declared up front: anything else is refused before it is read. */
    static byte[] body(HttpExchange exchange, int expected) throws IOException {
        String declared = exchange.getRequestHeaders().getFirst("Content-Length");
        if (declared == null) {
            throw new BadRequest(411, "Content-Length required");
        }
        long length;
        try {
            length = Long.parseLong(declared.trim());
        } catch (NumberFormatException e) {
            throw new BadRequest(400, "bad Content-Length");
        }
        if (length != expected) {
            throw new BadRequest(length > expected ? 413 : 400, "body must be exactly " + expected + " bytes");
        }
        InputStream in = exchange.getRequestBody();
        byte[] data = in.readNBytes(expected);
        if (data.length != expected) {
            throw new BadRequest(400, "body ended early");
        }
        return data;
    }

    static int[] classes(String raw) {
        if (raw == null || raw.isBlank()) {
            int[] all = new int[Detector.CLASSES.size()];
            for (int i = 0; i < all.length; i++) {
                all[i] = i;
            }
            return all;
        }
        String[] parts = raw.split(",");
        if (parts.length > Detector.CLASSES.size()) {
            throw new BadRequest(400, "too many classes");
        }
        int[] out = new int[parts.length];
        for (int i = 0; i < parts.length; i++) {
            int c = parseInt(parts[i].trim(), "classes");
            if (c < 0 || c >= Detector.CLASSES.size()) {
                throw new BadRequest(400, "unknown class " + c);
            }
            out[i] = c;
        }
        return out;
    }

    static Map<String, String> query(String raw) {
        Map<String, String> out = new HashMap<>();
        if (raw == null || raw.isEmpty()) {
            return out;
        }
        if (raw.length() > 512) {
            throw new BadRequest(400, "query too long");
        }
        for (String pair : raw.split("&")) {
            int eq = pair.indexOf('=');
            String key = java.net.URLDecoder.decode(eq < 0 ? pair : pair.substring(0, eq), StandardCharsets.UTF_8);
            String value = eq < 0 ? "" : java.net.URLDecoder.decode(pair.substring(eq + 1), StandardCharsets.UTF_8);
            out.put(key, value);
        }
        return out;
    }

    private static int parseInt(String raw, String name) {
        try {
            return Integer.parseInt(raw == null ? "" : raw.trim());
        } catch (NumberFormatException e) {
            throw new BadRequest(400, name + " must be a number");
        }
    }

    private static float parseFloat(String raw, String name) {
        try {
            return Float.parseFloat(raw == null ? "" : raw.trim());
        } catch (NumberFormatException e) {
            throw new BadRequest(400, name + " must be a number");
        }
    }

    private static void reply(HttpExchange exchange, int status, String json) throws IOException {
        if ("HEAD".equals(exchange.getRequestMethod())) {
            exchange.sendResponseHeaders(status, -1);
            return;
        }
        byte[] body = json.getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().set("Content-Type", "application/json");
        exchange.getResponseHeaders().set("Cache-Control", "no-store");
        exchange.sendResponseHeaders(status, body.length);
        try (OutputStream out = exchange.getResponseBody()) {
            out.write(body);
        }
    }

    private static String env(String name, String fallback) {
        String value = System.getenv(name);
        return value == null || value.isBlank() ? fallback : value.trim();
    }

    private static void log(String message) {
        System.err.println(Instant.now() + " moxie-vision: " + message);
    }

    /** A request the service refuses, with the HTTP status to send. */
    static final class BadRequest extends RuntimeException {
        final int status;

        BadRequest(int status, String message) {
            super(message, null, false, false);
            this.status = status;
        }
    }
}
