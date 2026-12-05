// SPDX-License-Identifier: AGPL-3.0-or-later
package com.moxie.vision;

import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Base64;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executors;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Video frames with the real ffmpeg (skipped where it is not installed): ordinary phone videos give upright,
 * downscaled frames from inside the video; everything else ffmpeg could be talked into reading is refused.
 */
class FramesTest {

    @TempDir
    static Path dir;
    static boolean ffmpeg;

    @BeforeAll
    static void needsFfmpeg() {
        ffmpeg = Frames.available("ffmpeg", "ffprobe", dir);
    }

    private static Path make(String name, String... args) throws IOException {
        Path out = dir.resolve(name);
        List<String> command = new ArrayList<>(List.of("ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"));
        command.addAll(List.of(args));
        command.add(out.toString());
        Frames.Result result = Frames.run(command, 60, dir.resolve("make.log"));
        assumeTrue(result.exit() == 0, "this ffmpeg cannot make " + name + ": " + result.output());
        return out;
    }

    private static Path h264(String name, String size, int seconds) throws IOException {
        return make(name, "-f", "lavfi", "-i", "testsrc=size=" + size + ":rate=25:duration=" + seconds,
                "-f", "lavfi", "-i", "sine=frequency=440:duration=" + seconds,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest");
    }

    private static BufferedImage image(byte[] jpeg) throws IOException {
        assertTrue(jpeg.length > 2 && (jpeg[0] & 0xff) == 0xFF && (jpeg[1] & 0xff) == 0xD8, "a JPEG");
        return ImageIO.read(new ByteArrayInputStream(jpeg));
    }

    @Test
    void framesComeFromTheMiddlesOfEqualPartsNeverTheFirstFrame() {
        assertArrayEquals(new double[] {0.4, 1.2, 2.0, 2.8, 3.6}, Frames.times(4.0, 5), 1e-9);
        assertArrayEquals(new double[] {5.0}, Frames.times(10.0, 1), 1e-9);
    }

    @Test
    void aPhoneVideoWithSoundGivesFiveDownscaledFrames() throws Exception {
        assumeTrue(ffmpeg, "ffmpeg not installed");
        Path video = h264("phone.mp4", "1920x1080", 4);

        Frames.Probe probe = Frames.probe("ffprobe", video, dir, 20, 300);
        List<Frames.Frame> frames = Frames.extract("ffmpeg", video, probe, 5, 640, dir, 20);

        assertEquals("h264", probe.codec());
        assertEquals(1920, probe.width());
        assertEquals(4.0, probe.duration(), 0.1);
        assertEquals(5, frames.size());
        assertEquals(0.4, frames.get(0).time(), 0.05);
        BufferedImage first = image(frames.get(0).jpeg());
        assertEquals(640, first.getWidth());
        assertEquals(360, first.getHeight());
        try (var left = Files.list(dir)) {
            assertTrue(left.noneMatch(p -> p.getFileName().toString().startsWith("frame")), "no frame left behind");
        }
    }

    @Test
    void hevcAsIPhonesRecordIsRead() throws Exception {
        assumeTrue(ffmpeg, "ffmpeg not installed");
        Path video = make("iphone.mov", "-f", "lavfi", "-i", "testsrc=size=720x1280:rate=30:duration=3",
                "-c:v", "libx265", "-tag:v", "hvc1", "-pix_fmt", "yuv420p", "-x265-params", "log-level=error");

        Frames.Probe probe = Frames.probe("ffprobe", video, dir, 20, 300);
        List<Frames.Frame> frames = Frames.extract("ffmpeg", video, probe, 3, 1280, dir, 20);

        assertEquals("hevc", probe.codec());
        assertEquals(3, frames.size());
        BufferedImage frame = image(frames.get(1).jpeg());
        assertEquals(720, frame.getWidth(), "small enough: not upscaled");
        assertEquals(1280, frame.getHeight());
    }

    @Test
    void playlistsConcatListsAndImagesAreRefusedBeforeAnythingIsDecoded() throws Exception {
        assumeTrue(ffmpeg, "ffmpeg not installed");
        h264("target.mp4", "320x240", 2);
        Path hls = dir.resolve("hls");
        Files.writeString(hls, "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2,\ntarget.mp4\n#EXT-X-ENDLIST\n");
        Path concat = dir.resolve("concat");
        Files.writeString(concat, "ffconcat version 1.0\nfile 'target.mp4'\n");
        Path png = make("still.png", "-f", "lavfi", "-i", "testsrc=size=320x240", "-frames:v", "1");
        Path junk = dir.resolve("junk");
        Files.write(junk, "not a video at all".getBytes(StandardCharsets.UTF_8));

        for (Path file : List.of(hls, concat, png, junk)) {
            assertThrows(Frames.Unreadable.class, () -> Frames.probe("ffprobe", file, dir, 20, 300),
                    file.getFileName().toString());
        }
    }

    @Test
    void otherCodecsLongVideosAndHugePicturesAreRefused() throws Exception {
        assumeTrue(ffmpeg, "ffmpeg not installed");
        Path mjpeg = make("mjpeg.mov", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=1", "-c:v", "mjpeg");
        Path normal = h264("long.mp4", "320x240", 3);
        Path huge = make("huge.mp4", "-f", "lavfi", "-i", "color=c=gray:size=4128x64:rate=1:duration=1",
                "-c:v", "libx264", "-pix_fmt", "yuv420p");

        Frames.Unreadable codec = assertThrows(Frames.Unreadable.class, () -> Frames.probe("ffprobe", mjpeg, dir, 20, 300));
        assertTrue(codec.getMessage().contains("codec"));
        assertThrows(Frames.Unreadable.class, () -> Frames.probe("ffprobe", normal, dir, 20, 2.0), "over the length limit");
        assertThrows(Frames.Unreadable.class, () -> Frames.probe("ffprobe", huge, dir, 20, 300), "over 4096 px");
    }

    @Test
    void aHangingProcessIsKilledAtItsTimeLimit() throws Exception {
        long start = System.nanoTime();
        Frames.Result result = Frames.run(List.of("sleep", "30"), 1, dir.resolve("sleep.log"));
        long ms = (System.nanoTime() - start) / 1_000_000;
        assertEquals(-1, result.exit());
        assertTrue(ms < 8000, "stopped after about a second, took " + ms + " ms");
    }

    @Test
    void theEndpointAnswersFramesAndRefusesWhatItShould() throws Exception {
        assumeTrue(ffmpeg, "ffmpeg not installed");
        byte[] video = Files.readAllBytes(h264("endpoint.mp4", "640x360", 2));
        Path work = Files.createDirectories(dir.resolve("work"));
        VisionServer.VideoSettings on = new VisionServer.VideoSettings(true, "ffmpeg", "ffprobe", 5_000_000, 300, work);
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.setExecutor(Executors.newFixedThreadPool(2));
        VisionServer vision = new VisionServer(null, null, 1, Map.of("nudenet", "x", "siglip2", "y"), on);
        server.createContext("/", vision::handle);
        server.start();
        HttpClient client = HttpClient.newHttpClient();
        String base = "http://127.0.0.1:" + server.getAddress().getPort();
        try {
            HttpResponse<String> ok = client.send(HttpRequest.newBuilder(URI.create(base + "/v1/frames?count=3&max=320"))
                    .POST(HttpRequest.BodyPublishers.ofByteArray(video)).build(), HttpResponse.BodyHandlers.ofString());
            assertEquals(200, ok.statusCode(), ok.body());
            Matcher jpegs = Pattern.compile("\"jpeg\":\"([A-Za-z0-9+/=]+)\"").matcher(ok.body());
            int count = 0;
            while (jpegs.find()) {
                assertEquals(320, image(Base64.getDecoder().decode(jpegs.group(1))).getWidth());
                count++;
            }
            assertEquals(3, count);
            assertTrue(ok.body().contains("\"codec\":\"h264\""));
            try (var left = Files.list(work)) {
                assertEquals(0, left.count(), "the request's files are gone");
            }

            HttpResponse<String> junk = client.send(HttpRequest.newBuilder(URI.create(base + "/v1/frames"))
                    .POST(HttpRequest.BodyPublishers.ofString("#EXTM3U\n")).build(), HttpResponse.BodyHandlers.ofString());
            assertEquals(422, junk.statusCode());
            HttpResponse<String> big = client.send(HttpRequest.newBuilder(URI.create(base + "/v1/frames"))
                    .POST(HttpRequest.BodyPublishers.ofByteArray(new byte[5_000_001])).build(),
                    HttpResponse.BodyHandlers.ofString());
            assertEquals(413, big.statusCode());
            HttpResponse<String> tooMany = client.send(HttpRequest.newBuilder(URI.create(base + "/v1/frames?count=9"))
                    .POST(HttpRequest.BodyPublishers.ofByteArray(video)).build(), HttpResponse.BodyHandlers.ofString());
            assertEquals(400, tooMany.statusCode());
            HttpResponse<String> health = client.send(HttpRequest.newBuilder(URI.create(base + "/health")).build(),
                    HttpResponse.BodyHandlers.ofString());
            assertTrue(health.body().contains("\"frames\":true"));
        } finally {
            server.stop(0);
        }

        VisionServer off = new VisionServer(null, null, 1, Map.of("nudenet", "x", "siglip2", "y"));
        HttpServer offServer = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        offServer.createContext("/", off::handle);
        offServer.start();
        try {
            HttpResponse<String> none = client.send(HttpRequest.newBuilder(
                    URI.create("http://127.0.0.1:" + offServer.getAddress().getPort() + "/v1/frames"))
                    .POST(HttpRequest.BodyPublishers.ofByteArray(video)).build(), HttpResponse.BodyHandlers.ofString());
            assertEquals(501, none.statusCode(), "without ffmpeg the API falls back to the cover");
        } finally {
            offServer.stop(0);
        }
    }
}
