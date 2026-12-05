// SPDX-License-Identifier: AGPL-3.0-or-later
package com.moxie.vision;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.TimeUnit;

/**
 * Still frames from a video, with ffmpeg run as a separate process: a decoder that crashes or hangs takes only that
 * process with it, and every process has a hard time limit. The file is probed first and refused unless it is an
 * ordinary MP4/MOV or Matroska/WebM video of a sane size and length. Only the file protocol, those demuxers and
 * common video decoders are allowed, so playlists, network protocols and other ways of making ffmpeg read anything
 * but this one file are refused.
 */
final class Frames {

    static final String PROTOCOLS = "file";
    static final String FORMATS = "mov,mp4,matroska,webm";
    /** Stream codecs accepted from the probe. */
    static final Set<String> CODECS = Set.of("h264", "hevc", "mpeg4", "vp8", "vp9", "av1");
    /** Decoders ffmpeg may open for them (software decoders of the codecs above). */
    static final String DECODERS = "h264,hevc,mpeg4,vp8,vp9,libvpx,libvpx-vp9,libdav1d,libaom-av1,av1";
    static final int MAX_SIDE_IN = 4096;
    static final int MAX_COUNT = 8;
    private static final int MAX_OUTPUT = 64 * 1024;

    private Frames() {
    }

    /** What the probe found: the first video stream and the container's duration in seconds. */
    record Probe(String codec, int width, int height, double duration) {
    }

    /** One frame: its time in the video (seconds) and the picture as JPEG. */
    record Frame(double time, byte[] jpeg) {
    }

    /** A video this service will not read; the caller gets 422. */
    static final class Unreadable extends Exception {
        Unreadable(String message) {
            super(message, null, false, false);
        }
    }

    /** ffmpeg and ffprobe are installed and answer. */
    static boolean available(String ffmpeg, String ffprobe, Path work) {
        try {
            return run(List.of(ffmpeg, "-hide_banner", "-version"), 10, work.resolve("version.log")).exit == 0
                    && run(List.of(ffprobe, "-hide_banner", "-version"), 10, work.resolve("version.log")).exit == 0;
        } catch (IOException e) {
            return false;
        }
    }

    static Probe probe(String ffprobe, Path video, Path work, long timeoutSeconds, double maxSeconds)
            throws IOException, Unreadable {
        Result result = run(List.of(ffprobe, "-hide_banner", "-v", "error",
                "-protocol_whitelist", PROTOCOLS, "-format_whitelist", FORMATS,
                "-select_streams", "v:0", "-show_entries", "stream=codec_name,width,height:format=duration",
                "-of", "default=noprint_wrappers=1", video.toString()), timeoutSeconds, work.resolve("probe.log"));
        if (result.exit != 0) {
            throw new Unreadable("not a video this service reads");
        }
        String codec = null;
        int width = 0;
        int height = 0;
        double duration = Double.NaN;
        for (String line : result.output.split("\n")) {
            int eq = line.indexOf('=');
            if (eq < 0) {
                continue;
            }
            String key = line.substring(0, eq).trim();
            String value = line.substring(eq + 1).trim();
            try {
                switch (key) {
                    case "codec_name" -> codec = codec == null ? value.toLowerCase(Locale.ROOT) : codec;
                    case "width" -> width = width == 0 ? Integer.parseInt(value) : width;
                    case "height" -> height = height == 0 ? Integer.parseInt(value) : height;
                    case "duration" -> duration = Double.parseDouble(value);
                    default -> { }
                }
            } catch (NumberFormatException ignored) {
                // "N/A": left unset and refused below
            }
        }
        if (codec == null || !CODECS.contains(codec)) {
            throw new Unreadable("no video stream in an allowed codec");
        }
        if (width <= 0 || height <= 0 || width > MAX_SIDE_IN || height > MAX_SIDE_IN) {
            throw new Unreadable("video size not allowed");
        }
        if (!(duration > 0) || duration > maxSeconds) {
            throw new Unreadable("video length not allowed");
        }
        return new Probe(codec, width, height, duration);
    }

    /** Frame times: the middles of {@code count} equal parts, so never the very first frame (the checked cover). */
    static double[] times(double duration, int count) {
        double[] out = new double[count];
        for (int i = 0; i < count; i++) {
            out[i] = duration * (i + 0.5) / count;
        }
        return out;
    }

    static List<Frame> extract(String ffmpeg, Path video, Probe probe, int count, int maxSide, Path work,
                               long timeoutSeconds) throws IOException, Unreadable {
        List<Frame> frames = new ArrayList<>(count);
        String scale = "scale=w='min(" + maxSide + ",iw)':h='min(" + maxSide + ",ih)'"
                + ":force_original_aspect_ratio=decrease";
        for (double time : times(probe.duration(), count)) {
            Path out = work.resolve("frame.jpg");
            Files.deleteIfExists(out);
            Result result = run(List.of(ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                    "-protocol_whitelist", PROTOCOLS, "-format_whitelist", FORMATS, "-codec_whitelist", DECODERS,
                    "-threads", "1", "-ss", String.format(Locale.ROOT, "%.3f", time), "-i", video.toString(),
                    "-map", "0:v:0", "-an", "-sn", "-dn", "-frames:v", "1", "-vf", scale,
                    "-q:v", "3", "-f", "image2", "-update", "1", "-y", out.toString()),
                    timeoutSeconds, work.resolve("ffmpeg.log"));
            if (result.exit == 0 && Files.isRegularFile(out) && Files.size(out) > 0) {
                frames.add(new Frame(time, Files.readAllBytes(out)));
            }
            Files.deleteIfExists(out);
        }
        if (frames.isEmpty()) {
            throw new Unreadable("no frame could be read");
        }
        return frames;
    }

    record Result(int exit, String output) {
    }

    /**
     * Runs a process with a hard time limit. Its output (stdout and stderr) goes to {@code log}, so a chatty process
     * can never block on a full pipe; the first 64 KB are returned.
     */
    static Result run(List<String> command, long timeoutSeconds, Path log) throws IOException {
        Files.deleteIfExists(log);
        Process process = new ProcessBuilder(command).redirectErrorStream(true)
                .redirectOutput(log.toFile()).redirectInput(ProcessBuilder.Redirect.from(nullDevice())).start();
        try {
            if (!process.waitFor(timeoutSeconds, TimeUnit.SECONDS)) {
                process.destroyForcibly();
                process.waitFor(5, TimeUnit.SECONDS);
                return new Result(-1, "timed out");
            }
        } catch (InterruptedException e) {
            process.destroyForcibly();
            Thread.currentThread().interrupt();
            return new Result(-1, "interrupted");
        }
        String output;
        try (InputStream in = Files.newInputStream(log)) {
            output = new String(in.readNBytes(MAX_OUTPUT), StandardCharsets.UTF_8);
        } finally {
            Files.deleteIfExists(log);
        }
        return new Result(process.exitValue(), output);
    }

    private static java.io.File nullDevice() {
        return new java.io.File(System.getProperty("os.name", "").startsWith("Windows") ? "NUL" : "/dev/null");
    }
}
