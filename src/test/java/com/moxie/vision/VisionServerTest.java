// SPDX-License-Identifier: AGPL-3.0-or-later
package com.moxie.vision;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Input checks and output selection; no model needed. */
class VisionServerTest {

    @Test
    void onlyStrideAlignedSizesInRangeAreAccepted() {
        assertTrue(Detector.validSize(320));
        assertTrue(Detector.validSize(480));
        assertTrue(Detector.validSize(640));
        assertTrue(!Detector.validSize(448 + 1));
        assertTrue(!Detector.validSize(128));
        assertTrue(!Detector.validSize(672));
    }

    @Test
    void classesDefaultToAllAndRejectUnknownOnes() {
        assertEquals(18, VisionServer.classes(null).length);
        assertArrayEquals(new int[] {3, 4, 6, 14}, VisionServer.classes("3,4,6,14"));
        VisionServer.BadRequest e = assertThrows(VisionServer.BadRequest.class, () -> VisionServer.classes("3,18"));
        assertEquals(400, e.status);
        assertThrows(VisionServer.BadRequest.class, () -> VisionServer.classes("x"));
        assertThrows(VisionServer.BadRequest.class, () -> VisionServer.classes("0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,1"));
    }

    @Test
    void queryParsingIsBoundedAndDecoded() {
        Map<String, String> q = VisionServer.query("size=480&min=0.1&classes=3%2C4");
        assertEquals("480", q.get("size"));
        assertEquals("3,4", q.get("classes"));
        assertThrows(VisionServer.BadRequest.class, () -> VisionServer.query("a=" + "x".repeat(600)));
    }

    @Test
    void anchorsAreFilteredByTheRequestedClassesAndOrderedBestFirst() {
        int anchors = 3;
        int rows = 4 + Detector.CLASSES.size();
        float[] values = new float[rows * anchors];
        // anchor 0: banned class 3 at 0.4; anchor 1: only a face (class 1) at 0.9; anchor 2: class 14 at 0.7
        set(values, anchors, 0, 10, 20, 30, 40);
        values[(4 + 3) * anchors] = 0.4f;
        values[(4 + 1) * anchors + 1] = 0.9f;
        values[(4 + 14) * anchors + 2] = 0.7f;
        List<Detector.Anchor> picked = Detector.select(values, anchors, 0.1f, new int[] {3, 4, 6, 14}, 300);
        assertEquals(2, picked.size(), "the face-only anchor is not requested");
        assertEquals(0.7f, picked.get(0).scores()[14]);
        assertEquals(0.4f, picked.get(1).scores()[3]);
        assertArrayEquals(new float[] {10, 20, 30, 40}, picked.get(1).box());
        assertEquals(18, picked.get(0).scores().length);
        assertEquals(0, Detector.select(values, anchors, 0.95f, new int[] {1}, 300).size());
    }

    @Test
    void theCapIsPerClassSoOneBusyClassCannotPushAnotherOut() {
        int anchors = 5;
        int rows = 4 + Detector.CLASSES.size();
        float[] values = new float[rows * anchors];
        for (int a = 0; a < 4; a++) {
            values[(4 + 14) * anchors + a] = 0.9f - a * 0.01f; // four strong genital anchors
        }
        values[(4 + 3) * anchors + 4] = 0.2f;                 // one weaker breast anchor
        List<Detector.Anchor> picked = Detector.select(values, anchors, 0.1f, new int[] {3, 14}, 2);
        assertEquals(3, picked.size(), "two best genital anchors and the breast one");
        assertEquals(0.2f, picked.get(2).scores()[3]);
        assertEquals(0.9f, picked.get(0).scores()[14]);
    }

    private static void set(float[] values, int anchors, int anchor, float... box) {
        for (int r = 0; r < 4; r++) {
            values[r * anchors + anchor] = box[r];
        }
    }

    @Test
    void pixelsArePlanarAndScaled() {
        byte[] rgb = {(byte) 255, 0, 10, 20, (byte) 128, 30};
        float[] planar = Pixels.planar(rgb, 2, 1, v -> v / 255f);
        assertArrayEquals(new float[] {1f, 20 / 255f, 0f, 128 / 255f, 10 / 255f, 30 / 255f}, planar);
        assertThrows(IllegalArgumentException.class, () -> Pixels.planar(new byte[5], 2, 1, v -> v));
    }

    @Test
    void floatsKeepFullPrecisionAndStringsAreEscaped() {
        StringBuilder out = new StringBuilder();
        Json.floats(out, new float[] {0.14999999f, 1f});
        assertEquals("0.14999999,1.0", out.toString());
        assertThrows(IllegalStateException.class, () -> Json.floats(new StringBuilder(), new float[] {Float.NaN}));
        assertEquals(0.14999999f, Float.parseFloat(out.toString().split(",")[0]));
        assertEquals("\"a\\\"b\\u000a\"", Json.string("a\"b\n"));
    }

    @Test
    void aModelFileMustMatchItsPinnedHash(@TempDir Path dir) throws IOException {
        Files.writeString(dir.resolve("m.onnx"), "model");
        String hash = ModelFile.sha256(dir.resolve("m.onnx"));
        assertEquals(dir.resolve("m.onnx"), new ModelFile("m.onnx", hash).verifiedIn(dir));
        IOException e = assertThrows(IOException.class, () -> new ModelFile("m.onnx", "0".repeat(64)).verifiedIn(dir));
        assertTrue(e.getMessage().contains("not the reviewed model"));
    }
}
