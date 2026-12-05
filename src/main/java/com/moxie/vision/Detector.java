// SPDX-License-Identifier: AGPL-3.0-or-later
package com.moxie.vision;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.nio.FloatBuffer;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;

/**
 * NudeNet's detector, unmodified. Input: a square RGB picture (the caller letterboxes it), values 0-1. Output: for
 * every anchor, a box (centre x, centre y, width, height, in input pixels) and 18 class scores.
 */
final class Detector implements AutoCloseable {

    /** NudeNet's classes, in model output order. */
    static final List<String> CLASSES = List.of("FEMALE_GENITALIA_COVERED", "FACE_FEMALE", "BUTTOCKS_EXPOSED",
            "FEMALE_BREAST_EXPOSED", "FEMALE_GENITALIA_EXPOSED", "MALE_BREAST_EXPOSED", "ANUS_EXPOSED", "FEET_EXPOSED",
            "BELLY_COVERED", "FEET_COVERED", "ARMPITS_COVERED", "ARMPITS_EXPOSED", "FACE_MALE", "BELLY_EXPOSED",
            "MALE_GENITALIA_EXPOSED", "ANUS_COVERED", "FEMALE_BREAST_COVERED", "BUTTOCKS_COVERED");
    static final int MIN_SIZE = 160;
    static final int MAX_SIZE = 640;
    static final int STRIDE = 32;
    /**
     * Anchors returned at most per requested class (its best ones), so one class with many anchors on a big region
     * never pushes another class's anchors out.
     */
    static final int MAX_PER_CLASS = 300;

    /** One anchor: {@code box} = centre x, centre y, width, height (input pixels); {@code scores} = 18 classes. */
    record Anchor(float[] box, float[] scores) {
    }

    private final OrtEnvironment env;
    private final OrtSession session;
    private final String input;

    Detector(OrtEnvironment env, Path model, OrtSession.SessionOptions options) throws OrtException {
        this.env = env;
        this.session = env.createSession(model.toString(), options);
        this.input = session.getInputNames().iterator().next();
    }

    static boolean validSize(int size) {
        return size >= MIN_SIZE && size <= MAX_SIZE && size % STRIDE == 0;
    }

    /** Anchors whose best score among {@code classes} is at least {@code min}. */
    List<Anchor> detect(byte[] rgb, int size, float min, int[] classes) throws OrtException {
        float[] chw = Pixels.planar(rgb, size, size, v -> v / 255f);
        try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(chw), new long[] {1, 3, size, size});
             OrtSession.Result result = session.run(Map.of(input, tensor))) {
            OnnxTensor out = (OnnxTensor) result.get(0);
            long[] shape = out.getInfo().getShape();
            if (shape.length != 3 || shape[0] != 1 || shape[1] != 4 + CLASSES.size()) {
                throw new IllegalStateException("Unexpected detector output " + java.util.Arrays.toString(shape));
            }
            int anchors = (int) shape[2];
            float[] values = new float[(int) (shape[1] * anchors)];
            out.getFloatBuffer().get(values);
            return select(values, anchors, min, classes, MAX_PER_CLASS);
        }
    }

    /**
     * {@code values}: the output laid out as (4 + 18) rows of {@code anchors} values. Keeps, for each of
     * {@code classes}, its best anchors scoring at least {@code min} (at most {@code perClass}); returns them once
     * each, by their best requested score, best first (ties keep the model's order).
     */
    static List<Anchor> select(float[] values, int anchors, float min, int[] classes, int perClass) {
        int rows = 4 + CLASSES.size();
        java.util.BitSet chosen = new java.util.BitSet(anchors);
        for (int c : classes) {
            int base = (4 + c) * anchors;
            List<Integer> hits = new ArrayList<>();
            for (int a = 0; a < anchors; a++) {
                if (values[base + a] >= min) {
                    hits.add(a);
                }
            }
            hits.sort(Comparator.comparingDouble((Integer a) -> values[base + a]).reversed());
            hits.subList(0, Math.min(perClass, hits.size())).forEach(chosen::set);
        }
        List<float[]> picked = new ArrayList<>();
        for (int a = chosen.nextSetBit(0); a >= 0; a = chosen.nextSetBit(a + 1)) {
            float best = Float.NEGATIVE_INFINITY;
            for (int c : classes) {
                best = Math.max(best, values[(4 + c) * anchors + a]);
            }
            float[] row = new float[rows + 1];
            for (int r = 0; r < rows; r++) {
                row[r] = values[r * anchors + a];
            }
            row[rows] = best;
            picked.add(row);
        }
        picked.sort(Comparator.comparingDouble((float[] row) -> row[rows]).reversed());
        List<Anchor> out = new ArrayList<>(picked.size());
        for (float[] row : picked) {
            out.add(new Anchor(java.util.Arrays.copyOfRange(row, 0, 4), java.util.Arrays.copyOfRange(row, 4, rows)));
        }
        return out;
    }

    @Override
    public void close() throws OrtException {
        session.close();
    }
}
