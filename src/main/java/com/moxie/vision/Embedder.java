// SPDX-License-Identifier: AGPL-3.0-or-later
package com.moxie.vision;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.nio.FloatBuffer;
import java.nio.file.Path;
import java.util.Map;

/**
 * SigLIP2's image tower (google/siglip2-base-patch16-224). Input: a 224 x 224 RGB picture (the caller resizes it);
 * output: its embedding, unit length, comparable with text embeddings of the same model.
 */
final class Embedder implements AutoCloseable {

    static final int SIZE = 224;

    private final OrtEnvironment env;
    private final OrtSession session;
    private final String input;

    Embedder(OrtEnvironment env, Path model, OrtSession.SessionOptions options) throws OrtException {
        this.env = env;
        this.session = env.createSession(model.toString(), options);
        this.input = session.getInputNames().iterator().next();
    }

    float[] embed(byte[] rgb) throws OrtException {
        // SiglipImageProcessor: rescale by 1/255, then normalise with mean 0.5 and std 0.5.
        float[] chw = Pixels.planar(rgb, SIZE, SIZE, v -> (float) ((v / 255.0 - 0.5) / 0.5));
        try (OnnxTensor tensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(chw), new long[] {1, 3, SIZE, SIZE});
             OrtSession.Result result = session.run(Map.of(input, tensor))) {
            OnnxTensor out = (OnnxTensor) result.get(0);
            long[] shape = out.getInfo().getShape();
            if (shape.length != 2 || shape[0] != 1) {
                throw new IllegalStateException("Unexpected embedding output " + java.util.Arrays.toString(shape));
            }
            float[] embedding = new float[(int) shape[1]];
            out.getFloatBuffer().get(embedding);
            return embedding;
        }
    }

    @Override
    public void close() throws OrtException {
        session.close();
    }
}
