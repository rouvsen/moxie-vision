// SPDX-License-Identifier: AGPL-3.0-or-later
package com.moxie.vision;

/** Interleaved 8-bit RGB (row by row) to the planar float layout the models take (all R, then all G, then all B). */
final class Pixels {

    @FunctionalInterface
    interface Scale {
        float apply(int value);
    }

    private Pixels() {
    }

    static float[] planar(byte[] rgb, int width, int height, Scale scale) {
        int plane = width * height;
        if (rgb.length != 3 * plane) {
            throw new IllegalArgumentException("Expected " + 3 * plane + " bytes, got " + rgb.length);
        }
        float[] out = new float[3 * plane];
        for (int p = 0, i = 0; p < plane; p++) {
            out[p] = scale.apply(rgb[i++] & 0xFF);
            out[plane + p] = scale.apply(rgb[i++] & 0xFF);
            out[2 * plane + p] = scale.apply(rgb[i++] & 0xFF);
        }
        return out;
    }
}
