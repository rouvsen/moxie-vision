// SPDX-License-Identifier: AGPL-3.0-or-later
package com.moxie.vision;

/** The little JSON this service writes: numbers at full float precision and short ASCII strings. */
final class Json {

    private Json() {
    }

    /** Comma-separated floats; Float.toString is the shortest text that reads back to the same float. */
    static void floats(StringBuilder out, float[] values) {
        for (int i = 0; i < values.length; i++) {
            if (i > 0) {
                out.append(',');
            }
            float v = values[i];
            if (!Float.isFinite(v)) {
                throw new IllegalStateException("non-finite model output"); // answered 500: never a silent 0
            }
            out.append(Float.toString(v));
        }
    }

    static String string(String value) {
        if (value == null) {
            return "null";
        }
        StringBuilder out = new StringBuilder(value.length() + 2).append('"');
        for (char c : value.toCharArray()) {
            switch (c) {
                case '"' -> out.append("\\\"");
                case '\\' -> out.append("\\\\");
                default -> {
                    if (c < 0x20 || c > 0x7e) {
                        out.append(String.format("\\u%04x", (int) c));
                    } else {
                        out.append(c);
                    }
                }
            }
        }
        return out.append('"').toString();
    }
}
