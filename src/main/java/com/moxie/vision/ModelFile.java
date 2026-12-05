// SPDX-License-Identifier: AGPL-3.0-or-later
package com.moxie.vision;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;

/** A model file that must be exactly the reviewed one: its SHA-256 is pinned in code and checked before loading. */
record ModelFile(String name, String sha256) {

    /** NudeNet v3.4 detector (github.com/notAI-tech/NudeNet, release v3.4-weights, 640m.onnx). AGPL-3.0. */
    static final ModelFile NUDENET = new ModelFile("nudenet-640m.onnx",
            "04fe3d77980780c1f8297dc6d7f942fd5b3abe6942a188f742a85241e4f634eb");

    /** Image tower of google/siglip2-base-patch16-224 (Apache-2.0), exported to ONNX by tools/export_siglip2.py. */
    static final ModelFile SIGLIP2 = new ModelFile("siglip2-base-p16-224-vision.onnx",
            "cca4f0d7d0b49330c460d9aadeadb2713b9c02e53e5c97b20efd2289aabbaafd");

    /** The file inside {@code dir}, after checking its hash; refuses anything else. */
    Path verifiedIn(Path dir) throws IOException {
        Path file = dir.resolve(name);
        String actual = sha256(file);
        if (!actual.equals(sha256)) {
            throw new IOException(name + " is not the reviewed model (sha256 " + actual + ", expected " + sha256 + ")");
        }
        return file;
    }

    static String sha256(Path file) throws IOException {
        MessageDigest digest;
        try {
            digest = MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
        try (InputStream in = Files.newInputStream(file)) {
            byte[] buffer = new byte[1 << 20];
            for (int n; (n = in.read(buffer)) > 0; ) {
                digest.update(buffer, 0, n);
            }
        }
        return HexFormat.of().formatHex(digest.digest());
    }
}
