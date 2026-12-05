# moxie-vision

A small internal HTTP service that runs two open image models for Moxie's photo safety checks. It receives raw
pixels (never image files), keeps nothing, and makes no network calls. All decisions are made by the caller.

| Model | Source | Licence | File (SHA-256 pinned in `ModelFile.java`) |
|---|---|---|---|
| NudeNet v3.4 detector | [notAI-tech/NudeNet](https://github.com/notAI-tech/NudeNet), release `v3.4-weights`, `640m.onnx` | AGPL-3.0 | `nudenet-640m.onnx` `04fe3d77…34eb` |
| SigLIP2 base, image tower | [google/siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224) | Apache-2.0 | `siglip2-base-p16-224-vision.onnx` `cca4f0d7…aafd` |

The service checks both hashes at startup and refuses to start if either file is different.

## API

```
GET  /health                                   200 {"status":"UP", ...} once both models are loaded
POST /v1/detect?size=S[&min=M][&classes=a,b]   body: exactly S*S*3 bytes, RGB, row by row
                                               -> {"size":S,"anchors":[[cx,cy,w,h, 18 class scores], ...]}
POST /v1/embed                                 body: exactly 224*224*3 bytes, RGB
                                               -> {"embedding":[768 floats, unit length]}
```

- `detect`: `S` is a multiple of 32 between 160 and 640. The caller letterboxes the picture: it scales it so the longer side
  is `S`, pastes it at the top left of a black `S`×`S` square, and sends the bytes. The service returns anchors whose best
  score among `classes` (class indices, default all) is at least `min` (default 0.1): for each class its best 300,
  each anchor once, best first. Boxes are
  in input pixels; class order is `Detector.CLASSES`.
- `embed`: the caller resizes the picture to 224×224 (bilinear, as `SiglipImageProcessor` does). The service applies
  the model's normalisation (`(v/255 - 0.5) / 0.5`).
- Errors:
  - 400: bad input;
  - 411: no `Content-Length`;
  - 413: body too large;
  - 503: busy for 10 s;
  - 500: internal error.

## Running

```
VISION_MODELS=/models VISION_PORT=8090 java -Xmx192m -jar moxie-vision.jar
```

| Setting | Default | |
|---|---|---|
| `VISION_MODELS` | `/models` | directory with the two model files |
| `VISION_PORT` / `VISION_BIND` | `8090` / `0.0.0.0` | listen address (keep it on an internal network) |
| `VISION_THREADS` | `1` | CPU threads per inference |
| `VISION_CONCURRENCY` | `2` | inferences at once (others wait up to 10 s) |

Memory: about 1 GB resident with both models loaded. On an Apple M-series core, one 480 px detection takes about
0.11 s and one embedding about 0.05 s.

## Building

```
gradle test jar        # build/libs/moxie-vision.jar, one self-contained jar (ONNX Runtime 1.32.0)
```

## Getting the model files

- **NudeNet:** download `640m.onnx` from the `v3.4-weights` release and rename it `nudenet-640m.onnx`. Through the
  GitHub API, use the asset URL with `Accept: application/octet-stream`.
- **SigLIP2:** the image tower of `google/siglip2-base-patch16-224` exported to ONNX at full precision (fp32):
  input `pixel_values` (1×3×224×224, normalised as in `Embedder.java`), output the pooled image embedding (768
  floats). Load the weights from `model.safetensors` only, never from the pickle files (`.bin`, `.pt`). The caller's
  text prompts are not part of this service.

ONNX export is not byte-for-byte reproducible. A fresh export gives identical outputs but a different file hash. To
deploy one, check its outputs against the current file, then update the pin in `ModelFile.java`.

## Licence

This service is released under the GNU Affero General Public License v3.0 or later (see `LICENSE`), because it runs
NudeNet, whose weights are AGPL-3.0. SigLIP2 is Apache-2.0; its notice applies to that model.
