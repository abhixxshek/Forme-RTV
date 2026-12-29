# Forme RTV for Windows

A native GPU fitting mirror with QR selection, a mobile catalog, still try-on and experimental live conditioning for product photos.

## Run on the prepared laptop

1. Close any mirror already using the webcam. Keep this source directory beside the original RTV-main, showroom, .rtv and training-data folders.
2. Double-click Run.cmd. Allow camera access. Use http://127.0.0.1:8827/owner on the laptop. The phone connects on port 8828 via the QR displayed by the native mirror.
3. Publish a garment-alone top on a clean white background. Choose Live beta on the phone to use the photo with the shared recurrent student. The original HD photo entry remains available for a still. Press Escape to exit.

Run python launch.py --check for isolated catalog tests. The launcher copies source into a sibling .forme-local runtime and uses Windows directory junctions to reuse installed assets. It shares the original local catalog and model files. Keep the runtime private. Do not upload the parent directory.

## Anchored student on this laptop

Use the left and right bracket keys to decrease or increase fabric opacity in 5% steps. The default is 100%. This control affects the garment only. At 100% a missing section means the person tracker or garment mask did not cover that area. Live beta tops use an opaque interior, preserve the soft silhouette and clear stale sleeve memory when the visible arm changes. In a steep turn the mirror suppresses a floating fragment if it loses the torso.

Double-click Run-Anchored.cmd for the experimental version. Select a Live beta top through the same QR catalog. Face the camera with shoulders and hips visible and hands clear of your chest for a moment. The model saves a small feature tensor from a generated garment view in GPU memory. It clears that memory on garment changes and tracking breaks. This is an experimental implementation inspired by self-anchoring. It uses no Lucy weights. Run.cmd retains the previous renderer.

The uploaded product is encoded once. Each accepted camera frame runs a 288 by 384 recurrent TensorRT step. Pose and parsing can be tracked between measurements. Front-view product detail and arm occlusion are applied afterwards. FASHN generates training examples offline. HD photo mode is separate.

Run-Anchored-Low-Latency.cmd limits how far the pipeline runs ahead. Use it if your sleeves feel delayed. Both launchers blend the new mask with the existing short or long sleeve mask and preserve the new RGB output. Set FORME_SHAPE to 0 to use the new mask alone. See [the laptop results](Anchor-results.md).

### Rebuilding with the prepared data

Run Train-Anchored.cmd with the mirror closed. The training setup expects this folder beside the prepared .rtv, RTV-main and training-data folders. The laptop already has selected archive members under training-data/expand. The optional tools/expand_live.py downloader uses the cached archive indexes and tails in the parent project. It reads 10 Eevee and 9 ViViD product and video pairs. Keep third-party media and checkpoints local.

The preparation step extracts four-frame sequences, rejects clipped and unstable masks and reserves entire products. Eevee 00011 is used for validation. Eevee 00007 and ViViD 1009776 are test products. Three layered or long outerwear examples are excluded after inspection. The training pool includes five previously prepared garments. Refinement starts from pilot.pt and cycles through ten paired FASHN targets. To stop at a validation boundary, create an empty file named stop in RTV-main/checkpoints/anchor_v1 and remove it before restarting. Refinement restarts from the pilot.

Inspect test.json and holdout.jpg against baseline.json in RTV-main/checkpoints/anchor_v1. The three values in each metrics array are mask IoU, masked RGB absolute error on a minus-one to one scale, and frame-to-frame alpha residual error. Higher IoU and lower errors are better. These measurements precede detail transfer, hip fitting and occlusion correction. The short clips cannot establish long-term stability.

After reviewing a new build, run `python RTV-main/deploy_anchor.py` from this folder to install it for Run-Anchored.cmd. The installer verifies both hashes and the TensorRT parity result. Rebuild engines on a different GPU. For a local test set FORME_ANCHOR to 1 and run `python launch.py --replay live_ID` or `python launch.py --camera-check live_ID --seconds 25` with a real uploaded catalog code. The camera check bypasses pairing and saves no images. Replay writes preview images under .forme-local/tmp.

## Running a clone

This is a source distribution for an existing installation. A fresh Windows machine also needs a compatible NVIDIA driver, the prepared .rtv Python installation with CUDA, PyTorch, DensePose and TensorRT, system Python with showroom/requirements.txt, and licensed body models, garment checkpoints and assets. Set FORME_HOME to the absolute path of that prepared project if the clone is elsewhere. Rebuild TensorRT engines for different GPU or runtime versions. No weights or customer files are distributed here.

## Layout

- RTV-main contains inference, tracking, GPU rendering and training. upload_live.py loads checkpoints/public_v2/best.pt and encodes a new photo on selection. The student runs in PyTorch FP16. Fixed garment engines remain separate.
- showroom contains the local web service, owner page, QR controls and tests.
- tools contains dataset and model import utilities. Run training and import tools in the prepared project layout.
- launch.py and Run.cmd prepare and start the private runtime. Use these instead of running internal commands from this source tree.

## Limits

The original dynamic preview uses a small student trained on three tops. Both versions estimate base color from the center of the reference. They can miss patterns, necklines, sleeve lengths and folds. Dresses, bottoms and worn references remain available as HD stills. Replay throughput and webcam throughput are separate measurements.

## Licensing

See [the upstream RTV license](RTV-main/LICENSE) for non-commercial restrictions. Preserve third-party notices and check redistribution rights before publishing. This project is derived from [RTV](https://github.com/ZaiqiangWu/RTV).
The Live beta blends the photo embedding with a short- or long-sleeve reference from public_v2 for stability. Expect an approximate silhouette and color, especially on unfamiliar designs.
