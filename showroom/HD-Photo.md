# HD photo and live try-on for Windows

Run Start-Native.cmd from this folder. Use the native window as the customer display. The older browser camera and phone video feed remain separate from this mode.

1. On the laptop, open [Manage collection](http://127.0.0.1:8787/owner). Choose the category and whether the product is worn or shown alone. A single sharp photograph is sufficient. Use an uncluttered background, keep all edges visible and avoid folds over lettering.
2. Scan the native window's QR code from a phone on the same trusted network. Tap an HD photo look with the customer's consent. The laptop captures a still after three seconds. Keep the intended part of the body in frame. Stand closer for tops and farther away for a dress.
3. Wait for the generated still on the native screen. Text is shown in normal reading orientation. Tap the same look to retake, or select a live look to cancel photo mode and resume motion.
4. Press N between customers. This rotates pairing and clears the preview. Completed photos clear after a minute. The app passes the camera still and result through local memory. Garment photos remain in the catalog. The browser's manual saved photos feature is separate.

The RTX 4060 runs the 30-step BF16 FASHN generator. CPU pose detection and human parsing conserve graphics memory. Each request uses a separate offline process which exits after one image. Avoid simultaneous GPU training. The first capture includes model startup. A generated picture can change prints, proportions and face details and cannot predict physical fit.

## Live garment references

Start-Studio.cmd opens the local recording workflow. Attach optional front, back, sleeve, collar, fabric and print photos to a new video. Open the reference thumbnails when comparing the trained result. Record close views of those same areas, then crossed arms, side turns and normal movement in the video. The reference files remain under training-data/studio/<job>/references. The existing TensorRT training recipe uses the recording and corrected masks only.

## Validation

From the MAINPROJECT directory run `python showroom/test_photo.py` for local catalog and pairing tests. Add `--gpu` to run the native display hidden with the supplied FASHN example, switch from RTV to FASHN, save an example-only PNG in tmp and return to RTV. Close the production mirror first to free GPU memory.

The installed source is [FASHN v1.5](https://github.com/fashn-AI/fashn-vton-1.5) at commit 194a30deb69ebf9acc445a13a8695a0d85aa16ea. It uses the existing .rtv CUDA PyTorch environment with separate .rtv/photo-libs. See photo-requirements.txt for the added libraries. The model and DWPose files live under .rtv/weights and the parser can load from .rtv/hf or .rtv/weights/parser. Keep these folders when moving the showroom. Original RTV licensing still applies to live mode.
