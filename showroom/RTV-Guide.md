# Windows RTV mirror

## Native Windows display

Stop the webcam in any browser preview, then double-click **Start-Native.cmd**.
The launcher reuses the local QR showroom if it is running, or starts it in a
separate minimized window. The GPU models take time to load before the native
window appears. The native process runs its own inference and does not need
the browser GPU worker. Close the extra QR server window when finished if
you started it with this launcher.

Use a Windows camera and scan the QR code on the display with the phone on
the same Wi-Fi network. Pick any of the six trained garments. **F** toggles
full screen, **N** ends pairing and requests a new QR, and **Esc** closes
the native display. Phone video streaming and arbitrary photo overlays are
available in the browser version only. Native mode uses the phone as a
controller and keeps the camera image and garment layer together.

Run these commands from the project root in PowerShell.

| Command | Use |
| --- | --- |
| `.\showroom\Start-Native.cmd` | Default quality and pipelined inference |
| `.\showroom\Start-Native.cmd --serial` | Reduced delay for rapid gestures |
| `.\showroom\Start-Native.cmd --fast` | Optional FP16 TensorRT feature pyramid |
| `.\showroom\Start-Native.cmd --camera 1` | Second Windows camera |
| `.\showroom\Start-Native.cmd --original-mask` | Bypass semantic parsing and cuff repair for the original eroded alpha mask |
| `.\showroom\Start-Native.cmd --test` | Benchmark using recorded images without a webcam |
| `.\showroom\Start-Native.cmd --video ..\tmp\rapid.y4m` | Try QR selection on recorded motion |

### Native measurements

Both OpenGL and CUDA reported the RTX 4060 Laptop GPU. The test used 384 by
512 sample frames, an unchanged 512 by 512 generator, and the jin_22 blazer.
It includes native texture upload and draw calls in a hidden window with
vertical sync off. Latency starts when the test supplies the frame and ends
after the window buffer swap. Physical camera and monitor latency are extra.

| Profile | Serial FPS | Pipelined FPS | Median serial / pipelined latency |
| --- | ---: | ---: | ---: |
| Default with parsing | 10.97 | 12.80 | 93 / 143 ms |
| Fast with parsing | 11.62 | 13.32 | 89 / 136 ms |

After eight warmup frames the benchmark timed 40 serial and 80 pipelined
outputs. All 40 overlapping garment images matched byte for byte within
each profile. The two precision profiles can produce different outlines.
The native pipeline runs pose estimation for the next frame while the GPU
synthesizes the previous garment. It keeps the latest camera frame and
discards stale outputs and selections. Each displayed garment is composited
onto its own camera frame. No interpolated frames count toward neural FPS.

### How the native renderer handles clothing

LiteRT 2.5.0 runs the bundled six-class MediaPipe model in
`showroom/static/pose/selfie.tflite` on the CPU concurrently with GPU pose
estimation. Use the existing project environment. The additional packages
are listed in [native parsing dependencies](../RTV-main/requirements-parsing.txt).
The parser distinguishes clothing, hair, skin, face, background and other
objects. It cannot identify which item of clothing is a shirt or trousers
on its own. DensePose limits repairs to upper-body regions.

For exposed source fabric along the garment edge, the renderer copies
nearby generated fabric over a narrow band of 2 to 7 pixels. It preserves
the intentional open front of the blazer. It also fills small holes and
removes isolated specks. It cannot reconstruct the full scene behind loose
clothes. Wide original sleeves and an undershirt may remain visible.

The renderer estimates arm depth from the current SMPL elbow and wrist
joints relative to an approximate torso plane. It uses this estimate to
preserve visible skin in front of short sleeves and near the palms of long
sleeves. Only isolated long cuffs receive a lateral shift of up to five
pixels. The correction skips ambiguous crossings. This is monocular
occlusion estimation and can make mistakes during turns.

For the least motion delay use `--serial`. For the highest throughput use
`--fast`. The default retains the original DensePose feature precision.
See the [optimization prompt and training plan](RTV-Training-and-FPS.md).

## Browser display

Open [the showroom](http://127.0.0.1:8787/) and refresh once after an update.
After a reboot, run Start-Showroom.cmd from this folder. Use one display tab.
Keep the laptop plugged in and the NVIDIA adapter enabled. A phone can control
the catalogue over the existing pairing link. For the lowest camera delay, use
the laptop webcam or a wired camera directly on the laptop.

## Getting a clean fit

- Start with a pretrained garment. The local neural checkpoints are lab_03,
  lab_04, lab_07, jin_17, jin_18 and jin_22. Ordinary uploaded photographs use
  a tracked overlay. A new garment needs its own trained RTV checkpoint.
- Leave **Match sleeves to camera frame** on for turns, fast gestures and
  photos. The preview displays a completed camera and garment pair together.
  The entire picture trails real movement by the processing time. This avoids
  warping a previous sleeve onto a new arm position.
- Turn the checkbox off for immediate camera motion. The displayed tracking
  rate includes reprojected frames. Fast turns, crossed arms and hidden
  wrists can stretch or detach parts of the garment.
- Keep one person in view, including hips, elbows and hands. Use diffuse
  front lighting, a steady camera and a close-fitting plain base layer.
  The renderer overlays clothing. Existing loose sleeves or a wide collar
  can remain visible outside the generated silhouette.
- The first garment load and a camera rotation require GPU warmup.

## Performance settings

The default uses TensorRT for BEV features and garment synthesis, CUDA graphs
for the DensePose feature pyramid, region proposals, body localization and
single-person skinning, and parallel pose estimation. The garment input is
512 by 512. DensePose uses a 448 pixel short side.

For an optional faster rendering profile, close the existing showroom and GPU
worker first, then run this command from the project root in PowerShell.

    .\showroom\Start-Showroom.cmd fast

This enables FP16 TensorRT for DensePose features at padded sizes 608x448,
448x608, 800x448 and 448x800. Other sizes fall back to the CUDA graph.
Check the worker console for the actual DensePose path. Return to the normal
launcher to favor closer agreement with the original model.

## Local measurements

The benchmark used 30 warmed 384 by 512 frames per garment from the project
sample, batch size one, transparent output. Camera and browser time are excluded.

| Profile | lab_03 FPS | jin_22 FPS | jin_22 p95 latency |
| --- | ---: | ---: | ---: |
| Default | 12.81 | 12.69 | 82.3 ms |
| Fast | 13.72 | 13.69 | 76.6 ms |

Chrome with a simulated 30 FPS camera delivered 9.38 completed frames per
second in matched mode over eight seconds. Live tracking delivered 29.83
tracked frames and 6.49 fresh neural frames per second. Matched mode uses
lossless local pixel transfer. Live tracking uses JPEG camera input.

On ten jin_22 frames the mask intersection over union against the prior
PyTorch reference ranged from 99.69% to 99.93% by default, and from 98.24%
to 99.92% in fast mode. The FP32 TensorRT pyramid also changed detections,
so it is not the default. Mask agreement measures consistency with the
reference. It cannot establish accuracy against real garment fit.

Run the comparison from the project root with other camera activity stopped.
It uses the saved local reference frames in tmp and runs both profiles.

    .\.rtv\Scripts\python.exe -u tmp\compare_dense.py

The browser test uses Chrome and recorded movement in a separate test session.
It selects garments locally in the test page.

    python tmp\bench_browser.py --rapid

A sustained 30 native FPS requires a new completed result every 33.3 ms.
The native pipeline above improves throughput but remains below this target.
Further work should benchmark a lighter or distilled pose model against the
same motions and garment outlines before adopting it.
