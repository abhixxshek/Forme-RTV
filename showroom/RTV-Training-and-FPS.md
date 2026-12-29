# RTV performance and training brief

## Reusable engineering prompt

> Optimize the native Windows RTV mirror in this workspace on the RTX 4060
> Laptop GPU. Target 30 distinct, completed garment predictions per second
> at batch one, 512 x 512 synthesis, with human parsing, depth occlusion,
> original garment textures, QR control and the current camera framing.
> Start with the existing serial and pipeline benchmarks and report actual
> frame size, GPU power, capture rate, warmup, neural FPS, median and p95
> capture-to-display latency, dropped frames and peak GPU memory. Profile
> DensePose, BEV, SMPL, parsing, generator and display with CUDA events and
> CPU timings. Compare overlapping stages on the critical path. Keep the
> existing renderer as a reproducible baseline. Try one optimization at a
> time and measure it. Test both short and long sleeves, turns, rapid raises,
> crossed wrists, logo detail, exposed base fabric and garment changes.
> Count a frame only once after a new camera sample has completed neural
> garment inference. Exclude frame repeats, mesh warps and interpolation.
> Verify at least 60 seconds of sustained throughput after warmup. Review
> synchronized crops of cuffs, necklines, prints and hands against the
> baseline and held-out real footage. Document any quality regressions.
> Keep experimental models optional and retain the quality preset.
> If the target is missed, report actual results and the measured bottleneck.

## Training for realism

The original project trains one generator per garment. A catalogue photo
does not show how the cuffs, back, lapels or folds move.

1. Use consented, well-lit footage of the actual garment. Follow the project's
   [recording and training instructions](../RTV-main/training_instructions.md).
   Include both profiles, three-quarter turns, reaching overhead, crossed
   arms and quick arm reversals. Keep hands in frame. Film an additional
   session for evaluation rather than testing on adjacent training frames.
2. Inspect garment-only segmentation masks at the cuffs and neck and along
   both edges of open jackets. Exclude fingers, hair and base clothing from
   garment masks. Correct drifting masks before training.
3. Train a separate candidate checkpoint. Start with a small batch if memory
   is tight. Compare color, cloth texture, silhouette, cuff position and
   frame-to-frame stability on the held-out session. Keep the original
   weights. Rebuild the corresponding TensorRT engine under a new name
   before comparing the candidate in native mode.
4. If errors cluster at cuffs, sample those motions more often and test a
   higher loss weight on narrow garment boundaries. For temporal training,
   compare motion-aligned frames and mask occluded areas so the loss does
   not encourage ghosting. These are proposed training experiments.

## Training for speed

Training the same network longer leaves its inference operations essentially
unchanged. First measure the time of the pose and generator paths separately.
If pose estimation dominates, test a smaller model trained to predict the
same six input channels from a single RGB frame using the frozen RTV pose
pipeline as a teacher. Validate pose and surface coordinates, especially
left/right swaps. If garment synthesis dominates, distill a narrower
generator with RGBA, silhouette and texture losses using the original
generator and real garment footage. Rebuild TensorRT engines and compare
on the same GPU. Neither approach guarantees 30 FPS or equal quality.

At 30 FPS the pipeline must finish a new frame every 33.33 ms on average.
This is a throughput target. Processing delay can be higher when stages
overlap, which matters when tracking rapid movements.
