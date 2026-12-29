# Anchored mirror results

## Latest motion and camera checks

The updated test uses two 25-frame excerpts from the authors' example video, starting at frames 962 and 1842. It includes close arm crossings, raised arms and profile turns. Set FORME_MOTION_CHECK to 1 with the usual replay command to run it. The benchmark rejects isolated fabric fragments without torso coverage. The figures below count valid renders only. No camera images were saved.

| Product | Valid frames | Neural FPS | Median processing time | 95th percentile |
| --- | ---: | ---: | ---: | ---: |
| Green cardigan | 90/100 | 23.90 | 51.3 ms | 96.4 ms |
| Yellow top | 90/100 | 23.97 | 43.1 ms | 96.6 ms |

The first live cardigan check before the latest adjustments reached 15.3 neural FPS in its best reporting interval. Automatic exposure supplied 15.3 to 19.9 camera FPS. The shorter exposure reached 30.3 camera FPS but produced a median brightness of only 12 out of 255. The resumed QR session was paired to the Olive Bow-Motif Sweater. It uses the original garment renderer. Select a Live beta top on the phone to use the new sleeve model.

The test still shows part of the original loose shirt at the hem and some sleeve edges. Sharp profile turns can lose the overlay. The earlier arm-raise measurements below used a different clip and earlier code.

## Earlier arm-raise benchmark

Tested on the RTX 4060 Laptop GPU with TensorRT 10.13.3.9. The recurrent student took 0.53 ms per step with GPU-resident input. Its mean absolute output difference from PyTorch was 0.000285 on 28 frames. This timing excludes the support mask, pose, parsing, camera and display.

## Full native replay

Each test used the same 50-frame motion sequence at 384 by 512, repeated for warmup and two measured passes. Each look completed 100 fresh neural renders with a visible garment. Timing includes drawing to a hidden window with vertical sync disabled. Latency is from input submission to finished composite.

| Mode | Product | Neural FPS | Median latency | 95th percentile |
| --- | --- | ---: | ---: | ---: |
| Anchored | Green cardigan | 30.73 | 90.9 ms | 117.3 ms |
| Anchored | Yellow top | 36.18 | 65.1 ms | 98.2 ms |
| Lower latency | Green cardigan | 28.10 | 58.5 ms | 101.9 ms |
| Lower latency | Yellow top | 31.22 | 47.0 ms | 94.0 ms |

The camera reached 30.3 capture FPS. Fixed exposure probes gave uniform brightness readings of 23. No person was detected during the live check, so it had zero valid try-on frames. Live throughput, crossed-arm realism and fast turns remain unverified.

## Quality and scope

The data expansion downloaded 19 product and video pairs. Of 129 extracted four-frame sequences, 28 were excluded with layered or long garments. The other 101 supplied 71 training, 10 validation and 20 evaluation sequences. The combined training set had 123 sequences from 13 products. The final refinement used ten FASHN keyframes, including two earlier examples. The selected checkpoint came from step 200 of the pilot and step 100 of the 600-step refinement. The experimental intermediate run was discarded.

On the striped shirt and black blazer, the previous upload model scored 70.73% mask IoU. The new student alone scored 66.52%. Blending the short or long silhouette and supporting visible long sleeves raised it to 73.74%. Masked color error fell from 0.2744 to 0.2192. Temporal mask residual fell from 0.00726 to 0.00686. These figures precede the mirror's final corrections. These two products informed the mask choice, so fresh products are needed for an independent estimate.

Self-anchoring alone changed student IoU from 66.46% to 66.52%. Fine prints still soften and cuffs can fade. The dataset is small and concentrated on tops. No claim of exact sizing or photorealism follows from these measurements.
