# Local garment-conditioned mirror preview

Close any other program using the webcam, including the existing native mirror. Run Start-Student.cmd and scan its new QR code. This starts a separate preview server on 8817/8818 with two additional looks, Test · Rose and Test · Jersey. The preview reads the main catalog and reserves its own selection slot. Original RTV garments and FASHN HD photos remain available. The normal launcher does not add either test look.

The student uses a shared 446,720-parameter network and per-look TensorRT FP16 engines. Each engine has a fixed reference embedding. A new product photo still uses HD photo mode. Arbitrary uploaded pictures cannot reliably drive this student yet. The preview uses a 288 × 384 neural crop, smaller than the original 432 × 576 crop. The final front print or fabric texture also uses a calibrated grayscale detail layer from the product, masked to the visible torso. It fades on sideways turns. This layer cannot reproduce the true motion of folds.

## Reproduce the experiment

Use the project root in PowerShell. The first two commands use the existing .rtv libraries and the local recordings. FASHN runs offline in its own Python process. Avoid simultaneous GPU workloads for reproducible measurements.

```powershell
$env:PYTHONPATH = "$PWD\.rtv\packages"
.rtv\Scripts\python.exe RTV-main\student_data.py
.rtv\Scripts\python.exe RTV-main\cache_student.py
.rtv\Scripts\python.exe RTV-main\train_student.py --steps 2400
.rtv\Scripts\python.exe RTV-main\evaluate_student.py
.rtv\Scripts\python.exe RTV-main\export_student.py
python showroom\test_student.py
.rtv\Scripts\python.exe RTV-main\native_mirror.py --fast --test --garment student_rose
.rtv\Scripts\python.exe RTV-main\native_mirror.py --fast --test --garment student_jersey
```

The trainer resumes from checkpoints/conditioned_v1/resume.pt in RTV-main. The step count is a total. Create an empty file named stop in that directory for a graceful stop at the next checkpoint and remove it before resuming. Keep the recordings, split indices, reference photos and preprocessing fixed for this checkpoint. Use a new experiment directory if changing them. The hard-coded blue garment mask cleanup and texture coordinates are specific to this jersey.

## Reading the outputs

- metrics.jsonl records validation scores in rose, jersey order. Each list contains mean mini-batch mask IoU, overlap on colored SSDP arm and hand pixels, and foreground RGB mean absolute error on a normalized range from minus one to one.
- swap.jpg shows recorded clothing, matching reference output and alternate reference output on identical pose inputs, before native compositing. The rightmost column has no matching ground truth.
- live/export.json records the selected step and isolated GPU throughput with staged inputs. Use the native replay logs for complete pipeline speed.
- The two aligned FASHN stills supervise selected foreground pixels and color statistics. Recorded frames supply the main appearance and motion supervision. Later updates also use approximate body-part targets on alternate references. This is a small output-distillation experiment. It does not reproduce FASHN's complete distribution or establish generalization to new customers.

