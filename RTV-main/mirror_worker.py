"""Single-threaded RTV inference. The OpenGL context stays on its owning thread."""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT.parent / ".rtv/packages"))
os.environ["USERPROFILE"] = str(ROOT / "models")
os.environ["RTV_DENSEPOSE"] = str(ROOT / "models/model_final_162be9.pkl")
os.environ.setdefault("RTV_DENSE_SIZE", "448")

import cv2
import numpy as np
import torch
from flask import Flask, abort, jsonify, request, Response
from VITON.viton_upperbody import FrameProcessor
from VITON.cuda_replay import accelerate
from VITON import trt_engine

CODES = ["lab_03", "lab_04", "lab_07", "jin_17", "jin_18", "jin_22"]
NAMES = [code + "_vmsdp2ta" for code in CODES]
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024
origin = "http://127.0.0.1:" + os.getenv("SHOWROOM_PORT", "8787")
processor = None
active = None
shape = None


def available():
    return [code for code, name in zip(CODES, NAMES)
            if (ROOT / "rtv_ckpts" / name / "latest_net_G.pth").is_file()]


@torch.inference_mode()
def select_garment(code):
    global active
    if code != active:
        index = CODES.index(code)
        active = None
        processor.engine = None
        engine = trt_engine.load(code)
        if engine is not None:
            processor.switch_to_target_garment(-1)
            processor.engine = engine
        else:
            if processor.viton_model_list[index] is None:
                with torch.device("meta"):
                    processor.load_one_models(NAMES[index])
                processor.viton_model_list[index].half()
            processor.switch_to_target_garment(index)
        torch.backends.cudnn.benchmark = False
        active = code


@torch.inference_mode()
def process(image, code, transparent=False):
    global shape
    select_garment(code)
    if image.shape != shape:
        processor.upper_body.flat_render = None
        shape = image.shape
    return processor(image, transparent=transparent)


@app.before_request
def restrict():
    if request.headers.get("Origin") != origin:
        abort(403)


@app.after_request
def cors(response):
    response.headers["Access-Control-Allow-Origin"] = origin
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Max-Age"] = "3600"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/models")
def models():
    return jsonify(garments=available(), gpu=torch.cuda.get_device_name())


@app.post("/frame/<code>")
def frame(code):
    if code not in available():
        abort(404)
    raw = request.mimetype == "application/octet-stream"
    if raw:
        width = request.args.get("width", 0, type=int)
        height = request.args.get("height", 0, type=int)
        data = request.get_data()
        if not (32 <= width <= 1024 and 32 <= height <= 1024 and len(data) == width*height*4):
            abort(400)
        pixels = np.frombuffer(data, np.uint8).reshape(height, width, 4)
        image = cv2.cvtColor(pixels, cv2.COLOR_RGBA2BGR)
    elif request.mimetype == "image/jpeg":
        image = cv2.imdecode(np.frombuffer(request.get_data(), np.uint8), cv2.IMREAD_COLOR)
    else:
        abort(415)
    if image is None or max(image.shape) > 1024:
        abort(400)
    result = process(image, code, transparent=True)
    if result is image:
        return "", 204
    backend = "TensorRT" if processor.engine else "PyTorch"
    payload = (cv2.cvtColor(result, cv2.COLOR_BGRA2RGBA) if raw else
               cv2.imencode(".png", result, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1])
    return Response(payload.tobytes(),
                    mimetype="application/octet-stream" if raw else "image/png", headers={"X-RTV-Backend":backend,
                    "Access-Control-Expose-Headers":"X-RTV-Backend"})


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check that Windows detects the NVIDIA adapter and restart the worker.")
    print(torch.cuda.get_device_name(), flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(4)
    processor = FrameProcessor(NAMES, preload=False)
    accelerate(processor)
    if "--test" in sys.argv:
        from PIL import Image
        source = Image.open("assets/output.gif")
        durations = []
        # Exclude model loading, three warmup frames and CUDA graph capture.
        warmup = 4
        for i in range(warmup + 30):
            source.seek(i)
            raw = np.asarray(source.convert("RGB"))
            crop = raw[:, raw.shape[1] // 2:]
            image = cv2.resize(crop[:, :, ::-1], (384, 512))
            start = time.perf_counter()
            result = process(image, "lab_03")
            if i == 0:
                backbone = processor.smpl_regressor.regressor_model.model.backbone
                print("BEV backbone:", type(backbone.forward).__name__,
                      "Garment:", "TensorRT" if processor.engine else "PyTorch")
            if result is image or not np.any(result != image):
                raise RuntimeError("No garment rendered")
            durations.append(time.perf_counter() - start)
            if i == 0:
                cv2.imwrite("../tmp/rtv-preview.jpg", np.hstack([image, result]))
            print(i, round(durations[-1], 3), flush=True)
        measured = durations[warmup:]
        print("Warm neural FPS", len(measured) / sum(measured),
              "p95 ms", np.percentile(measured, 95) * 1000,
              "peak MB", torch.cuda.max_memory_allocated() / 1e6)
    else:
        app.run(host="127.0.0.1", port=8790, threaded=False, use_reloader=False)
