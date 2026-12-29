"""Windows mirror. Run with the same Python environment as mirror_worker.py."""
import argparse
import os
import threading
from collections import deque
from queue import Queue, Empty
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import mirror_worker as rtv
from mirror_worker import cv2, torch, np
from native_pipeline import Pipeline, MODELS
from native_blouse import CODE
from native_display import Display
from OffscreenRenderer.flat_renderer import FlatRenderer
import glfw


def initialize(width, height, hidden, refine):
    if not torch.cuda.is_available():
        raise RuntimeError("Enable the NVIDIA GPU before starting the mirror")
    print("Neural GPU", torch.cuda.get_device_name(), flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    p = rtv.processor = rtv.FrameProcessor(rtv.NAMES, preload=False)
    rtv.accelerate(p)
    p.upper_body.flat_render = FlatRenderer(texPath=p.upper_body.texPath, height=height, width=width)
    glfw.make_context_current(None)
    return Display(hidden), Pipeline(p, refine)


def benchmark(args):
    from PIL import Image
    source = Image.open("assets/output.gif")
    frames = []
    for i in range(50):
        source.seek(i)
        raw = np.asarray(source.convert("RGB"))
        frames.append(cv2.resize(raw[:, raw.shape[1]//2:, ::-1], (384,512)))
    display, pipeline = initialize(384, 512, True, not args.original_mask)
    reference = []
    def run(count, serial, save=False):
        results = Queue()
        elapsed, latency = [], []
        def packets():
            for i in range(count):
                yield i, perf_counter(), args.garment, frames[i%len(frames)]
        with ThreadPoolExecutor(max_workers=1) as worker:
            start = perf_counter()
            task = worker.submit(pipeline.run, packets(), results.put, serial, 30)
            for expected in range(count):
                while True:
                    try:
                        i, captured, code, frame, garment, done = results.get(timeout=.1)
                        break
                    except Empty:
                        if task.done():
                            task.result()
                            raise RuntimeError("Incomplete benchmark")
                assert i == expected and frame is frames[i%len(frames)]
                assert garment is not None and garment[:,:,3].any()
                if serial and not save:
                    reference.append(garment)
                if not serial and i < len(reference):
                    diff = cv2.absdiff(reference[i], garment)
                    if diff.any():
                        print("frame", i, "difference", diff.max(), diff.mean(), flush=True)
                    assert not diff.any(), f"Output changed on frame {i}"
                glfw.poll_events()
                preview = f"../tmp/{code}-preview.png" if code.startswith("student_") else "../tmp/native-preview.png"
                display.draw(frame, garment, (code, "Native benchmark", None, False, 0),
                             preview if save and i==5 else None)
                elapsed.append(perf_counter()-start)
                latency.append(1000*(perf_counter()-captured))
            task.result()
        print("warmup" if save else "serial" if serial else "pipeline", count,
              "neural FPS", round(count/elapsed[-1],3),
              "p50/p95 latency ms", np.percentile(latency,[50,95]).round(2), flush=True)
    run(8,True,True)
    print("Garment", type(pipeline.blouse.engine if pipeline.blouse else rtv.processor.engine).__name__,flush=True)
    run(40,True)
    run(80,False)
    print("Serial and pipelined BGRA outputs identical for",len(reference),"frames")


def open_camera(index):
    """Keep short exposures only when the actual feed has usable contrast."""
    camera = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if camera.isOpened():
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FPS, 30)
        original = camera.get(cv2.CAP_PROP_EXPOSURE)
        auto = camera.get(cv2.CAP_PROP_AUTO_EXPOSURE)
        def restore():
            camera.set(cv2.CAP_PROP_EXPOSURE, original)
            camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, auto if auto >= 0 else 1)
        # Give automatic gain time to settle before testing shorter exposures.
        camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        for _ in range(14):
            if not camera.grab():break
        if camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0):
            for exposure in (-5,-6,-4):
                if not camera.set(cv2.CAP_PROP_EXPOSURE,exposure):
                    continue
                samples = []
                deadline = perf_counter()+4
                for i in range(24):
                    ok, frame = camera.read()
                    if not ok or perf_counter() > deadline:
                        break
                    if i == 7:
                        start = perf_counter()
                    if i >= 8:
                        samples.append(cv2.cvtColor(frame[::12,::12], cv2.COLOR_BGR2GRAY))
                if len(samples) == 16:
                    rate = len(samples)/(perf_counter()-start)
                    low, median, high = np.percentile(np.asarray(samples)[:,:,len(samples[0][0])//4:3*len(samples[0][0])//4], [5,50,95])
                    print("Exposure",exposure,"FPS", round(rate,1), "luma", low, median, high, flush=True)
                    if rate >= 29 and 22 <= median < 210 and high-low > 32 and high>54:
                        return camera, restore
            restore()
        camera.release()
    print("Using automatic exposure", flush=True)
    fallback = cv2.VideoCapture(index)
    fallback.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    fallback.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    fallback.set(cv2.CAP_PROP_FPS, 30)
    return fallback, None


def live(args):
    from native_showroom import Showroom
    from pathlib import Path
    control = Showroom()
    if args.camera_check:
        if args.camera_check not in MODELS or not args.camera_check.startswith('live_'):
            raise ValueError('Choose a published live upload for the camera check')
        # A short local measurement must not claim a QR session or serve photos.
        control.state=(args.camera_check,'Camera check',None,False,None)
        control.run=lambda stop:stop.wait()
        args.seconds=args.seconds or 25
    from native_photo import Photo
    photo = Photo()
    stop = threading.Event()
    if args.video:
        capture, restore = cv2.VideoCapture(str(Path(args.video).resolve())), None
    else:
        capture, restore = open_camera(args.camera)
    if not capture.isOpened():
        raise RuntimeError("Camera unavailable. Stop the browser webcam or try --camera 1.")
    ok, first = capture.read()
    if not ok:
        if restore:
            restore()
        capture.release()
        raise RuntimeError("No camera frames received")
    h,w = first.shape[:2]
    scale = min(1, 768/max(h,w))
    w,h = 4*round(w*scale/4), round(h*scale)
    try:
        display, pipeline = initialize(w, h, args.hidden, not args.original_mask)
    except BaseException:
        if restore:
            restore()
        capture.release()
        raise
    latest = [None]
    dark_feed = threading.Event()
    ready = threading.Event()
    completed = deque(maxlen=1)

    def camera():
        nonlocal restore
        curve=None
        gamma=1.
        dim=0
        seq = 0
        measured = perf_counter()
        previous = 0
        try:
            while not stop.is_set():
                ok, image = capture.read()
                if not ok:
                    if args.video and capture.set(cv2.CAP_PROP_POS_FRAMES, 0):
                        ok, image = capture.read()
                    if not ok:
                        raise RuntimeError("Camera disconnected")
                seq += 1
                now = perf_counter()
                if not args.video:
                    sample = image[::16,::16]
                    if seq%10==1:
                        center=sample[:,sample.shape[1]//4:3*sample.shape[1]//4]
                        mid,bright=np.percentile(center,[60,95])
                        dim=dim+1 if bright<50 or mid<20 else 0
                        target=np.clip(np.log(.35)/np.log(np.clip(mid/255,.025,.35)),.58,1.)
                        gamma=target if seq==1 else .8*gamma+.2*target
                        curve=np.rint(255*(np.arange(256)/255)**gamma).astype(np.uint8) if gamma<.98 else None
                    if curve is not None:
                        image=cv2.LUT(image,curve)
                    # Some privacy shutters supply uniform gray at video-black
                    # levels even while reporting 30 FPS. Skip empty frames.
                    if sample.std() < 2 or (sample.mean() < 35 and sample.std() < 3):
                        dark_feed.set()
                    else:
                        dark_feed.clear()
                if now-measured >= 5:
                    print("Camera FPS", round((seq-previous)/(now-measured),1), flush=True)
                    if restore and dim>=4:
                        restore()
                        restore = None
                        print("Low light, restored automatic exposure", flush=True)
                    previous, measured = seq, now
                original = image
                if image.shape[:2] != (h,w):
                    image = cv2.resize(image, (w,h), interpolation=cv2.INTER_AREA)
                latest[0] = (seq, now, image, original)
                ready.set()
                if args.video:
                    stop.wait(1/30)
        finally:
            if restore:
                restore()
            capture.release()

    def packets():
        last = -1
        while not stop.is_set():
            if not ready.wait(.1):
                continue
            ready.clear()
            seq, timestamp, image, _ = latest[0]
            code = control.state[0]
            if seq != last and code in MODELS and not dark_feed.is_set():
                last = seq
                yield seq, timestamp, code, image

    def key(window, key, scan, action, mods):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_F:
            display.fullscreen()
        elif key == glfw.KEY_N:
            control.reset.set()
        elif key in (glfw.KEY_LEFT_BRACKET,glfw.KEY_RIGHT_BRACKET):
            step=5 if key==glfw.KEY_RIGHT_BRACKET else -5
            display.opacity=max(0,min(100,display.opacity+step))

    glfw.set_key_callback(display.window, key)
    start = window_start = perf_counter()
    count = fps = 0
    ages = []
    last_code = last_view = None
    frame = garment = None
    last_result = 0
    last_matched = -1
    status = "Loading"
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = [pool.submit(control.run, stop), pool.submit(camera),
                 pool.submit(pipeline.run, packets(), completed.append, args.serial)]
        try:
            while not glfw.window_should_close(display.window):
                glfw.poll_events()
                for task in tasks:
                    if task.done():
                        task.result()
                        raise RuntimeError("Mirror worker exited")
                now = perf_counter()
                if args.seconds and now-start >= args.seconds:
                    break
                code, name, qr, paired, request = control.state
                photo.change(request, now)
                if code != last_code:
                    last_code = code
                    last_result = count = fps = 0
                    ages.clear()
                    window_start = now
                    garment = None
                    status = "Loading garment..."
                try:
                    while True:
                        seq, timestamp, selected, image, layer, done = completed.popleft()
                        if selected == code and now-timestamp < .5:
                            # Keep the previous matched pair through a brief
                            # detection miss. Never count it as new inference.
                            if layer is None and garment is not None and now-last_matched<(.05 if code.startswith('live_') else .12):
                                continue
                            frame, garment = image, layer
                            last_result = done
                            status = "Matched camera frames" if layer is not None else "Show your torso and hips"
                            if layer is not None and cv2.countNonZero(layer[:,:,3]):
                                last_matched=now
                                ages.append(1000*(perf_counter()-timestamp))
                                count += 1
                except IndexError:
                    pass
                if now-window_start >= 1.5:
                    fps = round(count/(now-window_start),1)
                    if not request:
                        print("Native", code if code in MODELS else "no model", fps, "neural FPS",
                              "median capture-to-ready ms", round(float(np.median(ages)),1) if ages else "-",
                              flush=True)
                    ages.clear()
                    window_start, count = now, 0
                if code not in MODELS or now-last_result > .5:
                    frame = latest[0][2] if latest[0] else None
                    garment = None
                    if code not in MODELS:
                        status = "Select a trained garment" if code else "Waiting for selection"
                    elif dark_feed.is_set():
                        status = "Check camera privacy or lighting"
                    else:
                        status = "Show your torso and hips"
                if request:
                    frame = latest[0][3] if latest[0] else None
                    frame, status = photo.update(frame, now, dark_feed.is_set())
                view = (id(frame), id(garment), name, status, id(qr), paired, fps,display.opacity,
                        glfw.get_framebuffer_size(display.window))
                if view != last_view:
                    display.draw(frame, garment, (name,status,qr,paired,None if request else fps))
                    last_view = view
                else:
                    glfw.wait_events_timeout(.004)
        finally:
            stop.set()
            photo.change(None, perf_counter())
            ready.set()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test",action="store_true")
    parser.add_argument("--fast",action="store_true")
    parser.add_argument("--original-mask",action="store_true")
    parser.add_argument("--camera",type=int,default=0)
    parser.add_argument("--camera-check",help="Measure one uploaded top locally without pairing or saving images")
    parser.add_argument("--video", help="Local test video path relative to RTV-main")
    parser.add_argument("--serial",action="store_true")
    parser.add_argument("--seconds",type=float,default=0)
    parser.add_argument("--hidden",action="store_true")
    parser.add_argument("--garment",choices=MODELS,default="jin_22")
    args=parser.parse_args()
    if args.fast:
        os.environ["RTV_FPN_TRT"]="16"
    try:
        if args.test:
            benchmark(args)
        else:
            live(args)
    finally:
        if rtv.processor:
            if rtv.processor.pose_pool:
                rtv.processor.pose_pool.shutdown()
            rtv.processor.upper_body.flat_render = None
        glfw.terminate()


if __name__ == "__main__":
    main()
