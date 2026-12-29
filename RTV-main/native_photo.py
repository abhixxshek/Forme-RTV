"""Local snapshot mode. No customer frame or output is written to disk."""
import os, re, subprocess, sys, threading, time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv('SHOWROOM_DATA', ROOT/'showroom/data'))

class Photo:
    def __init__(self):
        self.request = self.process = self.result = self.error = None
        self.guard = threading.Lock()

    def change(self, request, now):
        with self.guard:
            if request == self.request:
                return
            if self.process and self.process.poll() is None:
                self.process.kill()
            self.request = request
            self.process = self.error = self.result = self.still = None
            self.deadline = now+3
            self.expires = now+12

    def render(self, request, frame):
        code, nonce, category, source = request
        try:
            if not re.fullmatch('[0-9a-f]{32}',code):
                raise ValueError('Invalid photo ID')
            photo = DATA/(code+'.jpg')
            if not photo.is_file():
                raise FileNotFoundError(photo)
            payload = cv2.imencode('.png',frame)[1].tobytes()
            with self.guard:
                if self.request != request:
                    return
                p = self.process = subprocess.Popen(
                    [sys.executable,str(ROOT/'RTV-main/photo_worker.py'),str(photo),category,source],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW)
            start = time.perf_counter()
            try:
                raw,_ = p.communicate(payload,timeout=240)
            except subprocess.TimeoutExpired:
                p.kill()
                p.communicate()
                raise
            if p.returncode:
                raise RuntimeError('FASHN worker exit %d'%p.returncode)
            image = cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError('Invalid FASHN response')
            with self.guard:
                if self.request == request:
                    self.result = image
                    self.still = None
                    self.expires = time.perf_counter()+60
                    print('HD photo ready in %.2fs'%(time.perf_counter()-start),flush=True)
        except Exception as exc:
            with self.guard:
                if self.request == request:
                    print('HD photo failed:',exc,flush=True)
                    self.still = None
                    self.error = 'Photo failed. Tap to retry.'

    def update(self, frame, now, dark):
        if self.result is not None:
            if now >= self.expires:
                self.result = None
                self.error = 'Tap again to retake'
                return frame,self.error
            return self.result, 'Ready · Tap again to retake'
        if self.error:
            return frame,self.error
        if not self.request[1]:
            return frame,'Tap a look to take a photo'
        if self.deadline is not None:
            if now >= self.expires:
                self.error = 'Camera timeout · Tap to retry'
                return frame,self.error
            if frame is None or dark:
                self.deadline = now+3
                return frame,'Check camera and lighting'
            if now < self.deadline:
                return frame,'Hold still · %d s'%int(self.deadline-now+1)
            self.deadline = None
            self.started = now
            self.still = frame
            threading.Thread(target=self.render,args=(self.request,frame),daemon=True).start()
        return self.still, 'Creating HD photo · %d s'%int(now-self.started)
