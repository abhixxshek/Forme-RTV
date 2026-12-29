"""GLFW Windows display and direct, frame-matched GPU compositing."""
import glfw
from OpenGL import GL as gl
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import cv2


class Display:
    def __init__(self, hidden=False):
        glfw.default_window_hints()
        glfw.window_hint(glfw.VISIBLE, not hidden)
        self.window = glfw.create_window(1120, 720, "Forme   /   RTV mirror", None, None)
        if not self.window:
            raise RuntimeError("Cannot create native OpenGL display")
        glfw.make_context_current(self.window)
        glfw.swap_interval(0 if hidden else 1)
        print("Display GPU", gl.glGetString(gl.GL_RENDERER).decode(), flush=True)
        gl.glEnable(gl.GL_TEXTURE_2D)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glClearColor(.042, .066, .074, 1)
        self.textures = gl.glGenTextures(3)
        self.sizes = {}
        self.key = None
        self.saved = None
        self.opacity = 100

    def upload(self, index, data):
        h, w, channels = data.shape
        fmt = gl.GL_BGR if channels == 3 else gl.GL_BGRA
        target = gl.GL_TEXTURE_2D
        gl.glBindTexture(target, self.textures[index])
        if self.sizes.get(index) != data.shape:
            self.sizes[index] = data.shape
            for name in (gl.GL_TEXTURE_MIN_FILTER, gl.GL_TEXTURE_MAG_FILTER):
                gl.glTexParameteri(target, name, gl.GL_LINEAR)
            for name in (gl.GL_TEXTURE_WRAP_S, gl.GL_TEXTURE_WRAP_T):
                gl.glTexParameteri(target, name, gl.GL_CLAMP_TO_EDGE)
            gl.glTexImage2D(target, 0, gl.GL_RGBA8, w, h, 0, fmt, gl.GL_UNSIGNED_BYTE, data)
        else:
            gl.glTexSubImage2D(target, 0, 0, 0, w, h, fmt, gl.GL_UNSIGNED_BYTE, data)

    def quad(self, index, x, y, width, height, mirror=True):
        gl.glViewport(x, y, width, height)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.textures[index])
        gl.glBegin(gl.GL_QUADS)
        for u,v in ((0,0),(1,0),(1,1),(0,1)):
            gl.glTexCoord2f(1-u if mirror else u, v)
            gl.glVertex2f(2*u-1, 1-2*v)
        gl.glEnd()

    def panel(self, name, status, qr, paired, fps):
        key = (name, status, id(qr), paired, fps,self.opacity)
        if key == self.key:
            return
        self.key = key
        image = Image.new("RGB", (400, 1000), "#132426")
        draw = ImageDraw.Draw(image)
        def label(y, value, size, color="#eef4f1", bold=False):
            font = ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
            draw.text((34, y), value, fill=color, font=font)
        mint = "#9debc6"
        label(30, "forme.", 55, mint, True)
        label(126, "VIRTUAL FITTING ROOM", 21, mint)
        label(173, name[:26], 24, bold=True)
        label(220, status, 19)
        if paired:
            label(330, "Phone connected", 29, mint, True)
            label(388, "Choose a look on your phone.", 21)
        elif qr is not None:
            label(303, "Scan to choose a look", 25, mint, True)
            side = (330 // len(qr))*len(qr)
            stamp = Image.fromarray(qr).resize((side,side), Image.Resampling.NEAREST)
            image.paste(stamp, ((400-side)//2, 370))
            label(710, "Use the same Wi-Fi network.", 20)
        else:
            label(355, "Connecting to showroom...", 22)
        label(803, "HD photo · FASHN" if fps is None else f"{fps:.1f} neural FPS", 28, mint, True)
        if fps is not None:
            label(845, f"[   ]    Fabric opacity   {self.opacity}%", 20)
        label(877, "F   Full screen     N   New QR", 20)
        label(922, "Esc   Exit mirror", 20)
        self.upload(2, cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR))

    def draw(self, frame, garment, state, snapshot=None):
        w,h = glfw.get_framebuffer_size(self.window)
        if not w or not h:
            return
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        sidebar = min(w//3, int(h*.4))
        height = min(h, int(sidebar*2.5))
        self.panel(*state)
        self.quad(2,w-sidebar,(h-height)//2,sidebar,height,False)
        if frame is not None:
            scale = min((w-sidebar)/frame.shape[1], h/frame.shape[0])
            dw,dh = int(frame.shape[1]*scale), int(frame.shape[0]*scale)
            rect = ((w-sidebar-dw)//2, (h-dh)//2, dw, dh)
            self.upload(0, frame)
            self.quad(0,*rect,mirror=state[-1] is not None)
            if garment is not None:
                self.upload(1, garment)
                gl.glColor4f(1,1,1,self.opacity/100)
                try:
                    self.quad(1,*rect)
                finally:
                    gl.glColor4f(1,1,1,1)
        if snapshot:
            gl.glPixelStorei(gl.GL_PACK_ALIGNMENT, 1)
            rgb = gl.glReadPixels(0,0,w,h,gl.GL_RGB,gl.GL_UNSIGNED_BYTE)
            Image.frombytes("RGB",(w,h),rgb).transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(snapshot)
        glfw.swap_buffers(self.window)

    def fullscreen(self):
        if self.saved:
            glfw.set_window_monitor(self.window, None, *self.saved, glfw.DONT_CARE)
            self.saved = None
        else:
            monitor = glfw.get_primary_monitor()
            mode = glfw.get_video_mode(monitor)
            self.saved = (*glfw.get_window_pos(self.window), *glfw.get_window_size(self.window))
            glfw.set_window_monitor(self.window, monitor, 0, 0, *mode.size, mode.refresh_rate)
