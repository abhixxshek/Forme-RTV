"""Local client for the showroom's existing rotating QR session."""
import os
import re
import threading
import numpy as np
import requests


def qr_pixels(svg):
    # The bundled qr.js emits one unit square for each dark module.
    size = int(re.search(r'viewBox="0 0 (\d+) ', svg)[1])
    if not 21 <= size <= 185:
        raise ValueError("Invalid showroom QR size")
    grid = np.full((size, size), 255, np.uint8)
    for x,y in re.findall(r"M(\d+) (\d+)h1v1h-1z", svg):
        grid[int(y), int(x)] = 0
    return grid


class Showroom:
    def __init__(self):
        self.base = "http://127.0.0.1:" + os.getenv("SHOWROOM_PORT", "8787")
        self.state = (None, "Waiting for showroom", None, False, None)
        self.reset = threading.Event()
        self.http = requests.Session()
        self.http.trust_env = False

    def run(self, stop):
        api = None
        preview=os.getenv('FORME_START_LOOK')
        while not stop.is_set():
            try:
                if not api:
                    html = self.http.get(self.base + "/", timeout=2).text
                    token = re.search(r'data-pair="([\w-]+)"', html)
                    if not token:
                        raise ValueError("No local showroom")
                    api = self.base + "/api/" + token[1]
                    qr = qr_pixels(self.http.get(self.base+"/qr.svg", timeout=4).text)
                if self.reset.is_set():
                    preview=None
                    self.reset.clear()
                    self.http.post(api+"/end", timeout=2).raise_for_status()
                    api = None
                    self.state = (None, "New session", None, False, None)
                    continue
                response = self.http.get(api+"/collection", timeout=2)
                response.raise_for_status()
                data = response.json()
                code = data["selected"]
                # Local demo only. Pairing immediately restores the phone's selection.
                if data['paired']:preview=None
                if preview and any(i['id']==preview for i in data['items']):
                    code=preview
                item = next((i for i in data["items"] if i["id"]==code), {})
                photo = None
                if item.get("category"):
                    nonce = data.get("capture")
                    if not data.get("fresh") and (not self.state[4] or self.state[4][1] != nonce):
                        nonce = None
                    photo = (code,nonce,item["category"],item["source"])
                self.state = (code, item.get("name","Choose a garment"), qr, data["paired"], photo)
                stop.wait(.18)
            except (requests.RequestException, ValueError, KeyError, IndexError, TypeError):
                api = None
                self.state = (None, "Reconnecting", None, False, None)
                stop.wait(.5)
        self.http.close()
