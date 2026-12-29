from pathlib import Path
from functools import lru_cache
from ipaddress import ip_address
import io
import json
import os
import secrets
import socket
import sqlite3
import subprocess
import uuid
import threading
import time
from werkzeug.serving import make_server

from flask import Flask, abort, jsonify, redirect, render_template, request, send_from_directory
from PIL import Image
if __package__:
    from . import import_looks
else:
    import import_looks

BASE = Path(__file__).resolve().parent
SAMPLES = BASE.parent / "RTV-main/assets/garment_images"
DATA = Path(os.environ.get("SHOWROOM_DATA", BASE / "data"))
DATA.mkdir(parents=True, exist_ok=True)
DB = DATA / "collection.sqlite"
STUDENT_DIR = BASE.parent / "RTV-main/checkpoints/conditioned_v1/live"
EXPERIMENTAL = os.getenv("SHOWROOM_STUDENT") == "1"
SLOT = 2 if EXPERIMENTAL else 1
PUBLIC_DIR=STUDENT_DIR.parents[1]/'public_v2/live'
PUBLIC_NAMES={'onyx':'Onyx long sleeve','ivory':'Ivory shirt','ruffle':'White ruffle'}
RTV_NAMES={'coat':'Coat','han':'Han outfit','dress':'Dress'}
def pretrained(name):
    return BASE.parent/'training-data/pretrained'/(name+'_seq_vmssdp2ta_576')

def student_items():
    items=[]
    if EXPERIMENTAL and (STUDENT_DIR/"export.json").is_file():
        items.extend(dict(id="student_"+name,name="Test · "+name.title(),photo="/student/"+name)
            for name in ("rose","jersey") if (STUDENT_DIR/(name+".plan")).is_file())
    if (PUBLIC_DIR/'export.json').is_file():
        items.extend(dict(id='student_'+name,name='Preview · '+title,photo='/student/'+name)
            for name,title in PUBLIC_NAMES.items() if (PUBLIC_DIR/(name+'.plan')).is_file() and (PUBLIC_DIR/(name+'.png')).is_file())
    for name,title in RTV_NAMES.items():
        folder=pretrained(name)
        try:
            plan=json.loads((folder/'latest_net_G.result.json').read_text())['plan']
        except (ValueError,OSError,KeyError):
            continue
        if plan in ('latest_net_G.l3.plan','latest_net_G.l5.plan') and (folder/plan).is_file() and (folder/'latest_net_G.validation.jpg').is_file():
            items.append(dict(id='rtv_'+name,name='RTV · '+title,photo='/student/'+name))
    return items
app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
PAIR = secrets.token_urlsafe(18)
OWNER = secrets.token_urlsafe(24)
PORT = int(os.environ.get("SHOWROOM_PORT", "8787"))
TLS_PORT = int(os.environ.get("SHOWROOM_TLS_PORT", "8788"))
lock = threading.RLock()
controller = None
expires = time.monotonic() + 300
signal = {}
capture_id = None
capture_time = 0


def reset():
    global PAIR, controller, expires, capture_id
    capture_id = None
    PAIR = secrets.token_urlsafe(18)
    controller = None
    expires = time.monotonic() + 300
    signal.clear()
    qr_image.cache_clear()


@app.before_request
def authorize():
    global expires
    if request.endpoint in ("static", "sample", "photos", "owner"):
        return
    with lock:
        if time.monotonic() > expires:
            reset()
        if request.path.startswith("/api/"):
            if request.view_args is None or request.view_args.get("token") != PAIR:
                abort(410)
            if not ip_address(request.remote_addr).is_loopback or request.endpoint == "relay" and request.method == "POST":
                if not controller or request.cookies.get("controller") != controller:
                    abort(410)
                expires = time.monotonic() + 1800


@app.post("/api/<token>/end")
def end(token):
    local()
    with lock:
        reset()
    return "", 204


@app.route("/api/<token>/signal", methods=["GET", "POST", "PUT"])
def relay(token):
    with lock:
        if token != PAIR:
            abort(410)
        if request.method == "GET":
            return jsonify(signal)
        if not request.content_length or request.content_length > 65536:
            abort(400)
        body = request.get_json()
        if not isinstance(body, dict) or not isinstance(body.get("id"), str):
            abort(400)
        if request.method == "PUT":
            local()
            if body["id"] != signal.get("id"):
                abort(409)
            signal["answer"] = body.get("answer")
        else:
            signal.clear()
            if body.get("offer"):
                signal.update(id=body["id"], offer=body["offer"])
        return "", 204


SAMPLE_NAMES = {
    "lab_03": "Black Mountain Graphic Tee",
    "lab_04": "Mist Grey Crewneck Tee",
    "lab_07": "Charcoal Polo Shirt",
    "jin_17": "Berry Balloon-Sleeve Blouse",
    "jin_18": "Olive Bow-Motif Sweater",
    "jin_22": "Sage Tailored Blazer",
}


def init():
    with sqlite3.connect(DB) as db:
        db.execute("CREATE TABLE IF NOT EXISTS garments (id TEXT PRIMARY KEY, name TEXT, photo TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS display (slot INTEGER PRIMARY KEY, garment TEXT)")
        db.execute("CREATE TABLE IF NOT EXISTS photo_options (id TEXT PRIMARY KEY, category TEXT, source TEXT)")
        if not db.execute("SELECT 1 FROM garments LIMIT 1").fetchone():
            for code in ("lab_03", "lab_04", "lab_07", "jin_17", "jin_18", "jin_22"):
                if (SAMPLES / (code + "_white_bg.jpg")).exists():
                    db.execute("INSERT INTO garments VALUES (?, ?, ?)", (code, SAMPLE_NAMES[code], "/sample/" + code + "_white_bg.jpg"))
        for code, name in SAMPLE_NAMES.items():
            db.execute("UPDATE garments SET name=? WHERE id=? AND name=?",
                       (name, code, code.replace("_", " ").title()))
        plan = BASE.parent / "RTV-main/checkpoints/author_recurrent_v1/recurrent-five-pass.l5.plan"
        if plan.is_file() and (SAMPLES / "rose_rnn.jpg").is_file():
            db.execute("INSERT OR IGNORE INTO garments VALUES (?,?,?)",
                       ("rose_rnn", "Rose Gathered Blouse", "/sample/rose_rnn.jpg"))
        db.execute("INSERT OR IGNORE INTO display SELECT 1,id FROM garments ORDER BY rowid LIMIT 1")
        if student_items():
            db.execute("INSERT OR IGNORE INTO display VALUES (2,?)",(student_items()[0]["id"],))


def phone_url():
    host = os.environ.get("SHOWROOM_HOST")
    if not host:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            try:
                sock.connect(("192.0.2.1", 80))
                host = sock.getsockname()[0]
            except OSError:
                host = socket.gethostbyname(socket.gethostname())
    return f"https://{host}:{TLS_PORT}/mobile/{PAIR}"


def local():
    if not ip_address(request.remote_addr).is_loopback:
        abort(403)


@app.get("/")
def display():
    local()
    return render_template("store.html", mode="display", pair=PAIR, url=phone_url())


@app.get("/qr.svg")
def qr():
    local()
    return qr_image(phone_url())


@lru_cache(maxsize=1)
def qr_image(url):
    svg = subprocess.check_output(["node", str(BASE / "qr.js"), url], text=True)
    return svg, 200, {"Content-Type": "image/svg+xml"}


@app.get("/mobile/<token>")
def mobile(token):
    global controller, expires
    with lock:
        if token != PAIR or controller and request.cookies.get("controller") != controller:
            return "Pairing unavailable. Scan a fresh code on the display.", 410
        controller = controller or secrets.token_urlsafe(24)
        expires = time.monotonic() + 1800
        response = app.make_response(render_template("store.html", mode="mobile", pair=PAIR))
        response.set_cookie("controller", controller, httponly=True, secure=True, samesite="Strict")
        response.headers["Cache-Control"] = "no-store"
        return response


@app.get("/api/<token>/collection")
def collection(token):
    if token != PAIR:
        abort(404)
    with lock, sqlite3.connect(DB) as db:
        db.row_factory = sqlite3.Row
        items = [dict(row) for row in db.execute("""SELECT g.*, p.category, p.source FROM garments g
            LEFT JOIN photo_options p ON p.id=g.id ORDER BY g.rowid DESC""")]
        for item in items:
            if item["photo"].startswith("/photos/") and not item["id"].startswith("g_"):
                item["category"] = item["category"] or "tops"
                item["source"] = item["source"] or "flat-lay"
        additions=student_items()
        if (PUBLIC_DIR.parent/'best.pt').is_file():
            additions=[dict(id='live_'+i['id'],name='Live beta · '+i['name'],photo=i['photo'])
                for i in items if len(i['id'])==32 and i.get('category')=='tops' and i.get('source')=='flat-lay']+additions
        items=additions+items if EXPERIMENTAL else items+additions
        selected = db.execute("SELECT garment FROM display WHERE slot=?",(SLOT,)).fetchone()
        return jsonify(items=items, selected=selected[0] if selected else None, paired=bool(controller),
                       capture=capture_id if ip_address(request.remote_addr).is_loopback else None,
                       fresh=bool(capture_id and time.monotonic()-capture_time < 5))


@app.post("/api/<token>/select/<item>")
def select(token, item):
    global capture_id, capture_time
    if token != PAIR:
        abort(404)
    with lock, sqlite3.connect(DB) as db:
        if token != PAIR:
            abort(410)
        uploaded=(item.startswith('live_') and len(item)==37 and (PUBLIC_DIR.parent/'best.pt').is_file()
            and db.execute("SELECT 1 FROM photo_options WHERE id=? AND category='tops' AND source='flat-lay'",(item[5:],)).fetchone())
        if not uploaded and item not in [i['id'] for i in student_items()] and not db.execute("SELECT 1 FROM garments WHERE id=?", (item,)).fetchone():
            abort(404)
        db.execute("INSERT OR REPLACE INTO display VALUES (?,?)", (SLOT,item))
        capture_id = uuid.uuid4().hex
        capture_time = time.monotonic()
    return "", 204


@app.route("/owner", methods=["GET", "POST"])
def owner():
    local()
    error = None
    if request.method == "POST":
        if request.form.get("token") != OWNER:
            abort(403)
        try:
            items=import_looks.collect(request.form,request.files)
            count=import_looks.publish(items,DB,DATA)
            return redirect(f"/owner?added={count}",303)
        except import_looks.INVALID as exc:
            error=str(exc) if isinstance(exc,ValueError) else "Check the archive and image files, then try again."
    return render_template("store.html", mode="owner", owner=OWNER, error=error)


@app.get("/student/<name>")
def student_reference(name):
    if ("rtv_" if name in RTV_NAMES else "student_")+name not in [i["id"] for i in student_items()]:
        abort(404)
    if not ip_address(request.remote_addr).is_loopback and (not controller or request.cookies.get("controller")!=controller):
        abort(403)
    if name in RTV_NAMES:
        with Image.open(pretrained(name)/'latest_net_G.validation.jpg') as im:
            preview=im.crop((im.width//2,0,im.width,im.height//3))
            buf=io.BytesIO()
            preview.save(buf,'JPEG',quality=90)
            return app.response_class(buf.getvalue(),mimetype='image/jpeg')
    return send_from_directory(PUBLIC_DIR if name in PUBLIC_NAMES else STUDENT_DIR,name+".png")

@app.get("/sample/<name>")
def sample(name):
    return send_from_directory(SAMPLES, name)


@app.get("/photos/<name>")
def photos(name):
    if not name.endswith(".jpg"):
        abort(404)
    return send_from_directory(DATA, name)


init()
if __name__ == "__main__":
    print(f"Laptop display: http://127.0.0.1:{PORT}", flush=True)
    tls = make_server("0.0.0.0", TLS_PORT, app, threaded=True, ssl_context="adhoc")
    threading.Thread(target=tls.serve_forever, daemon=True).start()
    app.run(host="127.0.0.1", port=PORT, threaded=True)

