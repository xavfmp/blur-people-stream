#!/usr/bin/env python3
"""Floute les personnes d'un flux RTSP (CPU uniquement).

Config par variables d'environnement (jamais de mot de passe dans le code) :
  RTSP_IN        URL du flux source (obligatoire)
  OUT            destination ffmpeg : fichier (.mp4/.ts) ou URL rtsp://, rtmp://  (def: out.mp4)
  OUT2           2e destination optionnelle, meme encodage ; chaque sortie se reconnecte seule
                 sans couper l'autre (voir relay.py). rtmp://... = direct (ex. YouTube) ;
                 tcp://127.0.0.1:9100 = vers le service ytfeed.py (image d'attente si coupure)
  WIDTH/HEIGHT   résolution du flux (def: 1920x1080)
  FPS            cadence de sortie (def: 25)
  MODEL          chemin du modèle ONNX (def: yolo11n.onnx à côté du script)
  CONF           seuil de confiance (def: 0.25, bas = on préfère flouter trop)
  DETECT_EVERY   détecter 1 image sur N (def: 2)
  HOLD_SEC       durée de maintien du flou après dernière détection (def: 1.5)
  MARGIN         agrandissement des boîtes en ratio (def: 0.20)
  THREADS        threads ONNX pour la détection globale (def: 3)
  TILES          1 = scan par tuiles pleine résolution pour les personnes lointaines (def: 1)
  TILE_Y0        début de la zone scannée, en fraction de la hauteur (def: 0.35 = sous l'horizon)
  TILE_PERIOD    durée visée d'un cycle complet de tuiles, en s (def: 1.0)
  TILE_THREADS   threads ONNX du thread de tuiles (def: 2)
  MAX_SEC        arrêt après N secondes (0 = infini, pour les tests)
"""
import math, os, queue, subprocess, sys, threading, time
import cv2
import numpy as np
import onnxruntime as ort

E = os.environ.get
W, H = int(E("WIDTH", 1920)), int(E("HEIGHT", 1080))
FPS = int(E("FPS", 25))
CONF = float(E("CONF", 0.25))
EVERY = int(E("DETECT_EVERY", 2))
HOLD = int(float(E("HOLD_SEC", 1.5)) * FPS)
MARGIN = float(E("MARGIN", 0.20))
THREADS = int(E("THREADS", 3))
MAX_SEC = float(E("MAX_SEC", 0))
TILES = E("TILES", "1") == "1"
TILE_Y0 = float(E("TILE_Y0", 0.35))
TILE_PERIOD = float(E("TILE_PERIOD", 1.0))
TILE_THREADS = int(E("TILE_THREADS", 2))
OUT = E("OUT", "out.mp4")
OUT2 = E("OUT2", "")
MODEL = E("MODEL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolo11n.onnx"))
SRC = E("RTSP_IN")
if not SRC:
    sys.exit("RTSP_IN manquant")

cv2.setNumThreads(2)
S = 640


def make_session(threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    return ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])


sess = make_session(THREADS)
inp = sess.get_inputs()[0].name


def detect(img, session):
    """Boîtes personnes (x1,y1,x2,y2) en pixels de `img` (letterbox 640x640 interne)."""
    h0, w0 = img.shape[:2]
    scale = min(S / w0, S / h0)
    nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
    padx, pady = (S - nw) // 2, (S - nh) // 2
    small = img if (nw, nh) == (w0, h0) else cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((S, S, 3), 114, np.uint8)
    canvas[pady:pady + nh, padx:padx + nw] = small
    blob = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    out = session.run(None, {inp: np.ascontiguousarray(blob)})[0][0].T  # (8400, 84)
    scores = out[:, 4]  # classe 0 = person
    keep = scores > CONF
    if not keep.any():
        return []
    o, s = out[keep], scores[keep]
    cx, cy, bw, bh = o[:, 0], o[:, 1], o[:, 2], o[:, 3]
    boxes = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], 1)
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), s.tolist(), CONF, 0.5)
    res = []
    for i in np.array(idx).flatten():
        x, y, w, h = boxes[i]
        x1, y1 = (x - padx) / scale, (y - pady) / scale
        x2, y2 = (x + w - padx) / scale, (y + h - pady) / scale
        mx, my = (x2 - x1) * MARGIN, (y2 - y1) * MARGIN
        res.append((max(0, int(x1 - mx)), max(0, int(y1 - my)),
                    min(w0, int(x2 + mx)), min(h0, int(y2 + my))))
    return res


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0


def add_zone(active, box, n):
    """Met à jour une zone existante (même personne) ou en crée une."""
    for z in active:
        if iou(z[0], box) > 0.4:
            z[0], z[1] = box, n
            return
    active.append([box, n])


def tile_positions(total, T, stride):
    if total <= T:
        return [0]
    k = math.ceil((total - T) / stride) + 1
    return [round(i * (total - T) / (k - 1)) for i in range(k)]


# --- tuiles : zone pleine résolution, scannée en tâche de fond --------------
T = S
tiles = []
if TILES:
    y0 = int(H * TILE_Y0)
    ys = [max(0, H - T)] if (H - y0) - T < 0.25 * T else [y0 + p for p in tile_positions(H - y0, T, int(T * 0.8))]
    xs = tile_positions(W, T, int(T * 0.8))
    tiles = [(x, y) for y in ys for x in xs]
tile_q = queue.SimpleQueue()   # résultats : (n_image, [boîtes])
tile_slot = {"frame": None, "want": threading.Event()}
stop = threading.Event()
tile_stat = {"cycles": 0}


def tile_worker():
    tsess = make_session(TILE_THREADS)
    while not stop.is_set():
        tile_slot["want"].set()                      # demande une image à la boucle principale
        while tile_slot["frame"] is None and not stop.is_set():
            time.sleep(0.01)
        if stop.is_set():
            return
        n_img, fr = tile_slot["frame"]
        tile_slot["frame"] = None
        t = time.time()
        found = []
        for (x, y) in tiles:
            for (a, b, c, d) in detect(fr[y:y + T, x:x + T], tsess):
                found.append((a + x, b + y, c + x, d + y))
        tile_q.put((n_img, found))
        tile_stat["cycles"] += 1
        rest = TILE_PERIOD - (time.time() - t)
        if rest > 0:
            stop.wait(rest)


def pixelate(frame, b):
    x1, y1, x2, y2 = b
    if x2 - x1 < 4 or y2 - y1 < 4:
        return
    roi = frame[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    k = max(2, min(w, h) // 8)  # ~8 blocs sur le petit côté, irréversible
    tiny = cv2.resize(roi, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA)
    frame[y1:y2, x1:x2] = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_NEAREST)


rd = subprocess.Popen(
    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-rtsp_transport", "tcp",
     "-timeout", "10000000", "-i", SRC, "-an", "-vf", f"scale={W}:{H}",
     "-pix_fmt", "bgr24", "-f", "rawvideo", "-"],
    stdout=subprocess.PIPE, bufsize=W * H * 3 * 2)
fmt = ["-f", "rtsp", "-rtsp_transport", "tcp"] if OUT.startswith("rtsp") else \
      (["-f", "flv"] if OUT.startswith("rtmp") else [])


if OUT2:
    # Un seul encodage (MPEG-TS) distribue a deux ffmpeg `-c copy` independants : la chute
    # d'une destination ne coupe pas l'autre (YouTube garde la meme URL de video).
    from relay import Pusher, distribute, resolve
    out_args = ["-f", "mpegts", "-flush_packets", "1", "-"]
    wr = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
         "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
         "-crf", "26", "-g", str(FPS * 2), "-pix_fmt", "yuv420p", *out_args],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    base = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-probesize", "2000000",
            "-analyzeduration", "3000000", "-f", "mpegts", "-i", "-"]
    pushers = [
        Pusher("principal", lambda: [*base, "-c", "copy", *fmt, OUT]),
        Pusher("youtube", (lambda: [*base, "-c", "copy", "-f", "mpegts", "-flush_packets", "1", OUT2])
               if OUT2.startswith("tcp:") else   # service ytfeed local (image d'attente si coupure)
               (lambda: [*base, "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                         "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
                         "-f", "flv", resolve(OUT2)])),
    ]
    for p_ in pushers:
        p_.start()
    threading.Thread(target=distribute, args=(wr.stdout.fileno(), pushers), daemon=True).start()
else:
    wr = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
         "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
         "-crf", "26", "-g", str(FPS * 2), "-pix_fmt", "yuv420p", *fmt, OUT],
        stdin=subprocess.PIPE)

active = []  # [boîte, dernière image vue]
if tiles:
    print(f"tuiles : {len(tiles)} x {T}px, zone y>={int(H * TILE_Y0)}", flush=True)
    threading.Thread(target=tile_worker, daemon=True).start()
tile_new = 0
n, t0, t_det, n_det = 0, time.time(), 0.0, 0
nbytes = W * H * 3
try:
    while True:
        buf = rd.stdout.read(nbytes)
        if len(buf) < nbytes:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy()
        if n % EVERY == 0:
            t = time.time()
            for b in detect(frame, sess):
                add_zone(active, b, n)
            t_det += time.time() - t
            n_det += 1
        if tiles and tile_slot["want"].is_set() and tile_slot["frame"] is None:
            tile_slot["want"].clear()
            tile_slot["frame"] = (n, frame.copy())   # image non floutée, pour le thread
        while not tile_q.empty():
            _, found = tile_q.get()
            for b in found:
                if not any(iou(z[0], b) > 0.4 for z in active):
                    tile_new += 1
                add_zone(active, b, n)
        active = [z for z in active if n - z[1] <= HOLD]
        for b, _ in active:
            pixelate(frame, b)
        wr.stdin.write(frame.tobytes())
        n += 1
        if n % (FPS * 5) == 0:
            dt = time.time() - t0
            print(f"{n} img | {n / dt:.1f} fps | détection {1000 * t_det / max(1, n_det):.0f} ms"
                  f" | {len(active)} zones | tuiles: {tile_stat['cycles']} cycles, {tile_new} zones ajoutées", flush=True)
        if MAX_SEC and time.time() - t0 > MAX_SEC:
            break
finally:
    stop.set()
    for p in (rd, wr):
        try:
            p.stdin and p.stdin.close()
        except Exception:
            pass
    rd.terminate(); wr.wait(timeout=30)
    dt = time.time() - t0
    print(f"FIN : {n} images en {dt:.1f}s = {n / max(dt, 1e-9):.1f} fps", flush=True)
