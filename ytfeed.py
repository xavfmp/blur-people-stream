#!/usr/bin/env python3
"""Alimente YouTube en continu : flux flouté quand il est la, image d'attente sinon.

Recoit en local (TCP, MPEG-TS) le flux de blur.py, et maintient UNE connexion RTMP vers
YouTube qui ne tombe pas quand la camera ou blur.py s'arrete : on bascule alors sur un clip
d'attente pre-encode (meme encodage), puis on revient au direct a la prochaine image cle.

Config (variables d'environnement) :
  YT_URL        rtmp://a.rtmp.youtube.com/live2/CLE   (obligatoire)
  STANDBY       clip d'attente .ts                     (def: standby.ts a cote du script)
  FEED_PORT     port TCP local d'ecoute                (def: 9100)
  LIVE_TIMEOUT  secondes sans donnees avant bascule    (def: 3)
"""
import os, queue, socket, subprocess, sys, threading, time

from relay import Pusher, TsGate, resolve

E = os.environ.get
YT_URL = E("YT_URL")
if not YT_URL:
    sys.exit("YT_URL manquant")
HERE = os.path.dirname(os.path.abspath(__file__))
STANDBY = E("STANDBY", os.path.join(HERE, "standby.ts"))
PORT = int(E("FEED_PORT", 9100))
LIVE_TIMEOUT = float(E("LIVE_TIMEOUT", 3))


TAP = E("TAP_FILE")          # diagnostic : copie des 20 premiers Mo envoyes a YouTube
tap_left = 20_000_000


def tap(data):
    global tap_left
    if TAP and tap_left > 0:
        with open(TAP, "ab") as f:
            f.write(data[:tap_left])
        tap_left -= len(data)


def log(msg):
    print(msg, flush=True)


FPS = int(E("FPS", 25))


def yt_cmd():
    # Horodatage recale image par image (N/FPS) : continu et regulier meme quand on bascule
    # entre direct et attente (les horodatages bruts des deux sources se chevauchent).
    # L'audio silencieux (AAC) n'est PAS cadence en temps reel : il suit la video.
    return ["ffmpeg", "-hide_banner", "-loglevel", E("FFLOG", "error"),
            "-probesize", "2000000", "-analyzeduration", "3000000", "-f", "mpegts", "-i", "-",
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-bsf:v", f"setts=ts=N/{FPS}/TB",
            "-c:a", "aac", "-b:a", "128k", "-f", "flv", resolve(YT_URL)]


q = queue.Queue()
live_gen = 0
standby_gen = 0
standby_proc = None


def live_reader(conn, gen):
    try:
        while True:
            data = conn.recv(65536)
            if not data:
                break
            q.put(("live", gen, data))
    except OSError:
        pass
    q.put(("live_eof", gen, b""))
    conn.close()


def acceptor():
    global live_gen
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", PORT))
    srv.listen(1)
    log(f"ecoute sur 127.0.0.1:{PORT}")
    while True:
        conn, _ = srv.accept()
        live_gen += 1
        log("flux flouté : connexion entrante")
        threading.Thread(target=live_reader, args=(conn, live_gen), daemon=True).start()


def standby_reader(proc, gen):
    while True:
        data = proc.stdout.read1(65536) if hasattr(proc.stdout, "read1") else proc.stdout.read(65536)
        if not data:
            return
        q.put(("standby", gen, data))


def start_standby():
    global standby_proc, standby_gen
    stop_standby()
    standby_gen += 1
    standby_proc = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-re", "-stream_loop", "-1",
         "-i", STANDBY, "-c", "copy", "-f", "mpegts", "-flush_packets", "1", "-"],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    threading.Thread(target=standby_reader, args=(standby_proc, standby_gen), daemon=True).start()


def stop_standby():
    global standby_proc
    if standby_proc:
        try:
            standby_proc.kill()
            standby_proc.wait()
        except OSError:
            pass
        standby_proc = None


def main():
    pusher = Pusher("youtube", yt_cmd, keyframe_start=True)
    pusher.start()
    threading.Thread(target=acceptor, daemon=True).start()
    mode, last_live = "standby", 0.0
    live_gate, gate_gen = TsGate(True), -1
    standby_gate = TsGate(True)
    start_standby()
    log("mode : attente")
    while True:
        try:
            tag, gen, data = q.get(timeout=0.5)
        except queue.Empty:
            tag, gen, data = None, 0, b""
        now = time.time()
        if tag == "live" and gen == live_gen:
            if gen != gate_gen:                      # nouvelle connexion : repartir d'une image cle
                gate_gen, live_gate = gen, TsGate(True)
            last_live = now
            out = live_gate.push(data)
            if out:
                if mode != "live":
                    mode = "live"
                    stop_standby()
                    log("mode : direct")
                tap(out)
                pusher.feed(out)
        elif tag == "live_eof" and gen == live_gen:
            last_live = 0.0
        elif tag == "standby" and gen == standby_gen and mode == "standby":
            out = standby_gate.push(data)
            if out:
                tap(out)
                pusher.feed(out)
        if mode == "live" and now - last_live > LIVE_TIMEOUT:
            mode = "standby"
            standby_gate = TsGate(True)
            start_standby()
            log("mode : attente (plus de flux)")


if __name__ == "__main__":
    main()
