"""Sorties independantes a partir d'un seul flux encode (MPEG-TS).

Chaque destination a son propre ffmpeg `-c copy` supervise : si l'une tombe, elle se
reconnecte seule, sans toucher aux autres (ni a l'encodeur).
"""
import queue, socket, subprocess, sys, threading, time
from urllib.parse import urlsplit


def resolve(url):
    """ffmpeg statique : pas de DNS -> on resout le nom d'hote ici (a chaque connexion)."""
    u = urlsplit(url)
    if not u.hostname:
        return url
    try:
        ip = socket.getaddrinfo(u.hostname, u.port or 1935, socket.AF_INET)[0][4][0]
    except OSError:
        return url
    return url.replace(u.netloc, u.netloc.replace(u.hostname, ip), 1)


TS = 188


class TsGate:
    """Aligne un flux MPEG-TS sur des paquets de 188 octets et, tant que wait_key est vrai,
    retient tout jusqu'a une image cle (indicateur d'acces aleatoire), precedee des
    derniers PAT/PMT : un nouveau destinataire demarre ainsi proprement."""

    def __init__(self, wait_key=True):
        self.buf = b""
        self.wait_key = wait_key
        self.pat = self.pmt = None

    def _align(self):
        b, i = self.buf, 0
        while i + 2 * TS <= len(b):
            if b[i] == 0x47 and b[i + TS] == 0x47:
                self.buf = b[i:]
                return True
            i += 1
        self.buf = b[i:]
        return False

    def push(self, data):
        self.buf += data
        if self.buf[:1] != b"\x47" and not self._align():
            return b""
        n = len(self.buf) // TS
        pkts = [self.buf[k * TS:(k + 1) * TS] for k in range(n)]
        self.buf = self.buf[n * TS:]
        out = []
        for p in pkts:
            pid = ((p[1] & 0x1F) << 8) | p[2]
            if pid == 0:
                self.pat = p
            elif pid == 0x1000:                # PID PMT par defaut du muxer ffmpeg
                self.pmt = p
            if self.wait_key:
                key = pid not in (0, 0x1000) and (p[3] & 0x20) and p[4] > 0 and (p[5] & 0x40)
                if not key:
                    continue
                self.wait_key = False
                out += [x for x in (self.pat, self.pmt) if x]
            out.append(p)
        return b"".join(out)


class Pusher(threading.Thread):
    def __init__(self, name, make_cmd, retry=3.0, keyframe_start=False):
        super().__init__(daemon=True)
        self.name, self.make_cmd, self.retry = name, make_cmd, retry
        self.keyframe_start = keyframe_start
        self.proc = None
        self.q = queue.Queue(maxsize=64)  # blocs de 64 Ko : ~quelques secondes de tampon

    def feed(self, data):
        try:
            self.q.put_nowait(data)
        except queue.Full:
            pass  # destination bloquee : on jette plutot que de ralentir l'encodeur

    def run(self):
        while True:
            while not self.q.empty():          # repartir sur du frais
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    break
            p = self.proc = subprocess.Popen(self.make_cmd(), stdin=subprocess.PIPE)
            print(f"[{self.name}] connexion", flush=True)
            gate = TsGate(True) if self.keyframe_start else None
            try:
                while p.poll() is None:
                    try:
                        data = self.q.get(timeout=1)
                    except queue.Empty:
                        continue
                    if gate:
                        data = gate.push(data)
                        if not data:
                            continue
                    p.stdin.write(data)
                    p.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
            try:
                p.kill()
            except OSError:
                pass
            p.wait()
            print(f"[{self.name}] coupee, nouvel essai dans {self.retry:.0f}s", flush=True)
            time.sleep(self.retry)


def distribute(src_fd, pushers):
    import os
    while True:
        data = os.read(src_fd, 65536)
        if not data:
            return
        for p in pushers:
            p.feed(data)
