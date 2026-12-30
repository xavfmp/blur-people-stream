<!-- translated-from: README.md 7e0736c02ec1fe0f05d3e29a93bc1fe6be85060f -->
# rgpd-stream

[Français](README.md) · **English**

Automatically blurs people in an RTSP video stream (webcam, IP camera) before republishing it on the
internet, **with no GPU**. Designed for a beach camera filming in 1080p. (“RGPD” is the French name of
the GDPR.)

> Automatic blurring greatly reduces the risk but **does not guarantee 100% anonymity**. Depending on
> the use (public broadcast, video surveillance), informing people and having a legal basis remain your
> responsibility.

## How it works

```
RTSP camera → ffmpeg (decoding) → person detection → pixelation → ffmpeg (x264) → RTMP / file
```

1. **Detection**: a small YOLO11n model (ONNX, CPU) finds people in the image scaled down to 640 px. One
   frame in two is analyzed; between two analyses the areas are reused.
2. **Distant people**: a second thread analyzes a few 640 px “tiles” at full resolution on the lower part
   of the image (the beach), about once per second.
3. **Blur**: each box is enlarged by 20% then pixelated (irreversible mosaic). The original image is never
   sent.
4. **Hold**: an area stays blurred for 1.5 s after its last detection to avoid flickering.
5. **Output**: real-time x264 encoding to a file or an `rtmp://` / `rtsp://` URL.

## Measured performance

Xeon E-2388G, no GPU, only a few cores allocated (low-priority service): about 24 frames/s on a 1080p stream
at 25 fps, ~660 MB of RAM.

## Limitations

- People who are very far away (a few dozen pixels tall), especially in mist, may escape detection. At that
  size they are in practice not identifiable.
- About one second of latency.
- The detector may wrongly blur an object (post, shadow): this is intended, better to blur too much than too
  little.

## Installation

```bash
pip install -r requirements.txt            # numpy, opencv, onnxruntime
pip install -r requirements-export.txt     # once only, to export the model
python export_model.py                     # creates yolo11n.onnx
```

`ffmpeg` must be installed and available in the `PATH`.

## Usage

The camera password must not be written in the code: pass it through the environment.

```bash
export RTSP_IN='rtsp://USER:PASSWORD@CAMERA_IP/path'
export OUT='rtmp://SERVER_IP/app/key'       # or a file: out.mp4
python blur.py
```

Variables: `WIDTH`/`HEIGHT`, `FPS`, `CONF` (threshold, 0.25), `DETECT_EVERY`, `HOLD_SEC`, `MARGIN`, `THREADS`,
`TILES`, `TILE_Y0` (start of the tile area, as a fraction of the height), `MAX_SEC` (stop after N seconds, for
testing). See the header of `blur.py`.

Notes:
- Some static ffmpeg builds crash on DNS resolution: use IP addresses in URLs (or let `relay.py` resolve the
  name for additional outputs).
- `OUT2` allows a second destination (see `relay.py` and `ytfeed.py`, which keeps a YouTube live stream going
  with a standby image when the source drops; you must provide your own `standby.png` image and generate
  `standby.ts` as shown in `rgpd-ytfeed.env.example`).

## Automatic start (systemd)

`rgpd-blur.service` and `rgpd-ytfeed.service` are examples. Secrets go in a file readable only by root (see
`rgpd-blur.env.example`):

```bash
sudo cp rgpd-blur.env.example /etc/rgpd-blur.env && sudo chmod 600 /etc/rgpd-blur.env
sudo cp rgpd-blur.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now rgpd-blur
```

Adapt the paths (`/opt/rgpd-blur`) and the CPU/RAM limits to your machine.

## Model license

The script does not include any model weights. The Ultralytics YOLO11 weights are under the AGPL-3.0 license:
using and redistributing them is subject to that license.

## Code license

MIT, see [LICENSE](LICENSE) (excluding the model weights, see above).
