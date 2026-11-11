import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>{title}</title>
<style>body{{background:#111;color:#eee;font-family:sans-serif;margin:12px}}img{{max-width:100%}}
a{{color:#9cf;margin-right:10px}}p{{margin:8px 0}}</style></head><body>
<img src="/stream">
{controls}</body></html>"""


class MjpegServer:
    def __init__(self, port, width=1280, quality=70, fps=20.0, title="camera", controls=""):
        self.width = width
        self.quality = quality
        self.period = 1.0 / max(fps, 1.0)
        self.cond = threading.Condition()
        self.jpeg = None
        self.seq = 0
        self.commands = queue.Queue()
        self.last_publish = 0.0
        page = PAGE.format(title=title, controls=controls).encode()
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                url = urlparse(self.path)
                if url.path == "/favicon.ico":
                    self.send_response(204)
                    self.end_headers()
                elif url.path not in ("/set", "/stream"):
                    body = page
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif url.path == "/set":
                    server.commands.put({k: v[-1] for k, v in parse_qs(url.query).items()})
                    self.send_response(303)
                    self.send_header("Location", "/")
                    self.end_headers()
                elif url.path == "/stream":
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    seen = -1
                    try:
                        while True:
                            with server.cond:
                                server.cond.wait_for(lambda: server.seq != seen, timeout=2.0)
                                if server.seq == seen or server.jpeg is None:
                                    continue
                                seen, data = server.seq, server.jpeg
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        pass

        self.httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def publish(self, canvas, now):
        if now - self.last_publish < self.period:
            return
        self.last_publish = now
        img = canvas
        if img.shape[1] > self.width:
            scale = self.width / img.shape[1]
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            with self.cond:
                self.jpeg = buf.tobytes()
                self.seq += 1
                self.cond.notify_all()

    def close(self):
        self.httpd.shutdown()
