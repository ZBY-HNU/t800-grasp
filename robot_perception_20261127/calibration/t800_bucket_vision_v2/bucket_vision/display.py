"""Local/tunnel HTTP viewer. Image and metadata are delivered atomically."""
import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Display:
    def __init__(self, host, port, max_age=1.5):
        self.lock = threading.Lock()
        self.max_age = max_age
        self.seq = 0
        self.value = dict(state='WAITING_FOR_CAMERA', pose_valid=False, mode='live')
        self.jpeg = b''
        self.received = 0.
        display = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                path = self.path.split('?')[0]
                if path == '/':
                    body = Path(__file__).with_name('viewer.html').read_bytes()
                    kind = 'text/html; charset=utf-8'
                elif path in ('/frame', '/status', '/frame.jpg'):
                    value, jpeg = display.snapshot()
                    if path == '/frame.jpg':
                        body, kind = jpeg, 'image/jpeg'
                    else:
                        if path == '/frame':
                            value['jpeg'] = base64.b64encode(jpeg).decode('ascii')
                        body = json.dumps(value, allow_nan=False).encode()
                        kind = 'application/json'
                else:
                    self.send_error(404); return
                self.send_response(200)
                self.send_header('Content-Type', kind)
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                try: self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError): pass

            def log_message(self, *_): pass

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def update(self, value, jpeg, capture_received):
        with self.lock:
            self.seq += 1
            self.value = dict(value, sequence=self.seq)
            self.jpeg = bytes(jpeg)
            self.received = capture_received

    def snapshot(self):
        with self.lock:
            value, jpeg = dict(self.value), self.jpeg
            age = time.monotonic()-self.received if self.received else None
        value['age_s'] = age
        if age is None or age > self.max_age:
            value.update(state='STALE_CAMERA' if jpeg else 'WAITING_FOR_CAMERA',
                         pose_valid=False, handle_pose=None, point=None,
                         tag_candidate_point=None)
        return value, jpeg

    def close(self):
        self.server.shutdown()
        self.server.server_close()
