import http.server
import mimetypes
import pathlib
import socketserver
import sys

FILES = [pathlib.Path(p) for p in sys.argv[2:]]
PORT = int(sys.argv[1])


class H(http.server.BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        try:
            i = int(self.path.strip("/").split("?")[0])
            b = FILES[i].read_bytes()
        except Exception:
            self.send_response(404)
            self._cors()
            self.end_headers()
            return
        self.send_response(200)
        self.send_header(
            "Content-Type",
            mimetypes.guess_type(FILES[i].name)[0] or "application/octet-stream",
        )
        self.send_header("Content-Length", str(len(b)))
        self._cors()
        self.end_headers()
        self.wfile.write(b)

    def log_message(self, *a):
        pass


socketserver.TCPServer.allow_reuse_address = True
with socketserver.TCPServer(("127.0.0.1", PORT), H) as s:
    print(
        f"relay on {PORT}: " + ", ".join(f"{i}={f.name}" for i, f in enumerate(FILES)),
        flush=True,
    )
    s.serve_forever()
