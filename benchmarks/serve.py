"""Local playground with cross-origin isolation for Wasm workers."""
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys


class IsolatedHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args):
        super().__init__(*args, directory=str(Path(__file__).resolve().parents[1] / 'ml'))

    def end_headers(self):
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        super().end_headers()


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8081
    with ThreadingHTTPServer(('127.0.0.1', port), IsolatedHandler) as server:
        print(f'PyRust ML at http://127.0.0.1:{port}/')
        server.serve_forever()
