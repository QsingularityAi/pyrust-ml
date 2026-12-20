"""Serve benchmark inputs over loopback without writing user data to disk."""
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from threading import Thread
from playwright.sync_api import sync_playwright
from serve import IsolatedHandler


@contextmanager
def session():
    class Handler(IsolatedHandler):
        batch = b''

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == '/batch':
                self.send_response(200)
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(self.batch)
            else:
                super().do_GET()

    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server, sync_playwright() as p:
        Thread(target=server.serve_forever, daemon=True).start()
        browser = p.chromium.launch(channel='chromium')
        try:
            page = browser.new_page()
            page.goto(f'http://127.0.0.1:{server.server_port}/')
            page.wait_for_function("document.querySelector('output').value.includes('960 samples')")
            print('Chromium', browser.version, page.evaluate('[navigator.hardwareConcurrency,crossOriginIsolated]'))
            yield page, Handler
        finally:
            browser.close()
            server.shutdown()
