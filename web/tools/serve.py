#!/usr/bin/env python3
"""Static file server for Happy Wan Smooth with the cross-origin isolation headers the wasm
threads want (COOP/COEP), so onnxruntime-web can use more than one thread.

    python3 tools/serve.py [port]        # default 8765

There is no application server: this only serves the folder (index.html, src/, models/).
WebGPU, module workers and WebCodecs all need http(s), never file://.
"""
import http.server
import os
import socketserver
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765


class Handler(http.server.SimpleHTTPRequestHandler):
    # HTTP/1.1 keeps connections alive; with the default HTTP/1.0 Chrome sometimes gets a reset
    # when it reuses a connection the server already closed.
    protocol_version = 'HTTP/1.1'
    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        '.js': 'text/javascript; charset=utf-8',
        '.mjs': 'text/javascript; charset=utf-8',
        '.onnx': 'application/octet-stream',
        '.wasm': 'application/wasm',
        '.mp4': 'video/mp4',
    }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=ROOT, **kwargs)

    def end_headers(self):
        # Cross-origin isolation: enables SharedArrayBuffer -> ort wasm threads. Everything the
        # page loads from jsDelivr sends Cross-Origin-Resource-Policy: cross-origin.
        self.send_header('Cross-Origin-Opener-Policy', 'same-origin')
        self.send_header('Cross-Origin-Embedder-Policy', 'require-corp')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('Cache-Control', 'no-cache')  # dev server: always see fresh files
        super().end_headers()

    def log_message(self, fmt, *args):
        sys.stderr.write('%s - %s\n' % (self.address_string(), fmt % args))


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == '__main__':
    with Server(('127.0.0.1', PORT), Handler) as httpd:
        print(f'Happy Wan Smooth on http://localhost:{PORT}/  (COOP/COEP on, serving {ROOT})', flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
