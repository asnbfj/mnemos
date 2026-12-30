"""Loopback JSON adapter. Only expose client operations."""
import argparse
import json
import sqlite3
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from .api import Engine, Error, PUBLIC
from .store import check, dump


def handler_class(engine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, status, data):
            raw = dump(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            try:
                op = self.path[1:]
                check(op in PUBLIC, "unknown_operation")
                auth = self.headers.get("Authorization", "")
                check(auth.startswith("Bearer "), "unauthorized")
                size = int(self.headers.get("Content-Length", "0"))
                check(0 < size <= 65536)
                data = json.loads(self.rfile.read(size))
                check(type(data) is dict and "workspace" in data)
                client = engine.client(auth[7:], data.pop("workspace"),
                                       data.pop("session", "default"), data.pop("run_id", "default"))
                self.reply(200, client.call(op, **data))
            except Error as e:
                status = {"unauthorized": 401, "forbidden": 403, "not_found": 404, "conflict": 409,
                          "unknown_operation": 404, "idempotency_conflict": 409}.get(e.code, 400)
                self.reply(status, {"error": e.code})
            except (ValueError, TypeError, OverflowError, RecursionError):
                self.reply(400, {"error": "invalid"})
            except sqlite3.Error:
                self.reply(503, {"error": "storage"})

    return Handler


def server(engine, port=8765):
    return ThreadingHTTPServer(("127.0.0.1", port), handler_class(engine))


def stdio(engine):
    """Serve a single raw HTTP request on binary stdin/stdout."""
    class Pipe(handler_class(engine)):
        def setup(self):
            self.rfile = sys.stdin.buffer
            self.wfile = sys.stdout.buffer

        def finish(self):
            self.wfile.flush()

    Pipe(None, ("127.0.0.1", 0), None)


def main():
    from .maintenance import worker
    p = argparse.ArgumentParser()
    p.add_argument("db")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--stdio", action="store_true")
    p.add_argument("--cap", type=int, default=4096)
    args = p.parse_args()
    engine = Engine(args.db, cap=args.cap)
    if args.stdio:
        return stdio(engine)
    with server(engine, args.port) as httpd, worker(engine):
        print("http://127.0.0.1:%d" % httpd.server_port, flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
