"""Trusted local stdio JSON-line bridge for host agent frameworks (such as Pi)."""
import argparse
import json
import sqlite3
import sys

from .api import Engine, Error, OPERATIONS
from .maintenance import drain, rebuild, worker
from .semantic import offline
from .store import check, dump, integer, string


def _processor_for(mode):
    if mode == "offline":
        return offline
    if mode in (None, "none"):
        return None
    raise Error("invalid")


def handle_request(engine, req):
    check(type(req) is dict)
    action = req.get("action")
    params = req.get("params") or {}
    check(type(params) is dict)

    if action == "ping":
        return {
            "fts": engine.fts,
            "cap": engine.cap,
            "hops": engine.hops,
            "branch": engine.branch,
            "visits": engine.visits,
            "half_life": engine.half_life,
            "processor": "offline" if engine.processor is offline else "none",
        }
    if action == "grant":
        engine.grant(
            params.get("token"),
            params.get("workspace"),
            params.get("actor"),
            role=params.get("role", "reader"),
            account=params.get("account"),
        )
        return {"status": "granted"}
    if action == "revoke":
        engine.revoke(string(params.get("token"), 256), string(params.get("workspace")))
        return {"status": "revoked"}
    if action == "drain":
        limit = integer(params.get("limit", 1000), 1, 100000)
        newest = params.get("newest", False)
        check(type(newest) is bool)
        return {"count": drain(engine, limit=limit, newest=newest)}
    if action == "rebuild":
        rebuild(engine)
        return {"status": "rebuilt"}
    if action == "set_processor":
        mode = params.get("mode")
        engine.processor = _processor_for(mode)
        return {"processor": "offline" if engine.processor is offline else "none"}
    if action == "call":
        op = params.get("op")
        check(op in OPERATIONS, "unknown_operation")
        payload = params.get("payload") or {}
        check(type(payload) is dict)
        client = engine.client(
            params.get("token"),
            params.get("workspace"),
            session=params.get("session", "default"),
            run_id=params.get("run_id", "default"),
        )
        return client.call(op, **payload)
    raise Error("unknown_operation")


def serve_stdio(engine, inp=None, out=None):
    reader = sys.stdin if inp is None else inp
    writer = sys.stdout if out is None else out
    with worker(engine):
        for raw in reader:
            line = raw.strip()
            if not line:
                continue
            req_id = None
            try:
                req = json.loads(line)
                if type(req) is dict:
                    req_id = req.get("id")
                result = handle_request(engine, req)
                response = {"id": req_id, "ok": True, "result": result}
            except Error as exc:
                response = {"id": req_id, "ok": False, "error": exc.code}
            except sqlite3.Error:
                response = {"id": req_id, "ok": False, "error": "storage"}
            except (ValueError, TypeError, OverflowError, RecursionError):
                response = {"id": req_id, "ok": False, "error": "invalid"}
            writer.write(dump(response) + "\n")
            writer.flush()


def main():
    parser = argparse.ArgumentParser(description="Trusted local stdio bridge for agent memory.")
    parser.add_argument("db")
    parser.add_argument("--cap", type=int, default=4096)
    parser.add_argument("--hops", type=int, default=2)
    parser.add_argument("--branch", type=int, default=10)
    parser.add_argument("--visits", type=int, default=100)
    parser.add_argument("--half-life", type=int, default=4)
    parser.add_argument("--processor", choices=("none", "offline"), default="offline")
    args = parser.parse_args()
    engine = Engine(
        args.db,
        cap=args.cap,
        processor=_processor_for(args.processor),
        hops=args.hops,
        branch=args.branch,
        visits=args.visits,
        half_life=args.half_life,
    )
    serve_stdio(engine)


if __name__ == "__main__":
    main()
