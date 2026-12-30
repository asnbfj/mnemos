"""Public calls share one dispatch path, including HTTP."""
import inspect
import json
import sqlite3
from dataclasses import dataclass, field
from functools import partial

from .store import (Access, Error, SCHEMA, enable_search, check, digest, encode, integer, number,
                    string, summary, transaction)


def remember(a, key, value, source_ref, idempotency_key, scope="workspace", kind="fact",
             required=None, entities=(), aliases=(), expires=None):
    a.write()
    data = [scope, key, value, source_ref, kind, required, entities, aliases, expires]
    return a.once("remember", idempotency_key, data, lambda: a.create(*data))


def revise(a, id, expected_version, value, source_ref, idempotency_key, expires=None):
    a.write()
    def update():
        row = a.get(id)
        check(integer(expected_version) == row["version"], "conflict")
        return a.publish(id, expected_version + 1, encode(value), source_ref,
                         expires=row["expires"] if expires is None else expires)
    return a.once("revise", idempotency_key,
                  [id, expected_version, value, source_ref, expires], update)


def read(a, id, version=None, detail="body"):
    row = a.get(id)
    check(detail in ("summary", "body", "evidence"))
    v = row["version"] if version is None else integer(version)
    record = a.db.execute("SELECT * FROM versions WHERE id=? AND version=?", (id, v)).fetchone()
    check(record, "not_found")
    out = dict(id=id, key=row["key"], version=v, current_version=row["version"],
               kind=row["kind"], required=bool(row["required"]), source_ref=record["source_ref"])
    if detail == "evidence":
        out["evidence"] = [dict(r) for r in a.db.execute(
            "SELECT source_ref,span,actor FROM evidence WHERE id=? AND version=?", (id, v))]
    elif detail == "summary":
        out["summary"] = ((v == row["version"] and row["summary"]) or summary(record["body"]))
    else:
        out["value"] = json.loads(record["body"])
    return out


def forget(a, id, reason, idempotency_key, scope="all_versions"):
    a.write()
    check(scope == "all_versions")
    string(reason)
    def withdraw():
        # Expiry blocks reads, but the authorized writer still owns cleanup.
        row = a.db.execute("SELECT space,state,version FROM memories WHERE id=?", (string(id),)).fetchone()
        if row is None:
            space = a.space("workspace")
            deleted = a.db.execute("""DELETE FROM proposals WHERE cid=? AND space=?
                AND state IN ('pending','merge','conflict')""", (id, space))
            check(deleted.rowcount, "not_found")
            a.db.execute("INSERT INTO withdrawn_proposals VALUES(?,?)", (id, space))
            return dict(id=id, status="purged", scope=scope)
        check(row["space"] in a.spaces.values() and row["state"] in ("active", "expired"), "not_found")
        a.db.execute("DELETE FROM proposals WHERE base=? OR instr(links,?)>0", (id, id))
        a.db.execute("UPDATE memories SET state='pending' WHERE id=?", (id,))
        a.db.execute("INSERT INTO outbox(id,version,op) VALUES(?,?,'purge')", (id, row["version"]))
        return dict(id=id, status="pending", scope=scope)
    return a.once("forget", idempotency_key, [id, scope, reason], withdraw)


def progress(a, id):
    a.write()
    return dict(id=id, status=a.withdrawal_status(id), scope="all_versions")


def link(a, src, dst, relation="related", weight=0.9):
    a.write()
    origin = a.get(src)
    dest = a.get(dst)
    check(src != dst and relation in ("topic", "related", "fixed"))
    number(weight, 0, 1)
    if relation == "topic":
        # An invisible parent must never reserve the only slot of a public child.
        parent_scope = json.loads(origin["space"])[0]
        child_scope = json.loads(dest["space"])[0]
        check(origin["space"] == dest["space"] or
              (parent_scope == "workspace" and child_scope in ("private", "session")) or
              (parent_scope == "private" and child_scope == "session"), "forbidden")
        check(not a.db.execute("""WITH RECURSIVE descendants(id) AS (
            VALUES(?) UNION SELECT dst FROM edges JOIN descendants ON src=id WHERE rel='topic')
            SELECT 1 FROM descendants WHERE id=?""", (dst, src)).fetchone(), "conflict")
        check(not a.db.execute("SELECT 1 FROM edges WHERE dst=? AND rel='topic'", (dst,)).fetchone(),
              "conflict")
    a.db.execute("INSERT OR REPLACE INTO edges VALUES(?,?,?,?)",
                 (src, dst, relation, .9 if relation == "related" else weight))
    return {"status": "linked"}


class Engine:
    def __init__(self, path, *, cap=4096, processor=None, hops=2, branch=10, visits=100, half_life=4):
        self.path = path
        self.cap = integer(cap, 0)
        self.processor = processor
        self.hops = integer(hops, 0, 8)
        self.branch = integer(branch, 1, 100)
        self.visits = integer(visits, 1, 1000)
        self.half_life = integer(half_life)
        db = sqlite3.connect(path)
        try:
            db.executescript(SCHEMA)
            self.fts = enable_search(db)
        finally:
            db.close()

    def grant(self, token, workspace, actor, role="reader", account=None):
        """Trusted local administration only. Account grants cross-workspace preferences."""
        check(role in ("reader", "writer", "verifier"))
        if account is not None:
            string(account)
        with transaction(self.path) as db:
            db.execute("INSERT OR REPLACE INTO grants VALUES(?,?,?,?,?)",
                       (digest(string(token, 256)), string(workspace), string(actor), role, account))

    def revoke(self, token, workspace):
        with transaction(self.path) as db:
            db.execute("DELETE FROM grants WHERE token=? AND workspace=?", (digest(token), workspace))

    def client(self, token, workspace, session="default", run_id="default"):
        return Client(self, token, workspace, session, run_id)


@dataclass(frozen=True)
class Client:
    engine: Engine
    token: str = field(repr=False)
    workspace: str
    session: str
    run_id: str

    def __getattr__(self, name):
        if name in OPERATIONS:
            return partial(self.call, name)
        raise AttributeError(name)

    def call(self, operation, **payload):
        try:
            check(operation in OPERATIONS, "unknown_operation")
            func = OPERATIONS[operation]
            with transaction(self.engine.path) as db:
                a = Access(db, self)
                inspect.signature(func).bind(a, **payload)
                encode(payload, 65536)
                return func(a, **payload)
        except (TypeError, ValueError, OverflowError, RecursionError):
            raise Error("invalid") from None


from .context import observe, prune_runs, recall, runs
from .semantic import decide, proposals, propose
from .learning import audit, feedback, train, replay, activate, rollback

OPERATIONS = {f.__name__: f for f in (remember, revise, read, forget, progress, link, recall,
                                      observe, runs, prune_runs, propose, proposals, decide, audit, feedback, train, replay,
                                      activate, rollback)}
PUBLIC = {"remember", "revise", "read", "forget", "progress", "recall", "observe", "feedback"}
