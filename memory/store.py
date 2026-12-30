"""SQLite authority. One short, serialized transaction per public operation."""
import hashlib
import json
import math
import sqlite3
import time
import uuid
from contextlib import contextmanager

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS grants(
 token TEXT, workspace TEXT, actor TEXT, role TEXT, account TEXT, PRIMARY KEY(token,workspace));
CREATE TABLE IF NOT EXISTS memories(
 id TEXT PRIMARY KEY, space TEXT, key TEXT, kind TEXT, required INTEGER, version INTEGER,
 expires REAL, state TEXT, creator TEXT);
CREATE UNIQUE INDEX IF NOT EXISTS live ON memories(space,key) WHERE state='active';
CREATE INDEX IF NOT EXISTS pinned ON memories(space,required,state);
CREATE TABLE IF NOT EXISTS versions(
 id TEXT, version INTEGER, body TEXT, source_ref TEXT, actor TEXT, created REAL,
 PRIMARY KEY(id,version));
CREATE TABLE IF NOT EXISTS evidence(
 id TEXT, version INTEGER, source_ref TEXT, span TEXT, actor TEXT,
 PRIMARY KEY(id,version,source_ref));
CREATE TABLE IF NOT EXISTS entities(term TEXT,id TEXT,PRIMARY KEY(term,id));
CREATE INDEX IF NOT EXISTS reverse_entity ON entities(id);
CREATE TABLE IF NOT EXISTS edges(
 src TEXT,dst TEXT,rel TEXT,weight REAL,PRIMARY KEY(src,dst,rel));
CREATE INDEX IF NOT EXISTS parents ON edges(dst,rel);
CREATE TABLE IF NOT EXISTS writes(
 audience TEXT,op TEXT,nonce TEXT,digest TEXT,id TEXT,result TEXT,
 PRIMARY KEY(audience,op,nonce));
CREATE INDEX IF NOT EXISTS writes_by_id ON writes(id);
CREATE TABLE IF NOT EXISTS outbox(
 event INTEGER PRIMARY KEY,id TEXT,version INTEGER,op TEXT,tries INTEGER DEFAULT 0,
 done INTEGER DEFAULT 0,UNIQUE(id,version,op));
CREATE INDEX IF NOT EXISTS pending ON outbox(done,tries,event);
CREATE TABLE IF NOT EXISTS derived(id TEXT PRIMARY KEY,version INTEGER,summary TEXT,terms TEXT);
CREATE TABLE IF NOT EXISTS proposals(
 cid TEXT PRIMARY KEY,space TEXT,actor TEXT,key TEXT,kind TEXT,body TEXT,source_ref TEXT,
 span TEXT,entities TEXT,links TEXT,base TEXT,version INTEGER,state TEXT);
CREATE INDEX IF NOT EXISTS unbound ON proposals(space,key) WHERE base IS NULL;
CREATE TABLE IF NOT EXISTS withdrawn_proposals(cid TEXT PRIMARY KEY,space TEXT);
CREATE TABLE IF NOT EXISTS runs(
 run TEXT PRIMARY KEY,seq INTEGER,items TEXT,policy TEXT);
CREATE TABLE IF NOT EXISTS run_modules(run TEXT PRIMARY KEY,module_dir TEXT);
CREATE TABLE IF NOT EXISTS observations(run TEXT,event TEXT,PRIMARY KEY(run,event));
CREATE TABLE IF NOT EXISTS requests(
 rid TEXT PRIMARY KEY,audience TEXT,policy TEXT,trace TEXT,created REAL);
CREATE TABLE IF NOT EXISTS usage(
 rid TEXT,id TEXT,version INTEGER,stage TEXT,source TEXT,detail TEXT,
 UNIQUE(rid,id,version,stage,source));
CREATE TABLE IF NOT EXISTS samples(
 audience TEXT,source TEXT,rid TEXT,id TEXT,version INTEGER,positive INTEGER,
 PRIMARY KEY(audience,source),UNIQUE(rid,id,version));
CREATE TABLE IF NOT EXISTS policies(
 pid TEXT PRIMARY KEY,audience TEXT,weight REAL,sources TEXT,gate TEXT,report TEXT);
CREATE TABLE IF NOT EXISTS enabled(audience TEXT PRIMARY KEY,pid TEXT);
"""


def enable_search(db):
    """Optional accelerator. 'derived' remains usable without FTS5 support."""
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='trigrams'").fetchone():
        return True
    try:
        db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS trigrams USING fts5(terms,tokenize='trigram')")
    except sqlite3.OperationalError:
        return False
    db.executescript("""
    CREATE TRIGGER IF NOT EXISTS added AFTER INSERT ON derived BEGIN
      INSERT INTO trigrams(rowid,terms) VALUES(new.rowid,new.terms);
    END;
    CREATE TRIGGER IF NOT EXISTS removed AFTER DELETE ON derived BEGIN
      DELETE FROM trigrams WHERE rowid=old.rowid;
    END;
    INSERT OR REPLACE INTO trigrams(rowid,terms) SELECT rowid,terms FROM derived;
    """)
    return True


class Error(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


def check(condition, code="invalid"):
    if not condition:
        raise Error(code)


def string(value, limit=128):
    check(type(value) is str and value.strip() and len(value) <= limit)
    return value


def strings(values, limit=32):
    check(type(values) in (list, tuple) and len(values) <= limit)
    return [string(x) for x in values]


def integer(value, low=1, high=2**53):
    check(type(value) is int and low <= value <= high)
    return value


def number(value, low=0, high=10**12):
    check(type(value) in (float, int) and low <= value <= high and math.isfinite(value))
    return value


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def encode(value, limit=8192):
    check(value is not None)
    body = dump(value)
    check(len(body.encode()) <= limit)
    return body


def uid():
    return uuid.uuid4().hex


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def summary(body):
    val = json.loads(body)
    if isinstance(val, str):
        text = val
    elif isinstance(val, dict) and isinstance(val.get("text"), str) and val["text"]:
        text = val["text"]
    else:
        text = body
    return text[:32] + ("…" if len(text) > 32 else "")


@contextmanager
def transaction(path):
    db = sqlite3.connect(path, timeout=10, isolation_level=None)
    try:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE")
        yield db
        db.commit()
    finally:
        db.close()


class Access:
    def __init__(self, db, client):
        self.db = db
        self.engine = client.engine
        self.now = time.time()
        self.workspace = string(client.workspace)
        self.session = string(client.session)
        self.run_id = string(client.run_id)
        check(type(client.token) is str and 0 < len(client.token) <= 256, "unauthorized")
        token = digest(client.token)
        row = db.execute("SELECT * FROM grants WHERE token=? AND workspace=?",
                         (token, self.workspace)).fetchone()
        if not row:
            known = db.execute("SELECT 1 FROM grants WHERE token=?", (token,)).fetchone()
            raise Error("forbidden" if known else "unauthorized")
        self.actor, self.role = row["actor"], row["role"]
        self.audience = dump([self.workspace, self.actor])
        self.run = dump([self.workspace, self.actor, self.session, self.run_id])
        self.spaces = {
            "workspace": dump(["workspace", self.workspace]),
            "private": dump(["private", self.workspace, self.actor]),
            "session": dump(["session", self.workspace, self.actor, self.session])
        }
        if row["account"]:
            self.spaces["global"] = dump(["global", row["account"]])
        self.visible = tuple(self.spaces.values()) + (self.now,)
        self.where = ("m.space IN (" + ",".join("?" * len(self.spaces)) +
                      ") AND m.state='active' AND (m.expires IS NULL OR m.expires>?)")

    def records(self, condition="1", args=(), suffix="", by_id=False):
        # Disable the space-first index when a small ID list was already resolved.
        scope = self.where.replace("m.space", "+m.space") if by_id else self.where
        return self.db.execute(f"""SELECT m.*,v.body,v.source_ref,d.summary
            FROM memories m JOIN versions v ON v.id=m.id AND v.version=m.version
            LEFT JOIN derived d ON d.id=m.id AND d.version=m.version
            WHERE {scope} AND ({condition}) {suffix}""", self.visible + tuple(args))

    def get(self, mid, strict=True):
        row = self.records("m.id=?", (string(mid),)).fetchone()
        if strict:
            check(row, "not_found")
        return row

    def write(self):
        check(self.role == "writer", "forbidden")

    def space(self, scope):
        check(string(scope) in self.spaces, "forbidden")
        return self.spaces[scope]

    def publish(self, mid, version, body, source_ref, span="", expires=None):
        if expires is not None:
            number(expires, self.now)
        self.db.execute("UPDATE memories SET version=?,expires=? WHERE id=?", (version, expires, mid))
        self.db.execute("INSERT INTO versions VALUES(?,?,?,?,?,?)",
                        (mid, version, body, string(source_ref), self.actor, self.now))
        self.evidence(mid, version, source_ref, span)
        self.db.execute("INSERT INTO outbox(id,version,op) VALUES(?,?,'index')", (mid, version))
        return dict(id=mid, version=version, status="active")

    def evidence(self, mid, version, source_ref, span):
        self.db.execute("INSERT OR IGNORE INTO evidence VALUES(?,?,?,?,?)",
                        (mid, version, source_ref, span, self.actor))

    def create(self, scope, key, value, source_ref, kind="fact", required=None,
               entities=(), aliases=(), expires=None, span=""):
        space = self.space(scope)
        check(string(kind) in ("rule", "preference", "fact", "experience"))
        check(scope != "global" or kind == "preference", "forbidden")
        if required is None:
            required = kind == "rule"
        check(type(required) is bool)
        self.db.execute("""UPDATE memories SET state='expired' WHERE space=? AND key=?
                           AND state='active' AND expires<=?""", (space, string(key), self.now))
        check(not self.db.execute("SELECT 1 FROM memories WHERE space=? AND key=? AND state='active'",
                                  (space, string(key))).fetchone(), "conflict")
        mid = uid()
        self.db.execute("INSERT INTO memories VALUES(?,?,?,?,?,1,NULL,'active',?)",
                        (mid, space, key, kind, required, self.actor))
        # A proposal made against an empty key has version 0. Bind it to the
        # first occupying ID so it stays stale even after that ID expires.
        self.db.execute("UPDATE proposals SET base=? WHERE space=? AND key=? AND base IS NULL",
                        (mid, space, key))
        names = strings(entities) + strings(aliases)
        self.db.executemany("INSERT OR IGNORE INTO entities VALUES(?,?)",
                            [(name.casefold(), mid) for name in names])
        return self.publish(mid, 1, encode(value), source_ref, span, expires)

    def withdrawal_status(self, mid):
        row = self.db.execute("""SELECT space,state FROM memories WHERE id=?
            UNION ALL SELECT space,'purged' FROM withdrawn_proposals WHERE cid=?""",
                              (string(mid), mid)).fetchone()
        check(row and row["space"] in self.spaces.values()
              and row["state"] in ("pending", "purged"), "not_found")
        return row["state"]

    def once(self, op, nonce, data, action):
        fingerprint = digest(dump(data))
        key = (self.audience, op, string(nonce))
        old = self.db.execute("SELECT * FROM writes WHERE audience=? AND op=? AND nonce=?", key).fetchone()
        if old:
            if op == "forget":
                self.withdrawal_status(old["id"])
            else:
                self.get(old["id"])
            check(old["digest"] == fingerprint, "idempotency_conflict")
            return json.loads(old["result"])
        result = action()
        self.db.execute("INSERT INTO writes VALUES(?,?,?,?,?,?)",
                        key + (fingerprint, result["id"], dump(result)))
        return result
