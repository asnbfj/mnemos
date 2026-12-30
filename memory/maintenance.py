"""Transactional outbox consumer. Failed deliveries remain available on restart."""
import json
import logging
import sqlite3
from contextlib import contextmanager
from threading import Event, Thread
from .store import summary, transaction, dump


def purge(db, mid):
    for table in ("versions", "evidence", "entities", "derived", "samples", "usage"):
        db.execute(f"DELETE FROM {table} WHERE id=?", (mid,))
    db.execute("DELETE FROM edges WHERE src=? OR dst=?", (mid, mid))
    db.execute("DELETE FROM proposals WHERE base=? OR instr(links,?)>0", (mid, mid))
    for run, items in db.execute("SELECT run,items FROM runs WHERE instr(items,?)>0", (mid,)).fetchall():
        kept = {k: v for k,v in json.loads(items).items() if mid not in dump(v["path"])}
        db.execute("UPDATE runs SET items=? WHERE run=?", (dump(kept), run))
    # Remove entire traces referencing the forgotten node, including indirect paths.
    for (rid,) in db.execute("SELECT rid FROM requests WHERE instr(trace,?)>0", (mid,)).fetchall():
        db.execute("DELETE FROM samples WHERE rid=?", (rid,))
        db.execute("DELETE FROM usage WHERE rid=?", (rid,))
        db.execute("DELETE FROM requests WHERE rid=?", (rid,))
    db.execute("DELETE FROM enabled WHERE pid IN (SELECT pid FROM policies WHERE "
               "instr(sources,?)>0 OR instr(report,?)>0 OR instr(gate,?)>0)", (mid, mid, mid))
    db.execute("DELETE FROM policies WHERE instr(sources,?)>0 OR instr(report,?)>0 OR instr(gate,?)>0", (mid, mid, mid))
    # Retain only non-content tombstones, event and idempotency receipts.
    db.execute("UPDATE memories SET key=NULL,state='purged' WHERE id=?", (mid,))


def apply(db, event):
    mid = event["id"]
    row = db.execute("""SELECT m.state,m.version,m.key,v.body FROM memories m
        LEFT JOIN versions v ON v.id=m.id AND v.version=m.version WHERE m.id=?""", (mid,)).fetchone()
    if row["state"] == "pending" and event["op"] == "purge":
        purge(db, mid)
    elif row["state"] == "active" and event["version"] == row["version"] and event["op"] == "index":
        db.execute("DELETE FROM derived WHERE id=?", (mid,))
        db.execute("INSERT INTO derived VALUES(?,?,?,?)",
                   (mid, row["version"], summary(row["body"]), (row["key"]+" "+row["body"]).casefold()))


def drain(engine, limit=1000, *, newest=False):
    count = 0
    for _ in range(limit):
        with transaction(engine.path) as db:
            event = db.execute("SELECT * FROM outbox WHERE done=0 ORDER BY tries,event " +
                               ("DESC" if newest else "ASC") + " LIMIT 1").fetchone()
            if not event:
                break
            db.execute("SAVEPOINT delivery")
            try:
                apply(db, event)
                db.execute("UPDATE outbox SET done=1 WHERE event=?", (event["event"],))
                count += 1
            except Exception:
                db.execute("ROLLBACK TO delivery")
                db.execute("UPDATE outbox SET tries=tries+1 WHERE event=?", (event["event"],))
                break
    return count


def rebuild(engine):
    with transaction(engine.path) as db:
        db.execute("DELETE FROM derived")
        db.execute("""INSERT OR REPLACE INTO outbox(id,version,op)
                      SELECT id,version,'index' FROM memories WHERE state='active'""")


@contextmanager
def worker(engine):
    stop = Event()

    def run():
        while not stop.is_set():
            try:
                if drain(engine, 32) == 32:
                    continue
            except sqlite3.Error:
                logging.exception("maintenance")
            stop.wait(.25)

    thread = Thread(target=run, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
