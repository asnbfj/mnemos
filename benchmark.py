"""Deterministic labeled offline benchmark. The fixture models a fully indexed store."""
import argparse
import json
import math
import tempfile
import time
from memory import Engine
from memory.store import dump, transaction

SIZES = (1000, 10000, 100000, 1000000)
SPACE = dump(["workspace", "W1"])


def identity(i):
    return f"M{i:07d}"


def load(engine, size):
    for start in range(0, size, 5000):
        batch = [(identity(i), f"issue.{i}", f"故障编号 {i} 的解决办法", f"fixture-{i}")
                 for i in range(start, min(start + 5000, size))]
        with transaction(engine.path) as db:
            db.executemany("INSERT INTO memories VALUES(?,?,?,'fact',0,1,NULL,'active','A')",
                           [(mid, SPACE, key) for mid, key, _, _ in batch])
            db.executemany("INSERT INTO versions VALUES(?,1,?,?,'A',0)",
                           [(mid, dump(body), src) for mid, _, body, src in batch])
            db.executemany("INSERT INTO evidence VALUES(?,1,?,'','A')",
                           [(mid, src) for mid, _, _, src in batch])
            db.executemany("INSERT INTO entities VALUES(?,?)",
                           [(key.replace("issue.", "err-"), mid) for mid, key, _, _ in batch])
            db.executemany("INSERT INTO derived VALUES(?,1,?,?)",
                           [(mid, body, key+" "+dump(body)) for mid, key, body, _ in batch])
    with transaction(engine.path) as db:
        db.executemany("INSERT INTO edges VALUES(?,?,'related',0.9)",
                       [(identity(i), identity(i+1)) for i in range(0, 100, 10)])
        assert db.execute("SELECT count(*) FROM memories").fetchone()[0] == size


def labels():
    for i in range(100):
        if i % 10 == 9:
            yield {"keys": [f"missing.{i}"]}, []
        elif i % 10 == 8:
            yield {"text": f"故障编号 {i} 的"}, [identity(i)]
        elif i % 3 == 0:
            yield {"entities": [f"ERR-{i}"]}, [identity(i)]
        elif i % 3 == 1:
            yield {"refs": [identity(i)]}, [identity(i)]
        else:
            yield {"keys": [f"issue.{i}"]}, [identity(i)]


def metrics(rows):
    sent = sum(len(r["returned"]) for r in rows)
    hits = sum(len(set(r["expected"]) & set(r["returned"])) for r in rows)
    expected = sum(len(r["expected"]) for r in rows)
    return dict(recall=hits/expected, irrelevant=(sent-hits)/sent if sent else 0,
                tokens=sum(r["tokens"] for r in rows),
                p95_ms=sorted(r["ms"] for r in rows)[math.ceil(.95*len(rows))-1],
                feedback_coverage=sum(r["feedback"] for r in rows)/len(rows))


def run(size):
    with tempfile.TemporaryDirectory() as d:
        e = Engine(d+"/bench.sqlite")
        e.grant("bench", "W1", "B")
        load(e, size)
        client = e.client("bench", "W1")
        rows = []
        for i, (query, expected) in enumerate(labels()):
            start = time.perf_counter()
            packet = client.recall(**query, budget_tokens=512)
            elapsed = (time.perf_counter()-start)*1000
            sent = packet["required"] + packet["optional"]
            feedback = False
            if sent and i % 2 == 0:
                status = client.feedback(request_id=packet["request_id"], id=sent[0]["id"],
                                         version=sent[0]["version"], stage="exposed",
                                         evidence_ref=f"load-{i}")
                feedback = status["status"] == "recorded"
            rows.append(dict(query=query, expected=expected, returned=[r["id"] for r in sent],
                             tokens=packet["tokens"], ms=elapsed, feedback=feedback))
        return dict(size=size, metrics=metrics(rows), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, choices=SIZES, default=1000)
    print(json.dumps(run(parser.parse_args().size), ensure_ascii=False))
