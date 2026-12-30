import http.client
import json
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from unittest.mock import patch

from demo import fixture, write
from memory import Engine, Error, drain, rebuild, worker
from memory.http import handler_class, server
from memory.store import transaction


class Setup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = tmp.name+"/data.db"
        self.e = Engine(self.path)
        self.a, self.b = fixture(self.e)

    def error(self, code, method, **payload):
        with self.assertRaises(Error) as caught:
            method(**payload)
        self.assertEqual(caught.exception.code, code)

    def edit(self, mid, version, value, nonce):
        return self.a.revise(id=mid, expected_version=version, value=value, source_ref="new",
                             idempotency_key=nonce)

    def forget(self, mid):
        return self.a.forget(id=mid, reason="user", idempotency_key=mid)


class Core(Setup):
    def test_01_http(self):
        def http(op, status=200, token="local-A", **payload):
            raw = json.dumps(dict(workspace="W1", **payload)).encode()
            auth = f"Authorization: Bearer {token}\r\n" if token else ""
            header = f"POST /{op} HTTP/1.0\r\n{auth}Content-Length: {len(raw)}\r\n\r\n"
            response = subprocess.check_output(
                [sys.executable, "-B", "-m", "memory.http", self.path, "--stdio"],
                input=header.encode()+raw)
            head, body = response.split(b"\r\n\r\n", 1)
            self.assertEqual(int(head.split()[1]), status, body)
            return json.loads(body)

        self.exercise_http(http)

    def test_01_bind_address(self):
        # Audit hooks are process-wide and cannot be removed. Isolate this probe.
        probe = """
import json, sys
from memory.http import server
from memory import Engine

def audit(event, args):
    if event == "socket.bind":
        print(json.dumps(args[1]))

engine = Engine(sys.argv[1])
sys.addaudithook(audit)
try:
    with server(engine, 0):
        pass
except PermissionError:
    pass
"""
        output = subprocess.check_output([sys.executable, "-B", "-c", probe, self.path])
        self.assertEqual(json.loads(output), ["127.0.0.1", 0])

    def test_01_socketpair(self):
        address = ("127.0.0.1", 0)
        service = ThreadingHTTPServer(address, handler_class(self.e), bind_and_activate=False)

        def post(op, status=200, token="local-A", **payload):
            raw = json.dumps(dict(workspace="W1", **payload)).encode()
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            client, peer = socket.socketpair()
            with client:
                client.settimeout(5)
                # The HTTP worker owns and closes the server end after dispatch.
                service.process_request(peer, address)
                conn = http.client.HTTPConnection(*address, timeout=5)
                conn.sock = client
                try:
                    conn.request("POST", "/" + op, raw, headers)
                    with conn.getresponse() as response:
                        result = json.loads(response.read())
                        self.assertEqual(response.status, status, result)
                        return result
                finally:
                    conn.close()

        with service, worker(self.e):
            self.exercise_http(post)

    def exercise_http(self, http):
        self.assertEqual(http("recall", 401, token=None)["error"], "unauthorized")
        self.assertEqual(http("recall", 401, token="unknown")["error"], "unauthorized")
        self.assertEqual(http("remember", 400)["error"], "invalid")
        mid = http("remember", key="x", value=1, source_ref="s", idempotency_key="w")["id"]
        self.assertEqual(self.b.read(id=mid)["value"], 1)
        self.edit(mid, 1, 2, "a")
        self.assertEqual(http("read", id=mid, detail="summary", version=1)["summary"], "1")
        self.assertEqual(http("read", id=mid, detail="evidence")["evidence"][0]["source_ref"], "new")
        args = dict(id=mid, expected_version=2, value=3, source_ref="s")
        http("revise", idempotency_key="b", **args)
        http("revise", 409, idempotency_key="c", **args)
        http("observe", event_id="1", seq=1, refs=[mid])
        packet = http("recall")
        self.assertEqual(packet["optional"][0]["value"], 3)
        http("feedback", request_id=packet["request_id"], id=mid, version=3, stage="exposed", evidence_ref="x")
        http("forget", id=mid, reason="user", idempotency_key="f")
        http("read", 404, id=mid)

    def test_01_loopback(self):
        try:
            host = server(self.e, 0)
        except PermissionError:
            self.skipTest("TCP bind not allowed, stdio and socketpair tested separately")
        self.assertEqual(host.server_address[0], "127.0.0.1")
        with host:
            t = threading.Thread(target=host.handle_request, daemon=True)
            t.start()
            conn = http.client.HTTPConnection(*host.server_address, timeout=5)
            try:
                conn.request("POST", "/recall", '{"workspace":"W1"}', {"Authorization": "Bearer local-B"})
                res = conn.getresponse()
                self.assertEqual(res.status, 200)
                self.assertEqual(json.loads(res.read())["optional"], [])
            finally:
                conn.close()
                t.join(5)

    def test_02_cold(self):
        key = "report.amount_unit"
        mid = write(self.a, key, "万元", kind="rule")
        write(self.a, "draft", "秘密", scope="private", kind="rule")
        b = Engine(self.path).client("local-B", "W1", "cold")
        for version, value, source in [(1, "万元", "msg-"+key), (2, "元", "new")]:
            packet = b.recall(keys=[key])
            self.assertNotIn("draft", str(packet))
            self.assertEqual(len(packet["required"]), 1)
            r = packet["required"][0]
            self.assertEqual((r["id"], r["version"], r["value"], r["source_ref"]), (mid, version, value, source))
            if version == 1:
                self.edit(mid, 1, "元", "change")
        self.error("conflict", self.a.revise, id=mid, expected_version=1, value="x", source_ref="s",
                   idempotency_key="stale")
        self.assertEqual(b.read(id=mid, version=1)["value"], "万元")

    def test_03_concurrency(self):
        mid = write(self.a, "x", 1)
        self.assertEqual(mid, write(self.a, "x", 1))
        self.e.grant("other", "W1", "C", "writer")
        other = self.e.client("other", "W1")
        self.assertNotEqual(mid, write(other, "x", 1, scope="private"))
        self.assertEqual(self.edit(mid, 1, 2, "x"), self.edit(mid, 1, 2, "x"))
        barrier = threading.Barrier(2)

        def race(i):
            client = (self.a, other)[i]
            barrier.wait()
            try:
                return client.revise(id=mid, expected_version=2, value=i, source_ref="r",
                                     idempotency_key=str(i))["version"]
            except Error as exc:
                return exc.code

        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(race, (0, 1)))
        self.assertCountEqual(results, ["conflict", 3])
        self.assertEqual(self.edit(mid, self.a.read(id=mid)["version"], 4, "retry")["version"], 4)
        self.assertEqual(self.a.read(id=mid, version=2)["value"], 2)

    def test_04_domains(self):
        g = write(self.a, "pref", "中文", scope="global", kind="preference")
        shared = write(self.a, "w1", 1)
        private = write(self.a, "隐藏标题", "秘密", scope="private")
        marker = write(self.a, "marker", 3, scope="session")
        self.assertEqual(self.a.recall(keys=["marker"])["visited"], [marker])
        new = self.e.client("local-A", "W1", "next")
        self.assertEqual(new.read(id=private)["value"], "秘密")
        self.assertEqual(new.recall(keys=["marker"])["optional"], [])
        self.error("not_found", new.read, id=marker)
        self.error("not_found", self.b.read, id=private)
        self.error("invalid", self.b.recall, actor="A")
        self.error("forbidden", self.b.revise, id=private, expected_version=1, value=0, source_ref="x",
                   idempotency_key="hack")
        w2 = self.e.client("local-B", "W2")
        self.assertEqual(w2.recall(keys=["w1"])["optional"], [])
        self.assertEqual(w2.read(id=g)["value"], "中文")
        self.error("not_found", self.e.client("local-check", "W1").read, id=g)
        before = self.b.recall(refs=[shared])
        self.a.link(src=shared, dst=private, relation="topic")
        self.a.link(src=private, dst=g)
        self.a.link(src=shared, dst=marker)
        after = self.b.recall(refs=[shared])
        before.pop("request_id")
        after.pop("request_id")
        self.assertEqual(before, after)
        self.assertNotIn("秘密", str(after))
        rid = self.a.recall(refs=[shared])["request_id"]
        self.error("not_found", new.audit, request_id=rid)

    def test_05_revoke_expire_purge(self):
        root = write(self.a, "root", "敏感文本")
        child = write(self.a, "child", 1)
        self.a.link(src=root, dst=child)
        drain(self.e)
        self.b.observe(seq=1, event_id="e", refs=[root])
        self.assertEqual(len(self.b.recall()["optional"]), 2)
        self.e.revoke("local-B", "W1")
        self.error("forbidden", self.b.read, id=root, detail="evidence")
        self.error("forbidden", self.b.recall)
        self.assertEqual(self.a.read(id=root)["value"], "敏感文本")
        self.e.grant("local-B", "W1", "B")
        with patch("memory.store.time.time", return_value=100):
            exp = write(self.a, "exp", 1, expires=101)
            self.assertEqual(self.b.read(id=exp)["value"], 1)
        self.error("not_found", self.b.read, id=exp)
        self.a.remember(key="exp", value=2, source_ref="new", idempotency_key="renew")
        self.forget(root)
        self.assertEqual(self.a.progress(id=root)["status"], "pending")
        self.assertEqual(self.b.recall(text="敏感文本")["optional"], [])
        self.error("not_found", self.a.read, id=root, detail="evidence")
        self.error("not_found", self.a.remember, key="root", value="敏感文本", source_ref="msg-root",
                   idempotency_key="root")
        engine = Engine(self.path)
        drain(engine)
        self.assertEqual(self.a.progress(id=root)["status"], "purged")
        with transaction(engine.path) as db:
            for table in ("versions","evidence","derived","usage","samples"):
                self.assertFalse(db.execute(f"SELECT * FROM {table} WHERE id=?", (root,)).fetchone())
            db.execute("UPDATE outbox SET done=0")
        drain(engine)
        rebuild(engine)
        drain(engine)
        self.assertEqual(self.b.recall(refs=[root])["optional"], [])
        self.assertEqual(self.b.read(id=child)["value"], 1)

    def test_06_search(self):
        root = write(self.a, "root", "唯一文本", entities=["canonical"], aliases=["alt"])
        for q in [dict(keys=["root"]),dict(refs=[root]),dict(text="唯一文本"),
                  dict(entities=["canonical"]),dict(entities=["ALT"])]:
            self.assertEqual(self.b.recall(**q)["visited"], [root])
        second = write(self.a, "second", "2")
        self.a.link(src=root, dst=second, relation="topic")
        self.a.link(src=second, dst=root)
        for i in range(15):
            self.a.link(src=second, dst=write(self.a, str(i), i))
        self.e.branch = 3
        self.e.visits = 4
        packet = self.b.recall(keys=["root"])
        self.assertEqual(len(set(packet["visited"])), 4)
        self.assertEqual(packet["visited"][:2], [root, second])
        self.assertTrue(all(len(i["relations"]) <= 2 for i in packet["optional"]))
        self.e.hops = 1
        self.assertEqual(self.b.recall(refs=[root])["visited"], [root, second])
        self.assertEqual(self.b.recall(text="完全无关")["optional"], [])

    def test_06_entity_idf_and_deterministic_order(self):
        for idx in range(25):
            write(self.a, f"noise.{idx:02d}", f"common filler {idx}", entities=["common", "topic"])
        rare_both = write(self.a, "target.both", "rare entity plus topic", entities=["yoga", "topic"])
        rare_only = write(self.a, "target.rare", "rare entity alone", entities=["yoga"])
        packet = self.b.recall(entities=["common", "topic", "yoga"], budget_tokens=2048)
        top_ids = [item["id"] for item in packet["optional"][:2]]
        self.assertEqual(top_ids, [rare_both, rare_only])
        self.assertEqual(packet["optional"][0]["score"], 100)
        self.assertGreater(packet["optional"][1]["score"], packet["optional"][2]["score"])

    def test_07_working(self):
        root, middle, leaf = [write(self.a, key, 1) for key in ("root", "middle", "leaf")]
        self.a.link(src=root, dst=middle)
        self.a.link(src=middle, dst=leaf)
        clients = [self.e.client("local-B", "W1", s, r) for s,r in (("1","1"),("1","2"),("2","1"))]
        def scores():
            return [next((i["score"] for i in c.recall()["optional"] if i["id"] == leaf), None) for c in clients]
        self.assertEqual(scores(), [None]*3)
        one = clients[0]
        one.observe(event_id="e", seq=10, strength=100, refs=[root])
        self.assertEqual(scores(), [81, None, None])
        one.observe(event_id="e", seq=11)
        one.observe(event_id="older", seq=9)
        with patch("memory.store.time.time", return_value=10**10):
            self.assertEqual(scores(), [81, None, None])
        one.observe(event_id="next", seq=11, steps=4)
        self.assertEqual(scores(), [40.5, None, None])
        one.observe(event_id="switch", seq=12, steps=12, entities=["unrelated"])
        self.assertEqual(scores(), [None]*3)
        self.assertEqual(one.recall(keys=["leaf"])["visited"], [leaf])

    def test_07_observe_zero_steps(self):
        main_id = write(self.a, "main.task", "primary context", entities=["main.py"])
        side_id = write(self.a, "side.note", "secondary context", entities=["side.py"])
        client = self.e.client("local-B", "W1", "s-zero", "r-zero")

        client.observe(event_id="init", seq=1, entities=["main.py"], strength=100, steps=1)
        initial_items = {i["id"]: i["score"] for i in client.recall()["optional"]}
        self.assertEqual(initial_items, {main_id: 100})

        # steps=0 keeps existing working-set scores unchanged while activating newly matched nodes.
        res = client.observe(event_id="peek-1", seq=2, entities=["side.py"], strength=80, steps=0)
        self.assertEqual(res["status"], "applied")
        after_zero = {i["id"]: i["score"] for i in client.recall()["optional"]}
        self.assertEqual(after_zero, {main_id: 100, side_id: 80})

        # Repeated zero-step observations must not decay either existing entry.
        for seq in range(3, 9):
            client.observe(event_id=f"peek-{seq}", seq=seq, entities=["unknown.py"], strength=80, steps=0)
        still_intact = {i["id"]: i["score"] for i in client.recall()["optional"]}
        self.assertEqual(still_intact, {main_id: 100, side_id: 80})

        # Negative and non-integer step counts remain strictly rejected.
        for bad_steps in (-1, -100, 0.5, False, True, "0"):
            with self.assertRaises(Error) as ctx:
                client.observe(event_id=f"bad-{bad_steps}", seq=100, steps=bad_steps)
            self.assertEqual(ctx.exception.code, "invalid")

    def test_07_runs_isolated_and_frozen(self):
        session = 's_%"中'
        old = self.e.client("local-B", "W1", session, "A")
        front = self.e.client("local-B", "W1", session, "B")
        others = [self.e.client("local-A", "W1", session, "actor"),
                  self.e.client("local-B", "W2", session, "workspace"),
                  self.e.client("local-B", "W1", session + "x", "longer"),
                  self.e.client("local-B", "W1", session.upper(), "case"),
                  self.e.client("local-B", "W1", 'sXX"中', "wildcards")]
        for client in others:
            client.observe(event_id="isolated", seq=999)
        strong = write(self.a, "strong", "长"*60, entities=["File.py"], aliases=["ALIAS"])
        weak = write(self.a, "weak", "weaker")
        inactive = write(self.a, "inactive", "still in working but inactive")
        old.observe(event_id="1", seq=1, refs=[weak], strength=70, module_dir="src/billing")
        old.observe(event_id="2", seq=2, refs=[inactive], strength=35, steps=0)
        old.observe(event_id="3", seq=3, refs=[strong], steps=0)
        frozen = old.runs()["runs"][0]
        self.assertEqual(frozen["module_dir"], "src/billing")
        self.assertEqual([i["id"] for i in frozen["active"]], [strong, weak])
        self.assertEqual(frozen["active"][0], dict(id=strong, key="strong", score=100,
                         summary="长"*32+"…", entities=["alias", "file.py"]))
        front.observe(event_id="init", seq=4, refs=[weak])
        for seq in range(5, 25):
            front.observe(event_id=str(seq), seq=seq)
        result = front.runs()["runs"]
        self.assertEqual([(r["run_id"], r["seq"]) for r in result], [("B", 24), ("A", 3)])
        self.assertEqual(result[0]["active"], [])
        self.assertEqual(result[1], frozen)
        self.assertEqual(old.runs(limit=1)["runs"], result[:1])
        for bad_limit in (False, 0, -1, 1.5):
            self.error("invalid", old.runs, limit=bad_limit)
            self.error("invalid", old.prune_runs, limit=bad_limit)
        old.observe(event_id="resume", seq=25, steps=0)
        self.assertEqual(front.runs()["runs"][0]["active"], frozen["active"])
        self.assertEqual(front.prune_runs(limit=1)["pruned"], 1)
        self.assertEqual([r["run_id"] for r in old.runs()["runs"]], ["A"])
        for client in others:
            self.assertEqual([r["run_id"] for r in client.runs()["runs"]], [client.run_id])
        # Reading the stack does not record a recall or change its scores.
        with transaction(self.path) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM requests").fetchone()[0], 0)
        self.assertEqual(front.recall(keys=["weak"])["optional"][0]["id"], weak)

    def test_07_runs_revalidate_versions_and_paths(self):
        with patch("memory.store.time.time", return_value=100):
            expiring = write(self.a, "expiring", "temporary", expires=101)
            root = write(self.a, "root", "old")
            neighbor = write(self.a, "neighbor", "via old root")
            removed = write(self.a, "removed", "gone")
            self.a.link(src=root, dst=neighbor)
            self.a.observe(event_id="start", seq=10, refs=[expiring, root, removed])
            self.assertEqual(len(self.a.runs()["runs"][0]["active"]), 4)
        self.edit(root, 1, "updated", "v2")
        self.forget(removed)
        self.assertEqual(self.a.runs()["runs"][0]["active"], [])
        self.a.observe(event_id="fresh", seq=11, refs=[root])
        with transaction(self.path) as db:
            db.execute("UPDATE runs SET policy='obsolete'")
        self.assertEqual(self.a.runs()["runs"][0]["active"], [])

    def test_08_single_summary(self):
        mid = write(self.a, "long", "长"*500)
        full = self.b.recall(refs=[mid], budget_tokens=2048)
        self.assertFalse(full["truncated"])
        self.assertEqual(full["optional"][0]["value"], "长"*500)
        for request, cap in [(150, 2048), (2048, 150)]:
            self.e.cap = cap
            brief = self.b.recall(refs=[mid], budget_tokens=request)
            self.assertEqual([item["id"] for item in brief["optional"]], [mid])
            self.assertIn("summary", brief["optional"][0])
            self.assertNotIn("value", brief["optional"][0])
            self.assertLessEqual(brief["tokens"], 150)
            self.assertTrue(brief["truncated"])
        self.e.cap = 2048
        restored = self.b.recall(refs=[mid], budget_tokens=2048)
        self.assertFalse(restored["truncated"])
        self.assertEqual(restored["optional"], full["optional"])
        self.b.observe(event_id="focus", seq=1, refs=[mid], strength=70)
        by_score = self.b.recall(budget_tokens=2048)
        self.assertIn("summary", by_score["optional"][0])
        self.assertFalse(by_score["truncated"])

    def test_08_pack(self):
        mid = write(self.a, "rule", "禁止充值", kind="rule")
        root = write(self.a, "long", "长"*500)
        other = write(self.a, "neighbor", "短")
        self.a.link(src=root, dst=other)
        def recall(budget):
            return self.b.recall(refs=[root], budget_tokens=budget)
        full = recall(4096)
        c = full["required_tokens"]
        self.assertEqual(full["optional"][0]["value"], "长"*500)
        self.e.cap = c+150
        brief = recall(4096)
        self.assertIn("summary", brief["optional"][0])
        self.assertEqual(len(brief["optional"]), 1)
        self.assertTrue(brief["truncated"])
        self.assertEqual(recall(c)["required"][0]["id"], mid)
        self.assertEqual(recall(c)["optional"], [])
        self.assertEqual(recall(c-1)["status"], "insufficient_budget")
        self.assertEqual(recall(c-1)["required_tokens"], c)
        self.e.cap = 4096
        self.assertEqual(recall(4096)["optional"], full["optional"])
