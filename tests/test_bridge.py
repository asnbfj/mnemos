import json
import subprocess
import sys
import tempfile
import unittest


class BridgeTests(unittest.TestCase):
    def test_stdio_bridge_three_loops(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = tmp + "/bridge.sqlite"
            with subprocess.Popen(
                [sys.executable, "-B", "-m", "memory.bridge", db, "--processor", "offline"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            ) as proc:
                def rpc(req_id, action, params=None):
                    assert proc.stdin is not None and proc.stdout is not None
                    proc.stdin.write(json.dumps({"id": req_id, "action": action, "params": params or {}}) + "\n")
                    proc.stdin.flush()
                    line = proc.stdout.readline()
                    self.assertTrue(line, "bridge closed unexpectedly")
                    return json.loads(line)

                ping = rpc(1, "ping")
                self.assertTrue(ping["ok"])
                self.assertEqual(ping["result"]["processor"], "offline")

                self.assertTrue(
                    rpc(2, "grant", {"token": "tok-pi", "workspace": "W1", "actor": "pi", "role": "writer"})["ok"]
                )

                remembered = rpc(
                    3,
                    "call",
                    {
                        "op": "remember",
                        "token": "tok-pi",
                        "workspace": "W1",
                        "session": "S1",
                        "payload": {
                            "key": "report.unit",
                            "value": "万元",
                            "kind": "rule",
                            "source_ref": "msg-1",
                            "idempotency_key": "k-1",
                        },
                    },
                )
                self.assertTrue(remembered["ok"])
                mid = remembered["result"]["id"]

                proposed = rpc(
                    4,
                    "call",
                    {
                        "op": "propose",
                        "token": "tok-pi",
                        "workspace": "W1",
                        "session": "S1",
                        "payload": {
                            "text": "主站失败就换备用站，不允许自动充值",
                            "source_ref": "msg-2",
                        },
                    },
                )
                self.assertTrue(proposed["ok"])
                cids = [c["cid"] for c in proposed["result"]["candidates"]]
                self.assertEqual(len(cids), 2)

                listed_before = rpc(
                    41,
                    "call",
                    {
                        "op": "proposals",
                        "token": "tok-pi",
                        "workspace": "W1",
                        "session": "S1",
                        "payload": {},
                    },
                )
                self.assertTrue(listed_before["ok"])
                self.assertEqual({p["cid"] for p in listed_before["result"]["proposals"]}, set(cids))

                confirmed = rpc(
                    5,
                    "call",
                    {
                        "op": "decide",
                        "token": "tok-pi",
                        "workspace": "W1",
                        "session": "S1",
                        "payload": {"cid": cids[0]},
                    },
                )
                self.assertTrue(confirmed["ok"])
                self.assertEqual(confirmed["result"]["status"], "active")

                listed_done = rpc(
                    51,
                    "call",
                    {
                        "op": "proposals",
                        "token": "tok-pi",
                        "workspace": "W1",
                        "session": "S1",
                        "payload": {"states": ["done"]},
                    },
                )
                self.assertTrue(listed_done["ok"])
                self.assertEqual([p["cid"] for p in listed_done["result"]["proposals"]], [cids[0]])

                recalled = rpc(
                    6,
                    "call",
                    {
                        "op": "recall",
                        "token": "tok-pi",
                        "workspace": "W1",
                        "session": "S2",
                        "payload": {"keys": ["report.unit"]},
                    },
                )
                self.assertTrue(recalled["ok"])
                required_keys = {item["key"] for item in recalled["result"]["required"]}
                self.assertEqual(required_keys, {"report.unit", "download.fallback"})

                stale = rpc(
                    7,
                    "call",
                    {
                        "op": "revise",
                        "token": "tok-pi",
                        "workspace": "W1",
                        "session": "S1",
                        "payload": {
                            "id": mid,
                            "expected_version": 99,
                            "value": "元",
                            "source_ref": "msg-3",
                            "idempotency_key": "k-2",
                        },
                    },
                )
                self.assertFalse(stale["ok"])
                self.assertEqual(stale["error"], "conflict")

                assert proc.stdin is not None
                proc.stdin.close()
                proc.wait(timeout=5)
                self.assertEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
