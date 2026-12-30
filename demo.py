"""A clean isolated three-loop demonstration, executable with Python alone."""
import json
import tempfile
from memory import Engine, Error, offline, drain


def write(client, key, value, **opts):
    return client.remember(key=key, value=value, source_ref="msg-"+key, idempotency_key=key, **opts)["id"]


def fixture(engine):
    engine.grant("local-A", "W1", "A", "writer", "demo-user")
    engine.grant("local-B", "W1", "B", account="demo-user")
    engine.grant("local-B", "W2", "B", account="demo-user")
    engine.grant("local-check", "W1", "Check", "verifier")
    return engine.client("local-A", "W1", "old"), engine.client("local-B", "W1", "new")


def competition(a):
    root = write(a, "trigger", "测试失败", kind="rule")
    old = write(a, "related", "旧经验")
    best = write(a, "fixed", "目标经验")
    a.link(src=root, dst=old)
    a.link(src=root, dst=best, relation="fixed", weight=.7)
    return old, best, {"keys": ["trigger"], "budget_tokens": 1024}


def collect(b, query, old, start=0, end=100):
    for i in range(start, end):
        packet = b.recall(**query)
        status = b.feedback(request_id=packet["request_id"], stage="adopted",
                            id=old, version=1, result="positive" if i < 35 else "negative",
                            evidence_ref=f"case-{i}")
        assert status["sample"]


def exercise(path):
    a, _ = fixture(Engine(path))
    key = "report.amount_unit"
    mid = write(a, key, "万元", kind="rule")
    write(a, "draft", "未发布草稿", scope="private")
    cold = Engine(path)
    b = cold.client("local-B", "W1", "B-02")
    first = b.recall(keys=[key])["required"][0]
    assert first["version"] == 1 and first["value"] == "万元"
    print("B 冷启动", first)
    a.revise(id=mid, expected_version=1, value="元", source_ref="msg-108", idempotency_key="edit")
    updated = b.recall(keys=[key])
    assert updated["required"][0]["value"] == "元"
    print("B 修订后", updated["required"][0])
    try:
        a.revise(id=mid, expected_version=1, value="千元", source_ref="msg-109", idempotency_key="retry")
    except Error as err:
        assert err.code == "conflict"
    else:
        raise AssertionError("stale write accepted")
    assert not cold.client("local-B", "W2").recall(keys=[key])["required"]
    rid = updated["request_id"]
    print("笼统成功", b.feedback(request_id=rid, stage="success"))
    print("采用第 2 版", b.feedback(request_id=rid, stage="adopted", id=mid, version=2, evidence_ref="report-2"))
    a.engine.processor = offline
    candidates = a.propose(text="主站失败就换备用站，仍然要 4K 原图，不允许自动充值", source_ref="msg-102")
    print("逐条确认", [a.decide(cid=p["cid"]) for p in candidates["candidates"]])
    old, best, query = competition(a)
    print("处理异步事件", drain(cold))
    collect(b, query, old)
    policy = b.train()
    pid = policy["policy_version"]
    print("35 正 65 负", policy["weight"])
    evaluation = b.replay(policy_version=pid, cases=[dict(query=query, expected=best)])
    print("回放", json.dumps(evaluation, ensure_ascii=False))
    for change in (lambda: b.activate(policy_version=pid), b.rollback):
        print(change(), b.recall(**query)["optional"][0]["key"])
    cold.revoke("local-B", "W1")
    try:
        b.read(id=mid)
    except Error as err:
        assert err.code == "forbidden"
        print("撤权后", err.code)
    else:
        raise AssertionError("read after revoke")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        exercise(d+"/demo.sqlite")
