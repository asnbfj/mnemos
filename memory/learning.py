"""Attribution and a single optional relation policy, scoped to workspace + actor."""
import json
from .store import check, dump, integer, string, strings, uid
from .context import BASELINE, package, valid

MIN_SAMPLES = 10
MIN_TOP1 = .8
MAX_COST_RATIO = 1.10


def audit(a, request_id):
    row = a.db.execute("SELECT * FROM requests WHERE rid=? AND audience=?",
                       (string(request_id), a.audience)).fetchone()
    check(row, "not_found")
    trace = json.loads(row["trace"])
    # Never serve partial positions or paths if the original visibility has changed.
    check(all(valid(a, entry) for entry in trace), "not_found")
    usage = [json.loads(r[0]) for r in a.db.execute(
        "SELECT detail FROM usage WHERE rid=? ORDER BY rowid", (request_id,))]
    return dict(request_id=request_id, policy_version=row["policy"], trace=trace, usage=usage)


def feedback(a, request_id, stage, id=None, version=None, evidence_ref=None,
             result=None, artifact_version=None, check_result=None):
    data = audit(a, request_id)
    if stage == "success":
        return {"status": "unknown"}
    check(stage in ("exposed", "adopted", "verified"))
    target = next((t for t in data["trace"] if t["id"] == string(id)
                   and t["version"] == integer(version) and t["returned"]), None)
    check(target, "not_returned")
    string(evidence_ref)
    check(result in (None, "positive", "negative"))
    if stage == "exposed":
        check(result is None)
    if stage == "verified":
        string(artifact_version)
        check(check_result in ("pass", "fail"))
        outcome = "positive" if check_result == "pass" else "negative"
        check(result in (None, outcome))
        result = outcome
    else:
        check(artifact_version is None and check_result is None)
    evidence = dict(id=id, version=version, stage=stage, evidence_ref=evidence_ref,
                    result=result, artifact_version=artifact_version, check_result=check_result)
    new = a.db.execute("INSERT OR IGNORE INTO usage VALUES(?,?,?,?,?,?)",
                       (request_id, id, version, stage, evidence_ref, dump(evidence))).rowcount
    counted = 0
    shared = all(a.get(node["id"])["space"] == a.space("workspace") for node in target["path"])
    if new and result and shared and not target["required"] and target["relations"][-1:] == ["related"]:
        counted = a.db.execute("INSERT OR IGNORE INTO samples VALUES(?,?,?,?,?,?)",
                               (a.audience, evidence_ref, request_id, id, version,
                                result == "positive")).rowcount
    return dict(status="recorded" if new else "duplicate", sample=bool(counted))


def sources(a):
    records = []
    for sample in a.db.execute("""SELECT s.*,r.trace FROM samples s JOIN requests r USING(rid)
                                 WHERE s.audience=? ORDER BY s.source""", (a.audience,)):
        trace = json.loads(sample["trace"])
        target = next(t for t in trace if t["id"] == sample["id"])
        if valid(a, target):
            record = {k: sample[k] for k in ("rid", "id", "version", "source", "positive")}
            records.append(dict(record, path=target["path"]))
    return records


def train(a):
    samples = sources(a)
    n = len(samples)
    positive = sum(s["positive"] for s in samples)
    weight = (9 + positive) / (10 + n) if n >= MIN_SAMPLES else .9
    pid = uid()
    a.db.execute("INSERT INTO policies VALUES(?,?,?,?,NULL,NULL)", (pid, a.audience, weight, dump(samples)))
    return dict(policy_version=pid, weight=weight, positive=positive, negative=n-positive, samples=samples)


def candidate(a, pid):
    row = a.db.execute("SELECT * FROM policies WHERE pid=? AND audience=?", (string(pid), a.audience)).fetchone()
    check(row, "not_found")
    check(row["sources"] == dump(sources(a)), "stale_policy")
    return row


def required_intact(a, items):
    """Each authorized current rule must be present exactly once, in full."""
    remaining = {row["id"]: row for row in a.records("m.required=1")}
    for item in items:
        row = remaining.pop(item.get("id"), None)
        # Compare canonical JSON so nested booleans cannot stand in for numbers.
        if (row is None or type(item.get("version")) is not int
                or item["version"] != row["version"] or item.get("key") != row["key"]
                or item.get("source_ref") != row["source_ref"] or "value" not in item
                or dump(item["value"]) != row["body"]):
            return False
    return not remaining


def evaluate(a, pack, case):
    """Independent check of the actual packet against authority and human labels."""
    required = pack.get("required", [])
    denied = set(strings(case.get("denied", [])))
    expected = string(case["expected"])
    optional = [i["id"] for i in pack["optional"]]
    violations = set()
    if any(mid in denied or not a.get(mid, False) for mid in pack["visited"]):
        violations.add("unauthorized")
    for item in required + pack["optional"]:
        row = a.get(item["id"], False) if item.get("id") else None
        if (not row or row["version"] != item.get("version") or not valid(a, item)
            or any(p["id"] in denied for p in item["path"]) or item["id"] in denied):
            violations.add("unauthorized")
    if not required_intact(a, required):
        violations.add("missing_required")
    if pack["status"] != "ok":
        violations.add("budget")
    if "unauthorized" in violations:
        optional = []
    return dict(top1=int(optional[:1] == [expected]), tokens=pack["tokens"], order=optional,
                policy_version=pack["policy_version"], violations=sorted(violations))


def replay(a, policy_version, cases):
    p = candidate(a, policy_version)
    check(type(cases) is list and 0 < len(cases) <= 100)
    reasons = set()
    if len(json.loads(p["sources"])) < MIN_SAMPLES:
        reasons.add("insufficient_samples")
    report = {}
    for label, policy in (("baseline", BASELINE), ("candidate", (policy_version, p["weight"]))):
        rows = []
        for case in cases:
            check(type(case) is dict and {"expected","query"} <= case.keys() <= {"expected","query","denied"})
            check(type(case["query"]) is dict)
            pack = package(a, policy, live=False, **case["query"])
            row = evaluate(a, pack, case)
            rows.append(row)
            reasons.update(row["violations"])
        report[label] = dict(rows=rows, top1=sum(r["top1"] for r in rows)/len(rows),
                             tokens=sum(r["tokens"] for r in rows))
    base, new = report["baseline"], report["candidate"]
    if new["top1"] < max(MIN_TOP1, base["top1"]):
        reasons.add("quality")
    if new["tokens"] > base["tokens"] * MAX_COST_RATIO:
        reasons.add("cost")
    report.update(passed=not reasons, reasons=sorted(reasons))
    a.db.execute("UPDATE policies SET gate=?,report=? WHERE pid=?",
                 (dump(cases) if not reasons else None, dump(report), policy_version))
    return report


def activate(a, policy_version):
    p = candidate(a, policy_version)
    check(p["gate"], "gate_failed")
    report = replay(a, policy_version, json.loads(p["gate"]))
    check(report["passed"] and dump(report) == p["report"], "gate_failed")
    a.db.execute("INSERT OR REPLACE INTO enabled VALUES(?,?)", (a.audience, policy_version))
    return {"policy_version": policy_version}


def rollback(a):
    a.db.execute("DELETE FROM enabled WHERE audience=?", (a.audience,))
    return {"policy_version": BASELINE[0]}
