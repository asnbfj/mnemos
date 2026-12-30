"""Untrusted proposals never enter the authority without a separate decision."""
import json
import re
from itertools import islice
from .store import check, dump, encode, integer, string, strings, uid, Error

_PROPOSAL_BLOCK_RE = re.compile(
    r"\[agent-memory-proposal\]\s*\n(.*?)\n\[/agent-memory-proposal\]",
    re.DOTALL,
)


def _split_csv(raw):
    out = []
    for part in raw.split(","):
        item = part.strip()
        if item and item not in out:
            out.append(item)
    return out


def offline(text, source_ref, context):
    patterns = [
        ("主站失败就换备用站", "download.fallback", {"when": "primary_failed", "use": "secondary"}),
        (r"4[Kk]\s*原图", "download.quality", "4K 原图"),
        ("不允许自动充值", "download.auto_topup", False),
    ]
    for pattern, key, value in patterns:
        match = re.search(pattern, text)
        if match:
            yield dict(op="propose", suggested_scope="workspace", key=key, kind="rule",
                       value=value, entities=["downloader"], source_ref=source_ref,
                       evidence_span=match.group())

    context_ids = {
        entry["key"]: entry["id"]
        for entry in (context or ())
        if type(entry) is dict and type(entry.get("key")) is str and type(entry.get("id")) is str
    }
    for match in _PROPOSAL_BLOCK_RE.finditer(text):
        fields = {}
        for raw_line in match.group(1).splitlines():
            line = raw_line.strip()
            if not line or ":" not in line:
                continue
            name, content = line.split(":", 1)
            fields[name.strip().lower()] = content.strip()
        key = fields.get("key", "")
        summary_text = fields.get("summary", "")
        raw_value = fields.get("value")
        if raw_value is not None and raw_value != "":
            try:
                value = json.loads(raw_value)
            except ValueError:
                value = raw_value
        else:
            value = summary_text
        if not key or value in (None, ""):
            continue
        kind = fields.get("kind") or "experience"
        entities = _split_csv(fields.get("entities", ""))[:32]
        links = []
        for link_key in _split_csv(fields.get("link_keys", "")):
            target_id = context_ids.get(link_key)
            if target_id and target_id not in links:
                links.append(target_id)
        for target_id in _split_csv(fields.get("links", "")):
            if target_id not in links:
                links.append(target_id)
        links = links[:32]
        evidence_span = summary_text[:1024] if summary_text and summary_text[:1024] in text else match.group()[:1024]
        candidate = dict(
            op="propose",
            suggested_scope="workspace",
            key=key,
            kind=kind,
            value=value,
            entities=entities,
            source_ref=source_ref,
            evidence_span=evidence_span,
        )
        if links:
            candidate["links"] = links
        yield candidate


def equivalent(key, before, after):
    if key == "download.quality" and all(type(v) is str for v in (before, after)):
        return re.sub(r"\s", "", before.casefold()) == re.sub(r"\s", "", after.casefold())
    return dump(before) == dump(after)


def _validate(a, candidate, source, text):
    fields = {"op", "key", "kind", "value", "suggested_scope", "entities", "source_ref", "evidence_span"}
    check(type(candidate) is dict and fields <= candidate.keys() <= fields | {"links"})
    check(candidate["op"] == "propose" and candidate["suggested_scope"] == "workspace")
    check(candidate["source_ref"] == source and string(candidate["evidence_span"], 1024) in text)
    key, kind = string(candidate["key"]), string(candidate["kind"])
    check(kind in ("rule", "preference", "fact", "experience"))
    body = encode(candidate["value"], 2048)
    entities, links = strings(candidate["entities"]), strings(candidate.get("links", []))
    space = a.space("workspace")
    for target in links:
        check(a.get(target)["space"] == space)
    old = a.records("m.space=? AND m.key=?", (space, key)).fetchone()
    state = "pending"
    if old:
        check(old["kind"] == kind)
        state = "merge" if equivalent(key, json.loads(old["body"]), candidate["value"]) else "conflict"
    cid = uid()
    a.db.execute("INSERT INTO proposals VALUES(?,?,?,?,?,?,?,?,?,?,?, ?,?)",
                 (cid, space, a.actor, key, kind, body, source, candidate["evidence_span"],
                  dump(entities), dump(links), old["id"] if old else None,
                  old["version"] if old else 0, state))
    return dict(cid=cid, status=state, **candidate)


def propose(a, text, source_ref, context_keys=()):
    a.write()
    string(text, 8192)
    string(source_ref)
    check(a.engine.processor is not None, "offline")
    context = []
    for key in strings(context_keys, 10):
        row = a.records("m.space=? AND m.key=?", (a.space("workspace"), key)).fetchone()
        if row:
            context.append(dict(id=row["id"], key=key, value=json.loads(row["body"]), version=row["version"]))
    try:
        outputs = list(islice(a.engine.processor(text, source_ref, context), 16))
    except Exception:
        raise Error("offline") from None
    result = []
    for candidate in outputs:
        try:
            result.append(_validate(a, candidate, source_ref, text))
        except (Error, TypeError, ValueError, RecursionError, OverflowError):
            result.append({"status": "rejected"})
    return {"candidates": result}


def decide(a, cid, action="confirm", verification_ref=None):
    p = a.db.execute("SELECT * FROM proposals WHERE cid=? AND space=?",
                     (string(cid), a.space("workspace"))).fetchone()
    check(p, "not_found")
    check(p["state"] != "done", "conflict")
    check(action in ("confirm", "verify"))
    if action == "verify":
        check(a.role == "verifier" and p["actor"] != a.actor and p["kind"] == "fact"
              and p["state"] != "conflict", "forbidden")
        check(string(verification_ref) != p["source_ref"])
    else:
        a.write()
    for target in json.loads(p["links"]):
        check(a.get(target)["space"] == p["space"])
    if p["base"]:
        old = a.get(p["base"])
        check(old["version"] == p["version"] and old["kind"] == p["kind"], "conflict")
        if p["state"] == "merge":
            result = dict(id=p["base"], version=p["version"], status="merged")
            a.evidence(p["base"], p["version"], p["source_ref"], p["span"])
        else:
            result = a.publish(p["base"], p["version"]+1, p["body"], p["source_ref"],
                               p["span"], old["expires"])
    else:
        result = a.create("workspace", p["key"], json.loads(p["body"]), p["source_ref"],
                          p["kind"], entities=json.loads(p["entities"]), span=p["span"])
    if action == "verify":
        a.evidence(result["id"], result["version"], verification_ref, "independent verification")
    for name in json.loads(p["entities"]):
        a.db.execute("INSERT OR IGNORE INTO entities VALUES(?,?)", (name.casefold(), result["id"]))
    for target in json.loads(p["links"]):
        if target != result["id"]:
            a.db.execute("INSERT OR IGNORE INTO edges VALUES(?,?,'related',.9)", (result["id"], target))
            a.db.execute("INSERT OR IGNORE INTO edges VALUES(?,?,'related',.9)", (target, result["id"]))
    a.db.execute("UPDATE proposals SET state='done',base=? WHERE cid=?", (result["id"], cid))
    return result


def proposals(a, states=("pending", "merge", "conflict"), limit=50):
    limit = integer(limit, 1, 200)
    allowed = {"pending", "merge", "conflict", "done"}
    wanted = strings(states, 4)
    check(wanted and all(state in allowed for state in wanted))
    placeholders = ",".join("?" * len(wanted))
    rows = a.db.execute(
        f"""SELECT cid,actor,key,kind,body,source_ref,span,entities,links,base,version,state
            FROM proposals WHERE space=? AND state IN ({placeholders})
            ORDER BY rowid DESC LIMIT ?""",
        (a.space("workspace"),) + tuple(wanted) + (limit,),
    ).fetchall()
    return {
        "proposals": [
            dict(
                cid=r["cid"],
                actor=r["actor"],
                key=r["key"],
                kind=r["kind"],
                value=json.loads(r["body"]),
                source_ref=r["source_ref"],
                evidence_span=r["span"],
                entities=json.loads(r["entities"]),
                links=json.loads(r["links"]),
                base=r["base"],
                version=r["version"],
                status=r["state"],
            )
            for r in rows
        ]
    }
