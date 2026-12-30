"""Bounded traversal, per-run signals and stateless packing."""
import heapq
import itertools
import json
import math

from .store import check, dump, integer, number, string, strings, summary, uid

BASELINE = ("baseline", .9)


def current_policy(a):
    row = a.db.execute("""SELECT p.pid,p.weight FROM enabled e JOIN policies p USING(pid,audience)
                          WHERE e.audience=?""", (a.audience,)).fetchone()
    return tuple(row) if row else BASELINE


def valid(a, entry):
    return all((row := a.get(node["id"], False)) and row["version"] == node["version"]
               for node in entry["path"])


def seeds(a, keys, refs, entities, text):
    terms = [("m.key", strings(keys), "exact_key"), ("m.id", strings(refs), "reference")]
    for field, values, kind in terms:
        if not values:
            continue
        condition = f"{field} IN ({','.join('?' * len(values))})"
        for row in a.records(condition, values, f"ORDER BY m.key,m.id LIMIT {a.engine.visits}",
                             by_id=field != "m.key"):
            yield row, kind, 1.0
    entity_terms = list(dict.fromkeys(x.casefold() for x in strings(entities)))
    if entity_terms:
        placeholders = ",".join("?" * len(entity_terms))
        freqs = dict(a.db.execute(
            f"SELECT term, count(*) FROM entities WHERE term IN ({placeholders}) GROUP BY term",
            entity_terms,
        ))
        if freqs:
            weighted = [(term, 1.0 / (freqs[term] ** 0.75)) for term in entity_terms if term in freqs]
            cte_values = ",".join("(?,?)" for _ in weighted)
            cte_args = [val for pair in weighted for val in pair]
            scope = a.where.replace("m.space", "+m.space")
            rows = a.db.execute(
                f"""WITH q(term, w) AS (VALUES {cte_values})
                    SELECT m.*, v.body, v.source_ref, d.summary, SUM(q.w) AS hit_weight
                    FROM q
                    JOIN entities e ON e.term = q.term
                    JOIN memories m ON m.id = e.id
                    JOIN versions v ON v.id = m.id AND v.version = m.version
                    LEFT JOIN derived d ON d.id = m.id AND d.version = m.version
                    WHERE {scope}
                    GROUP BY m.id
                    ORDER BY hit_weight DESC, m.key ASC, m.id ASC
                    LIMIT {a.engine.visits}""",
                tuple(cte_args) + a.visible,
            ).fetchall()
            if rows:
                top_weight = rows[0]["hit_weight"] or 1.0
                for row in rows:
                    hw = row["hit_weight"]
                    if hw >= top_weight:
                        seed_ratio = 1.0
                    elif hw >= 0.28:
                        seed_ratio = 0.86 + 0.14 * (hw / top_weight)
                    else:
                        seed_ratio = 0.40 + 0.35 * (hw / 0.28)
                    yield row, "entity", seed_ratio
    if text is not None:
        # Version join in Access.records prevents stale terms matching after an edit.
        query = string(text, 256).casefold()
        a.db.create_function("fold", 1, str.casefold)
        match = "instr(coalesce(d.terms,fold(m.key||' '||v.body)),?)>0"
        args = [query]
        indexed = a.engine.fts and len(query) >= 3 and "\0" not in query
        if indexed:
            # A pending current version is an extra seed, even before indexing.
            match += """ AND m.id IN (
                SELECT d.id FROM trigrams JOIN derived d ON d.rowid=trigrams.rowid
                WHERE trigrams MATCH ? UNION SELECT id FROM outbox WHERE done=0)"""
            args.append('"' + query.replace('"', '""') + '"')
        for row in a.records(match, args, f"ORDER BY m.key,m.id LIMIT {a.engine.visits}",
                             by_id=indexed):
            yield row, "text", 1.0


def search(a, policy, keys=(), refs=(), entities=(), text=None, strength=100):
    engine = a.engine
    queue, found = [], {}
    order = itertools.count()
    for row, kind, ratio in seeds(a, keys, refs, entities, text):
        seed_score = strength if ratio >= 1.0 else strength * ratio
        heapq.heappush(queue, (-seed_score, row["id"], kind, next(order), [], []))
    while queue and len(found) < engine.visits:
        negative, mid, kind, _, path, relations = heapq.heappop(queue)
        if mid in found:
            continue
        row = a.get(mid)
        path = path + [dict(id=mid, version=row["version"])]
        found[mid] = dict(id=mid, version=row["version"], score=-negative, path=path,
                          relations=relations, matched_by=kind)
        if len(relations) >= engine.hops or len(found) >= engine.visits:
            continue
        # Apply ACL and expiry BEFORE LIMIT so hidden neighbors never take a slot.
        neighbors = a.db.execute(f"""SELECT e.dst,e.rel,e.weight,m.required FROM edges e
            JOIN memories m ON m.id=e.dst WHERE e.src=? AND {a.where}
            ORDER BY e.rel,e.dst LIMIT ?""", (mid,) + a.visible + (engine.branch,))
        for dst, rel, fixed, pinned in neighbors:
            if dst in found:
                continue
            weight = policy[1] if rel == "related" and not pinned else fixed
            heapq.heappush(queue, (negative * weight, dst, kind, next(order), path, relations + [rel]))
    return found


def working(a, policy):
    row = a.db.execute("SELECT * FROM runs WHERE run=?", (a.run,)).fetchone()
    if row is None or row["policy"] != policy[0]:
        return {}
    return {mid: item for mid, item in json.loads(row["items"]).items() if valid(a, item)}


def _session_range(a):
    # Access.run is a compact JSON array. The next character is the run ID's
    # opening quote. Use a binary index range so %, _, case and quotes stay literal.
    prefix = dump([a.workspace, a.actor, a.session])[:-1] + ","
    return prefix, prefix + "\uffff"


def runs(a, limit=10):
    """Read only this session's valid active entries, retaining empty task slots."""
    rows = a.db.execute("""
        SELECT run,seq,items,policy,module_dir FROM runs LEFT JOIN run_modules USING(run)
        WHERE run>=? AND run<? ORDER BY seq DESC,run LIMIT ?""",
        _session_range(a) + (integer(limit, 1, 100),))
    policy = current_policy(a)[0]
    result = []
    for row in rows:
        active = []
        if row["policy"] == policy:
            for item in json.loads(row["items"]).values():
                if not item["active"] or not valid(a, item):
                    continue
                record = a.get(item["id"])
                terms = a.db.execute("SELECT term FROM entities WHERE id=? ORDER BY term", (item["id"],))
                active.append(dict(id=item["id"], key=record["key"], score=item["score"],
                                   summary=record["summary"] or summary(record["body"]),
                                   entities=[term for (term,) in terms]))
        active.sort(key=lambda i: (-i["score"], i["id"]))
        result.append(dict(run_id=json.loads(row["run"])[3], seq=row["seq"],
                           module_dir=row["module_dir"], active=active))
    return {"runs": result}


def prune_runs(a, limit=3):
    """Evict working sets only. Keep event receipts, memories and audit history."""
    stale = a.db.execute("""
        SELECT run FROM runs WHERE run>=? AND run<? ORDER BY seq DESC,run LIMIT -1 OFFSET ?""",
        _session_range(a) + (integer(limit, 1, 100),)).fetchall()
    a.db.executemany("DELETE FROM run_modules WHERE run=?", stale)
    a.db.executemany("DELETE FROM runs WHERE run=?", stale)
    return {"pruned": len(stale)}


def observe(a, event_id, seq, entities=(), refs=(), strength=100, steps=1, module_dir=None):
    integer(seq)
    integer(steps, 0, 10000)
    number(strength, 0, 100)
    string(event_id)
    previous = a.db.execute("SELECT seq FROM runs WHERE run=?", (a.run,)).fetchone()
    fresh = a.db.execute("INSERT OR IGNORE INTO observations VALUES(?,?)", (a.run, event_id))
    if not fresh.rowcount or (previous and seq <= previous[0]):
        return {"status": "ignored"}
    policy = current_policy(a)
    items = working(a, policy)
    if steps > 0:
        for entry in items.values():
            entry["score"] *= 2 ** (-steps / a.engine.half_life)
    for mid, new in search(a, policy, entities=entities, refs=refs, strength=strength).items():
        old = items.get(mid, {})
        if new["score"] >= old.get("score", 0):
            new["active"] = old.get("active", False)
            items[mid] = new
    keep = {}
    eligible = [item for item in items.values() if item["score"] >= 20]
    keys_by_id = {item["id"]: (row["key"] if (row := a.get(item["id"], False)) else "") for item in eligible}
    for item in sorted(eligible, key=lambda i: (-round(i["score"], 8), keys_by_id[i["id"]], i["id"])):
        if len(keep) < a.engine.visits:
            item["active"] = item["score"] >= (40 if item.get("active") else 60)
            keep[item["id"]] = item
    a.db.execute("INSERT OR REPLACE INTO runs VALUES(?,?,?,?)", (a.run, seq, dump(keep), policy[0]))
    if module_dir is not None:
        # The initial/default run and manually named tasks also need a durable module binding.
        a.db.execute("INSERT OR REPLACE INTO run_modules VALUES(?,?)", (a.run, string(module_dir, 4096)))
    return dict(status="applied", seq=seq, working=list(keep.values()))


def render(row, entry, brief=False):
    item = dict(id=row["id"], version=row["version"], key=row["key"], source_ref=row["source_ref"],
                path=entry["path"], matched_by=entry["matched_by"], relations=entry["relations"],
                score=round(entry["score"], 8))
    if brief:
        item["summary"] = row["summary"] or summary(row["body"])
    else:
        item["value"] = json.loads(row["body"])
    item["tokens"] = math.ceil(len(dump(item).encode()) / 3)
    return item


def package(a, policy, *, budget_tokens=1024, keys=(), refs=(), entities=(), text=None, live=True):
    budget = min(integer(budget_tokens, 0), integer(a.engine.cap, 0))
    hits = search(a, policy, keys, refs, entities, text)
    visited = list(hits)
    if live:
        for mid, item in working(a, policy).items():
            if item["active"] and item["score"] > hits.get(mid, {}).get("score", 0):
                hits[mid] = item
    pinned = list(a.records("m.required=1", (), "ORDER BY m.key,m.id"))
    required, trace = [], []
    for row in pinned:
        mid = row["id"]
        item = hits.pop(mid, dict(id=mid, version=row["version"], score=100,
                                  path=[dict(id=mid, version=row["version"])],
                                  matched_by="required", relations=[]))
        required.append(render(row, item))
        trace.append(dict(item, required=True, position=len(required), returned=True))
    cost = sum(i["tokens"] for i in required)
    insufficient = cost > budget
    truncated = insufficient
    if insufficient:
        required = []
        for t in trace:
            t.update(position=None, returned=False)
    left = budget - cost
    optional = []
    rows_by_id = {mid: a.get(mid) for mid in hits}
    for item in sorted(hits.values(), key=lambda i: (-round(i["score"], 8), rows_by_id[i["id"]]["key"], i["id"])):
        row = rows_by_id[item["id"]]
        result = render(row, item, item["score"] < 80)
        if result["tokens"] > left:
            truncated = True
            if "value" in result:
                result = render(row, item, True)
        sent = result["tokens"] <= left
        if sent:
            left -= result["tokens"]
            optional.append(result)
        trace.append(dict(item, required=False, returned=sent,
                          position=len(required)+len(optional) if sent else None))
    request = uid()
    if live:
        a.db.execute("INSERT INTO requests VALUES(?,?,?,?,?)",
                     (request, a.audience, policy[0], dump(trace), a.now))
    return dict(request_id=request, policy_version=policy[0], required=required, optional=optional,
                status="insufficient_budget" if insufficient else "ok", required_tokens=cost,
                budget_tokens=budget, tokens=0 if insufficient else budget-left,
                truncated=truncated, visited=visited)


def recall(a, budget_tokens=1024, keys=(), refs=(), entities=(), text=None):
    return package(a, current_policy(a), budget_tokens=budget_tokens, keys=keys, refs=refs,
                   entities=entities, text=text)
