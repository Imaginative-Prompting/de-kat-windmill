"""Validate independent visual audits, exposure identity, reconciliation and omission reviews."""
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path

from jsonschema import Draft202012Validator

from ingest import config_digest, digest, write_report

SCHEMA = Path(__file__).with_name("inventory.schema.json")


def _clean_nulls(row):
    for key in ("frame", "pts", "pts_s", "time_s", "end_s", "end_frame", "end_pts", "end_pts_s"):
        if key in row and row[key] is None:
            row.pop(key)
    return row


def normalize(doc):
    # Accept lane field spellings from passes A, B, C and merged outputs.
    # Never infer a variable-rate exposure from a nominal sample time.
    if isinstance(doc.get("pass"), str):
        doc["pass"] = doc["pass"].lower()
        if doc["pass"] == "merged":
            doc["pass"] = "reconciled"
    for c in doc.get("clips_audited", []):
        if "sampling" not in c:
            c["sampling"] = c.get("method") or c.get("how")
        if c.get("clip"):
            c["file"] = c["clip"]
        elif c.get("file"):
            c["file"] = Path(c["file"]).name
    for b in doc.get("boundary", []):
        if "wall" not in b and "wall_id" in b:
            b["wall"] = b["wall_id"]
    for item in doc.get("items", []):
        if "size" not in item and "size_m" in item:
            item["size"] = item["size_m"]
        evidence = []
        for row in item.get("evidence", []):
            row = _clean_nulls(dict(row))
            refs = row.get("frame_refs")
            if not refs:
                evidence.append(row)
                continue
            valid_refs = [ref for ref in refs if ref.get("frame") is not None]
            if not valid_refs:
                row.pop("frame_refs", None)
                evidence.append(row)
                continue
            for ref in valid_refs:
                e = _clean_nulls({**row, **ref})
                e.pop("frame_refs", None)
                if e.get("pts_s") is not None:
                    e["sample_time_s"] = e.get("time_s")
                    e.pop("time_s", None)
                evidence.append(e)
                if ref.get("end_frame") is not None:
                    end = _clean_nulls({**e, "frame": ref["end_frame"], "pts": ref.get("end_pts"),
                                        "pts_s": ref.get("end_pts_s")})
                    end.pop("time_s", None)
                    evidence.append(end)
        item["evidence"] = evidence
        for e in item.get("evidence", []):
            if "frame_region" not in e and "where" in e:
                e["frame_region"] = e["where"]
        for p in item.get("plan_points", []):
            _clean_nulls(p)
            if p.get("frame") is not None and p.get("pts_s") is not None:
                p["sample_time_s"] = p.get("time_s")
                p.pop("time_s", None)
            if "pixels" not in p and "points" in p:
                p["pixels"] = [v["px"] for v in p["points"]]
            if "image_size" not in p and "frame_size" in p:
                p["image_size"] = p["frame_size"]
    return doc


def coverage(rows, aliases, expected):
    def resolve_key(c):
        raw = c.get("file") or c.get("clip") or ""
        return raw if raw in aliases else Path(raw).name
    ids = {aliases.get(resolve_key(c), {}).get("id", resolve_key(c)) for c in rows}
    return [f"Missing inspection method for {c.get('file') or c.get('clip')}" for c in rows
            if not (c.get("sampling") or c.get("method") or c.get("how"))] + [
        f"Missing review of {v}" for v in sorted(expected - ids)] + [
        f"Unknown media {c.get('file') or c.get('clip')}" for c in rows if resolve_key(c) not in aliases]


def _load_index(media, work, indexes):
    key = media["id"]
    if key not in indexes:
        bundle = work / "frames" / key / ("v1-" + media["sha256"])
        meta = bundle / "frames.json"
        if not meta.is_file():
            return None, f"Decode frames for {key}"
        sums = json.loads((bundle / "checksums.json").read_text())
        if sums["frames_json"] != digest(meta):
            raise ValueError(f"{key}: corrupt frame index")
        indexes[key] = json.loads(meta.read_text())
    return indexes[key], None


def check_exposure(o, media, work, indexes, *, require_frame=True):
    if media["kind"] == "photo":
        if any(o.get(k) not in (None, 0) for k in ("frame", "pts", "pts_s", "time_s")) or o.get("times_s"):
            return "Still photo has a video frame locator"
    else:
        has_frame_or_pts = any(o.get(k) is not None for k in ("frame", "pts", "pts_s"))
        if require_frame or has_frame_or_pts:
            i = o.get("frame")
            has_timing = (type(o.get("pts")) is int or
                          type(o.get("pts_s")) in (int, float) or
                          type(o.get("time_s")) in (int, float))
            if type(i) is not int or not has_timing:
                return "Video evidence needs a verified presentation ordinal and PTS"
            index, err = _load_index(media, work, indexes)
            if err:
                return err
            if index["source_sha256"] != media["sha256"] or not 0 <= i < len(index["frames"]):
                return "Frame outside this source index"
            r = index["frames"][i]
            if r["pts"] != o.get("pts", r["pts"]) or r["frame"] != i:
                return "Ordinal and PTS identify different exposures"
            tick = Fraction(index["time_base"])
            tol = max(float(tick) / 2, 1e-4)
            for field, expected in (("pts_s", float(r["pts"] * tick)), ("time_s", r["time_s"])):
                if field in o:
                    seconds = o[field]
                    if type(seconds) not in (int, float) or not math.isfinite(seconds) or abs(expected - seconds) > tol:
                        return "Annotation time differs from the indexed PTS"
        else:
            # General sighting: clip + time/times + region without a measured pixel contact.
            times = list(o.get("times_s") or [])
            for field in ("time_s", "end_s"):
                if field in o:
                    times.append(o[field])
            if not times:
                return "Video sighting needs a timestamp or verified frame ordinal"
            limit = float(media.get("duration_s") or 0) + 1.0
            for t in times:
                if type(t) not in (int, float) or not math.isfinite(t) or t < 0 or (limit > 1.0 and t > limit):
                    return "Sighting timestamp outside clip duration"
    if "pixels" in o:
        w, h = o["image_size"]
        native = media["display_size"]
        # EXIF sensor-space observations need explicit conversion before use.
        if abs(w / h / (native[0] / native[1]) - 1) > .002:
            return "Annotation raster has a different displayed aspect"
        if any(not (0 <= x < w and 0 <= y < h) for x, y in o["pixels"]):
            return "Pixel outside annotation raster"
    return None


def audit_floor(floor, directory, media, work, schema):
    expected = set(floor["media"])
    aliases = {}
    for m in media:
        for key in [m["id"], m["file"]]:
            if key in aliases and aliases[key]["id"] != m["id"]:
                raise ValueError(f"Ambiguous media ID/file alias {key}")
            aliases[key] = m
    docs, hashes, indexes = {}, {}, {}
    issues, passes = [], {}
    for name in ("a", "b", "reconciled"):
        path = (directory if name == "reconciled" else directory / name) / (floor["id"] + ".json")
        if not path.is_file():
            issues.append(f"Awaiting {name} inventory")
            continue
        hashes[name] = digest(path)
        doc = normalize(json.loads(path.read_text()))
        docs[name] = doc
        problems = [f"{e.json_path}: {e.message}" for e in schema.iter_errors(doc)]
        if doc.get("floor") != floor["id"] or doc.get("pass") != name:
            problems.append("Wrong floor or pass identity")
        if name in ("a", "b"):
            if not doc.get("auditor"):
                problems.append("Missing auditor identity")
            if not doc.get("clips_audited"):
                problems.append("Missing clips_audited coverage")
            else:
                problems.extend(coverage(doc["clips_audited"], aliases, expected))
        elif doc.get("clips_audited"):
            problems.extend(coverage(doc["clips_audited"], aliases, expected))
        rows = doc.get("items", [])
        item_ids = {it.get("id") for it in rows}
        if len(item_ids) != len(rows):
            problems.append("Duplicate item IDs")
        for b in doc.get("boundary", []):
            if b.get("wall") not in item_ids:
                problems.append(f"Unknown boundary item {b.get('wall')}")
        for it in rows:
            status = (it.get("model") or {}).get("status")
            ev_rows = it.get("evidence", [])
            if status != "extra" and not ev_rows:
                problems.append(f"{it.get('id')}: non-extra item needs footage evidence")
            for require_frame, obs in ((False, ev_rows), (True, it.get("plan_points", []))):
                for o in obs:
                    m = aliases.get(o.get("clip"))
                    if not m:
                        problem = "Unknown evidence source"
                    else:
                        try:
                            problem = check_exposure(o, m, work, indexes, require_frame=require_frame)
                        except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
                            problem = f"Invalid annotation: {error}"
                    if problem:
                        problems.append(f"{it.get('id')}/{o.get('clip')}: {problem}")
        passes[name] = dict(sha256=hashes[name], auditor=doc.get("auditor"), items=len(rows),
                            kinds=dict(Counter(it.get("kind") for it in rows)), issues=problems)
        if problems:
            issues.append(f"{name}: {len(problems)} annotation or coverage issues")
    reviewers = [docs[k].get("auditor") for k in ("a", "b") if k in docs]
    if len(set(reviewers)) != len(reviewers):
        issues.append("Passes A and B need independent reviewers")
    final = docs.get("reconciled")
    if final and len(docs) == 3:
        if final.get("inputs") != {k: hashes[k] for k in ("a", "b")}:
            issues.append("Reconciliation needs the current A and B hashes")
        retained = {r["id"] for r in final["items"]}
        for k in ("a", "b"):
            source_ids = {s["id"] for item in final["items"] for s in item.get("sources", []) if s.get("pass") == k}
            disposition = {r["id"] for r in final.get("decisions", []) if r.get("pass") == k and
                           r.get("reason") and (r.get("resolved_to") in retained or r.get("resolved_to") is None)}
            for item in docs[k]["items"]:
                if item["id"] not in retained | disposition | source_ids:
                    issues.append(f"{k}/{item['id']}: missing reconciliation decision")
        disputed = [d for d in final.get("disputed_items", []) if d.get("status", "disputed") != "resolved"]
        open_disagreements = [d for d in final.get("open_disagreements", []) if d.get("status") != "resolved"]
        if disputed or open_disagreements:
            issues.append(f"Open disputes remain: {len(disputed)} disputed items, {len(open_disagreements)} disagreements")
    fresh = directory / "reviews" / floor["id"]
    zero, additions, seen = [], [], set(reviewers + [final.get("auditor") if final else None])
    legacy_paths = [directory / p / (floor["id"] + "-additions.json") for p in ("c", "d")]
    reviews = sorted(fresh.glob("*.json")) + [p for p in legacy_paths if p.is_file()]
    for path in reviews:
        r = json.loads(path.read_text())
        who = r.get("auditor")
        independent = isinstance(who, str) and bool(who.strip()) and who not in seen
        seen.add(who)
        is_legacy = path in legacy_paths
        if is_legacy and not r.get("inventory_sha256"):
            issues.append(f"{path.name}: omission review exists; identify the reconciled snapshot it inspected")
        if not final or r.get("inventory_sha256") != hashes["reconciled"]:
            continue
        found = r.get("additions") if "additions" in r else r.get("items")
        audited = r.get("clips_audited") or (r.get("search_method") or {}).get("clips_audited") or []
        if r.get("floor") != floor["id"] or not independent or not isinstance(found, list):
            issues.append(f"Invalid omission review {path.name}")
        elif issues_covered := coverage(audited, aliases, expected):
            issues.extend(issues_covered)
        elif found:
            additions.append(path.name)
        else:
            zero.append(path.name)
    if additions:
        issues.append("Reconcile new discoveries: " + ", ".join(additions))
    if not zero:
        issues.append("Awaiting fresh zero-addition review of current reconciled inventory")
    return dict(floor=floor["id"], verdict="review" if issues else "pass", passes=passes,
                zero_addition_reviews=zero, issues=issues)


def run_inventory(cfg, work, selected):
    current = json.loads((work/"ingest.json").read_text())
    if current.get("config_sha256") != config_digest(cfg):
        raise ValueError("Run ingest for the current config first")
    directory = (work.parent/cfg.get("inventoryRoot","inventory")).resolve()
    floors = [f for f in cfg["floors"] if not selected or f["id"]==selected]
    if not floors:
        raise ValueError("Choose a configured floor to audit")
    schema = Draft202012Validator(json.loads(SCHEMA.read_text()))
    passed = True
    for f in floors:
        r = audit_floor(f,directory,current["media"],work,schema)
        path = work/"inventory"/(f["id"]+".json")
        write_report(path,r)
        print(f"{f['id']}: {r['verdict']}; {', '.join(r['issues']) or 'independent passes reconciled'}; {path}")
        passed &= not r["issues"]
    if not passed:
        raise ValueError("Inventory evidence remains open")
