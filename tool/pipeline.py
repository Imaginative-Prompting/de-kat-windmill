"""Timed end-to-end dry-run runner and Stage 10 judgment register."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

from ingest import config_digest, write_report

TOOL = Path(__file__).resolve().parent


def _latest_report(base, pattern):
    if not base.is_dir():
        return None
    matches = sorted(base.glob(pattern), key=lambda p: p.stat().st_mtime_ns, reverse=True)
    return matches[0] if matches else None


def _run_stage(project_dir, cli_args):
    t0 = time.monotonic()
    cmd = ["node", str(TOOL / "capture.mjs"), str(project_dir), *cli_args]
    proc = subprocess.run(cmd, text=True, capture_output=True)
    elapsed = time.monotonic() - t0
    return proc.returncode, elapsed, (proc.stdout or "").strip(), (proc.stderr or "").strip()


def build_phone_checklist(project_id, entries, judgments):
    """Build a short, scannable Stage 10 checklist a person can read and answer on a phone."""
    by_stage = {e["stage"]: e for e in entries}
    passed = sum(1 for e in entries if e["status"] == "pass")
    ask_human = []
    team_backlog = []

    # 1. Missing clip focals (automated calibration backlog)
    inv_e = by_stage.get("ingest")
    if inv_e and "missing focal:" in inv_e["summary"]:
        try:
            n_foc = int(inv_e["summary"].split("missing focal:")[1].strip().split()[0])
        except (ValueError, IndexError):
            n_foc = 0
        if n_foc > 0:
            team_backlog.append(f"Measure focal length on {n_foc} remaining clip(s) (SfM / landmarks).")

    # 2. Tracking / World alignment
    solve_issues = [e for e in entries if e["stage"].startswith("solve:") and e["status"] != "pass"]
    world_e = by_stage.get("world")
    if world_e and world_e["status"] != "pass":
        ask_human.append((
            "Check room orientation & scale",
            "Confirm the asymmetric landmark used for world alignment and one measured length.",
            "Reply: landmark OK / wrong side",
        ))
    elif solve_issues:
        clips = ", ".join(e["stage"].split(":", 1)[1] for e in solve_issues)
        team_backlog.append(f"Bridge split tracking components on {clips}.")

    # 3. Inventory (disputes need a human call; stale frames / fresh passes are team backlog)
    inv_floors = [e for e in entries if e["stage"].startswith("inventory:") and e["status"] != "pass"]
    if inv_floors:
        dispute_notes = []
        backlog_floors = []
        for e in inv_floors:
            fid = e["stage"].split(":", 1)[1]
            rp = Path(e["report"]) if e.get("report") else None
            issues = json.loads(rp.read_text()).get("issues", []) if rp and rp.is_file() else []
            disp = [x for x in issues if x.startswith("Open disputes")]
            if disp:
                nums = [int(w) for w in disp[0].replace(",", " ").split() if w.isdigit()]
                total_d = sum(nums)
                dispute_notes.append(f"{fid} ({total_d})" if total_d else fid)
            else:
                backlog_floors.append(fid)
        if dispute_notes:
            ask_human.append((
                "Settle open footage disputes",
                f"Look at native frames for {', '.join(dispute_notes)} and confirm what is really there.",
                "Reply per item: keep / remove / fix",
            ))
        if backlog_floors or inv_floors:
            team_backlog.append(f"Close inventory provenance & zero-addition reviews ({len(inv_floors)} floor(s)).")

    # 4. Geometry (floorplan + reprojection + placement)
    fp_bad = [e for e in entries if e["stage"].startswith("floorplan:") and e["status"] != "pass"]
    rep_full = [e for e in entries if e["stage"].startswith("reprojection:") and not e["stage"].endswith(":anchors") and e["status"] != "pass"]
    place_e = by_stage.get("placement")
    clash_e = by_stage.get("clash")
    if fp_bad or rep_full:
        stats = []
        if rep_full:
            rp = Path(rep_full[0]["report"]) if rep_full[0].get("report") else None
            if rp and rp.is_file():
                c = json.loads(rp.read_text()).get("counts") or {}
                if c:
                    stats.append(f"reprojection {c.get('pass', 0)}/{c.get('pass', 0) + c.get('fail', 0)} frames pass")
        if fp_bad:
            stats.append(fp_bad[0]["summary"].split("; ", 1)[-1])
        note = f" ({'; '.join(stats)})" if stats else ""
        ask_human.append((
            f"Review walls, doors & cabinets{note}",
            "Check worst-frame overlays: do edges miss in the same spot across angles (geometry) or jump in one view (camera)?",
            "Reply: rebuild geometry / fix camera",
        ))
    if place_e and place_e["status"] != "pass":
        team_backlog.append(f"Refresh placement labels & censuses ({place_e['summary']}).")
    if clash_e and clash_e["status"] != "pass":
        team_backlog.append(f"Fix clipping / clearances ({clash_e['summary']}).")

    # 5. Materials & Light (visual look + held-out sign-off)
    mat_open = [e for e in entries if e["stage"].startswith("materials:") and e["status"] != "pass"]
    if mat_open:
        names = ", ".join(e["stage"].split(":", 1)[1] for e in mat_open)
        ask_human.append((
            f"Approve sampled materials ({names})",
            "Check observed vs de-lit 2x2 tile and a second view: any seams or baked-in shadows?",
            "Reply: looks right / re-sample",
        ))
    light_open = [e for e in entries if e["stage"].startswith("light:") and e["status"] != "pass"]
    if light_open:
        names = ", ".join(e["stage"].split(":", 1)[1] for e in light_open)
        ask_human.append((
            f"Check room lighting ({names})",
            "Compare render vs your frame: does every bright pool come from a real window or lamp?",
            "Reply: matches / too bright or dark",
        ))

    # 6. Tour & Package (phone visual check)
    tour_e = by_stage.get("tour")
    if tour_e and tour_e["status"] != "pass":
        ask_human.append((
            "Check tour tracks & labels",
            "Verify every camera path is clean and non-visitor viewpoints are clearly marked.",
            "Reply: tracks OK / fix <track>",
        ))
    pkg_e = next((e for e in entries if e["stage"].startswith("package:")), None)
    if pkg_e:
        pp = Path(pkg_e["report"]) if pkg_e.get("report") else None
        pd = json.loads(pp.read_text()) if pp and pp.is_file() else {}
        if pkg_e["status"] != "pass":
            team_backlog.append(f"Fix phone package / loading gate ({pkg_e['summary']}).")
        elif pd.get("live_pending"):
            ask_human.append((
                "Spot-check phone load & track starts",
                "Run live WebKit reveal check and glance at track start views: any pop-in or slow interior switch?",
                "Reply: smooth / saw pop-in on <track>",
            ))

    lines = [
        f"# {project_id} — Quick Check (phone)",
        "",
        f"Status: **{passed}/{len(entries)}** checks passing · **{len(ask_human)}** for you · **{len(team_backlog)}** for team",
        "",
        "## Needs your call (reply by number)",
        "",
    ]
    if not ask_human:
        lines.append("- [x] Nothing waiting on you — all human checks are clear.")
    else:
        for i, (title, prompt, reply) in enumerate(ask_human, start=1):
            lines.append(f"- [ ] **{i}. {title}**")
            lines.append(f"  {prompt}")
            lines.append(f"  *{reply}*")
            lines.append("")
    if team_backlog:
        lines += ["## Team / machine backlog (no action needed)", ""]
        for item in team_backlog:
            lines.append(f"- {item}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def print_latest_checklist(cfg, work):
    """Print the latest phone-ready Stage 10 checklist, refreshing from any newer world/live-package runs."""
    latest = _latest_report(work / "dry-run", "run-*/report.json")
    if not latest:
        raise ValueError("No dry-run report yet; run `capture.mjs <project> run` first")
    doc = json.loads(latest.read_text())
    stages = [dict(s) for s in doc["stages"]]
    # Reflect a newer passing world.json or live package report without needing a full re-run.
    wp = work / "world.json"
    if wp.is_file():
        wdoc = json.loads(wp.read_text())
        comps = wdoc.get("components", [])
        if comps and all(c.get("verdict") == "pass" for c in comps):
            for s in stages:
                if s["stage"] == "world":
                    s["status"] = "pass"
                    s["summary"] = f"{len(comps)}/{len(comps)} component(s) passed Sim(3) + controls"
                    s["report"] = str(wp)
    live_pkg = _latest_report(work / "package" / "live", "run-*/package.json")
    if live_pkg:
        lpd = json.loads(live_pkg.read_text())
        for s in stages:
            if s["stage"].startswith("package:"):
                prev = json.loads(Path(s["report"]).read_text()) if s.get("report") and Path(s["report"]).is_file() else {}
                if lpd.get("verdict") == "pass" and lpd.get("model_sha256") == prev.get("model_sha256"):
                    s["stage"] = "package:live"
                    s["status"] = "pass"
                    s["report"] = str(live_pkg)
    text = build_phone_checklist(doc["project"], stages, doc.get("judgment_register", []))
    (latest.parent / "checklist.md").write_text(text)
    (work / "checklist.md").write_text(text)
    print(text, end="")
    return latest.parent / "checklist.md"


def _judgment(stage, question, evidence, owner="human or model reviewer"):
    return dict(stage=stage, owner=owner, question=question, evidence=evidence)


def run_pipeline(cfg, root, work, spec_path=None, skip_slow=False, package_mode="static"):
    project_dir = work.parent
    cfg_path = spec_path or (project_dir / "pipeline.json")
    spec = json.loads(cfg_path.read_text()) if cfg_path.is_file() else {}
    started = time.monotonic()
    entries = []
    judgments = []

    def record(num, name, cli_args, automation, status, elapsed_s, summary, report_path=None, exit_code=None):
        entries.append(dict(
            stage_number=num,
            stage=name,
            command=" ".join(["node tool/capture.mjs", str(project_dir.name), *cli_args]) if cli_args else None,
            automation=automation,
            status=status,
            exit_code=exit_code,
            elapsed_s=round(elapsed_s, 3),
            summary=summary,
            report=str(report_path) if report_path else None,
        ))

    # 1. Ingest
    rc, dt, out, err = _run_stage(project_dir, ["ingest"])
    ingest_path = work / "ingest.json"
    if rc == 0 and ingest_path.is_file():
        inv = json.loads(ingest_path.read_text())
        missing_focal = inv.get("missing", {}).get("focal", [])
        summary = f"{len(inv['media'])} originals ({sum(m['bytes'] for m in inv['media']) / 1e6:.1f} MB); missing focal: {len(missing_focal)}"
        record(1, "ingest", ["ingest"], "unattended", "pass", dt, summary, ingest_path, rc)
        if missing_focal:
            judgments.append(_judgment(
                "1. Ingest",
                f"Measure per-clip focal length (SfM or free-landmark fit) for {len(missing_focal)} clip(s): {', '.join(missing_focal)}.",
                str(ingest_path),
            ))
    else:
        record(1, "ingest", ["ingest"], "unattended", "fail", dt, err or out, ingest_path if ingest_path.is_file() else None, rc)

    # 2. Frames
    rc, dt, out, err = _run_stage(project_dir, ["frames"])
    frame_lines = [ln for ln in out.splitlines() if ln.strip()]
    total_frames = sum(int(ln.split(": ", 1)[1].split()[0]) for ln in frame_lines if ": " in ln and ln.split(": ", 1)[1].split()[0].isdigit())
    record(2, "frames", ["frames"], "unattended", "pass" if rc == 0 else "fail", dt,
           f"{len(frame_lines)} clip(s), {total_frames} indexed frames" if rc == 0 else (err or out),
           work / "frames", rc)

    # 2b. Solve (reported from latest cached solve or awaiting run; full SfM is run explicitly per clip)
    solve_clips = spec.get("solveClips", [])
    if solve_clips:
        for cid in solve_clips:
            latest = _latest_report(work / "solve" / cid, "run-*/report.json")
            if latest:
                sr = json.loads(latest.read_text())
                summary = f"{cid}: {sr['registered']}/{sr['offered']} registered in {sr['models']} component(s)"
                record("2b", f"solve:{cid}", ["solve", "--clip", cid], "unattended (explicit)", "pass" if sr["models"] == 1 and sr["registered"] == sr["offered"] else "review",
                       sum(sr.get("elapsed_s", {}).values()), summary, latest, 0)
                if sr["models"] != 1 or sr["unregistered"]:
                    judgments.append(_judgment(
                        f"2b. Solve ({cid})",
                        f"Track split into {sr['models']} components with {len(sr['unregistered'])} unregistered frame(s); inspect component breaks, sharp viewing-angle gaps, and hybrid feature bridging.",
                        str(latest),
                    ))
            else:
                record("2b", f"solve:{cid}", ["solve", "--clip", cid], "unattended (explicit)", "awaiting-input", 0.0,
                       f"No solve run found in .capture/solve/{cid}; run capture.mjs solve --clip {cid} --vocab ...", None, None)
                judgments.append(_judgment(
                    f"2b. Solve ({cid})",
                    f"Run sequential SfM solve on {cid} and review registered frames, components and reprojection error.",
                    str(work / "solve" / cid),
                ))

    # 3. World alignment
    world_input = project_dir / spec.get("world", "world.json")
    if world_input.is_file():
        rc, dt, out, err = _run_stage(project_dir, ["world", "--input", str(world_input)])
        wp = work / "world.json"
        wdoc = json.loads(wp.read_text()) if wp.is_file() else {}
        comps = wdoc.get("components", [])
        passed = sum(1 for c in comps if c.get("verdict") == "pass")
        record(3, "world", ["world"], "unattended + landmark survey", "pass" if rc == 0 else "review", dt,
               f"{passed}/{len(comps)} component(s) passed Sim(3) + controls" if comps else (err or out), wp if wp.is_file() else None, rc)
        if rc != 0:
            judgments.append(_judgment(
                "3. World",
                "Inspect outlier anchors, confirm the asymmetric bearing landmark's physical identity, and verify held-out control residuals.",
                str(wp),
            ))
    else:
        record(3, "world", ["world"], "awaiting surveyed landmarks", "awaiting-input", 0.0,
               f"Missing {world_input.name}; populate surveyed static 3D point correspondences and reserved controls", None, None)
        judgments.append(_judgment(
            "3. World",
            "Supply surveyed static 3D correspondences (with an asymmetric bearing anchor, gravity up-vector, known length, and reserved held-out controls) in world.json, then run capture.mjs world.",
            str(world_input),
        ))

    # 4. Inventory
    inv_floors = spec.get("inventoryFloors") or [f["id"] for f in cfg["floors"]]
    for fid in inv_floors:
        rc, dt, out, err = _run_stage(project_dir, ["inventory", "--floor", fid])
        ip = work / "inventory" / f"{fid}.json"
        idoc = json.loads(ip.read_text()) if ip.is_file() else {}
        issues = idoc.get("issues", [])
        record(4, f"inventory:{fid}", ["inventory", "--floor", fid], "validator unattended; passes human/model",
               "pass" if rc == 0 else "review", dt,
               f"{idoc.get('verdict', 'fail')}; {len(issues)} open gate issue(s)", ip if ip.is_file() else None, rc)
        if issues:
            judgments.append(_judgment(
                f"4. Inventory ({fid})",
                "Resolve open inventory gates: " + "; ".join(issues[:4]),
                str(ip),
            ))

    # 4b & 5. Geometry gates (floorplan, placement, clash, reprojection)
    if (project_dir / "geometry.json").is_file():
        for fid in spec.get("floorplanFloors", []):
            rc, dt, out, err = _run_stage(project_dir, ["floorplan", "--floor", fid])
            gp = _latest_report(work / "floorplan" / fid, "run-*/gate.json")
            gd = json.loads(gp.read_text()) if gp else {}
            record("4b", f"floorplan:{fid}", ["floorplan", "--floor", fid], "unattended",
                   gd.get("verdict", "fail"), dt,
                   f"{gd.get('verdict', 'fail')}; {gd.get('samples', 0)} walls/doors, {len(gd.get('outside_tolerance', []))} >10 cm, {len(gd.get('missing_measurement', []))} unmeasured",
                   gp, rc)
            if rc != 0:
                judgments.append(_judgment(
                    f"4b. Floorplan ({fid})",
                    "Inspect plan.png against original frames: verify walls/doors over 10 cm, unmeasured contacts, and toured boundary closures.",
                    str(gp),
                ))

        rc, dt, out, err = _run_stage(project_dir, ["placement"])
        gp = _latest_report(work / "placement" / "scene", "run-*/gate.json")
        gd = json.loads(gp.read_text()) if gp else {}
        record(5, "placement", ["placement"], "unattended", gd.get("verdict", "fail"), dt,
               f"{gd.get('verdict', 'fail')}; {gd.get('samples', 0)} objects, {gd.get('failures', '?')} failures", gp, rc)
        if rc != 0:
            judgments.append(_judgment(
                "5. Placement",
                "Refresh placement outline censuses on the current model, inspect failing camera controls before moving objects, and label unlabelled cameras.",
                str(gp),
            ))

        if skip_slow:
            gp = _latest_report(work / "clash" / "scene", "run-*/gate.json")
            gd = json.loads(gp.read_text()) if gp else {}
            record(5, "clash", ["clash"], "unattended (cached; --skip-slow)", gd.get("verdict", "skipped"),
                   gd.get("elapsed_s", 0.0),
                   f"cached {gd.get('verdict', 'none')}; {gd.get('samples', 0)} motion states, {gd.get('tracks', 0)} tracks" if gd else "skipped (--skip-slow)",
                   gp, 0 if gd.get("verdict") == "pass" else None)
        else:
            rc, dt, out, err = _run_stage(project_dir, ["clash"])
            gp = _latest_report(work / "clash" / "scene", "run-*/gate.json")
            gd = json.loads(gp.read_text()) if gp else {}
            record(5, "clash", ["clash"], "unattended", gd.get("verdict", "fail"), dt,
                   f"{gd.get('verdict', 'fail')}; {gd.get('samples', 0)} motion states, {gd.get('tracks', 0)} camera tracks", gp, rc)
            if rc != 0:
                judgments.append(_judgment(
                    "5. Clash",
                    "Eliminate every static, motion, gear-mesh or camera-track interpenetration before release.",
                    str(gp),
                ))

        for entry in spec.get("reprojection", []):
            cid = entry["clip"]
            args = ["reprojection", "--clip", cid] + (["--anchors"] if entry.get("anchors") else [])
            label = f"reprojection:{cid}" + (":anchors" if entry.get("anchors") else "")
            rc, dt, out, err = _run_stage(project_dir, args)
            gp = _latest_report(work / "reprojection" / cid, "run-*/gate.json")
            gd = json.loads(gp.read_text()) if gp else {}
            record(5, label, args, "unattended", gd.get("verdict", "fail"), dt,
                   f"{gd.get('verdict', 'fail')}; {gd.get('samples', 0)} frames" + (f" ({gd.get('reason')})" if gd.get("reason") else ""),
                   gp, rc)
            if rc != 0:
                mode_tag = "anchors" if entry.get("anchors") else "full"
                judgments.append(_judgment(
                    f"5. Reprojection ({cid} {mode_tag})",
                    "Separate pose suspects from geometry suspects across worst-frame overlays; ensure world-space keyframes are published for full gate.",
                    str(gp),
                ))

    # 6. Materials
    for mat_file in spec.get("materials", []):
        mp = project_dir / mat_file
        rc, dt, out, err = _run_stage(project_dir, ["materials", "--input", str(mp)])
        rp = _latest_report(work / "materials", "run-*/material.json")
        rd = json.loads(rp.read_text()) if rp else {}
        verdict = rd.get("verdict", "fail" if rc else "candidate")
        record(6, f"materials:{mp.stem}", ["materials", "--input", mat_file], "extraction unattended; visual/held-out review",
               verdict, dt,
               f"{verdict}; {rd.get('output_size')} {rd.get('recipe', {}).get('mode')}; {len(rd.get('held_out', []))} held-out view(s)",
               rp, rc)
        if verdict != "pass":
            judgments.append(_judgment(
                f"6. Materials ({mp.stem})",
                "Inspect observed.png, albedo 2x2 repeat and normal/ORM maps; supply an independent held-out view in the recipe to verify no baked-in lighting or misregistration.",
                str(rp),
            ))

    # 7. Light
    for light_file in spec.get("lights", []):
        lp = project_dir / light_file
        rc, dt, out, err = _run_stage(project_dir, ["light", "--input", str(lp)])
        area = json.loads(lp.read_text()).get("area", lp.stem)
        rp = _latest_report(work / "light" / area, "run-*/light.json")
        rd = json.loads(rp.read_text()) if rp else {}
        verdict = rd.get("verdict", "fail" if rc else "calibration candidate")
        after = rd.get("after") or {}
        bake_status = (rd.get("bake") or {}).get("source_hash_status")
        record(7, f"light:{area}", ["light", "--input", light_file], "fit unattended; bake on a GPU; held-out review",
               verdict, dt,
               f"{verdict}; {after.get('within_15_count', '?')}/36 cells within 15%; {len(rd.get('held_out', []))} held-out cam(s); bake source hash: {bake_status or 'n/a'}",
               rp, rc)
        if verdict != "pass":
            judgments.append(_judgment(
                f"7. Light ({area})",
                "Verify every bright/dark pool matches a real filmed source, record source_sha256 in the bake manifest, and evaluate a reserved held-out camera at the same exposure.",
                str(rp),
            ))

    # 8. Tour
    tour_cfg = project_dir / spec.get("tour", "tour.json")
    if tour_cfg.is_file():
        rc, dt, out, err = _run_stage(project_dir, ["tour", "--input", str(tour_cfg)])
        tp = _latest_report(work / "tour", "run-*/tour.json")
        td = json.loads(tp.read_text()) if tp else {}
        record(8, "tour", ["tour"], "unattended", td.get("verdict", "fail"), dt,
               f"{td.get('verdict', 'fail')}; {td.get('track_count', 0)} tracks, {td.get('part_count', 0)} parts, {len(td.get('issues', []))} issues",
               tp, rc)
        if rc != 0:
            judgments.append(_judgment(
                "8. Tour",
                "Fix failing tour track, label or evidence-provenance checks and visually review every track start on phone and desktop.",
                str(tp),
            ))

    # 9. Package
    delivery_cfg = project_dir / spec.get("delivery", "delivery.json")
    if delivery_cfg.is_file():
        rc, dt, out, err = _run_stage(project_dir, ["package", "--mode", package_mode, "--input", str(delivery_cfg)])
        pp = _latest_report(work / "package" / package_mode, "run-*/package.json")
        pd = json.loads(pp.read_text()) if pp else {}
        record(9, f"package:{package_mode}", ["package", "--mode", package_mode],
               "unattended (CPU static)" if package_mode == "static" else "live browser",
               pd.get("verdict", "fail"), dt,
               f"{pd.get('verdict', 'fail')}; model {str(pd.get('model_sha256', ''))[:12]} ({(pd.get('model_gzip_bytes', 0) / 1e6):.2f} MB gz); {len(pd.get('issues', []))} issues",
               pp, rc)
        if pd.get("live_pending"):
            judgments.append(_judgment(
                "9. Package (live browser)",
                "Run live quiet-WebKit release-8 reveal, switch-tour and swap-proof checks in a headless browser, and visually inspect every track start still.",
                str(pp),
                owner="GPU bake + human visual review",
            ))
        elif rc != 0:
            judgments.append(_judgment(
                "9. Package",
                "Resolve packaging, loading reveal or phone performance budget breaches on the exact release bytes.",
                str(pp),
            ))

    total_elapsed = round(time.monotonic() - started, 3)
    all_passed = all(e["status"] == "pass" for e in entries) and not judgments
    verdict = "pass" if all_passed else "open"
    report = dict(
        project=cfg["id"],
        config_sha256=config_digest(cfg),
        verdict=verdict,
        total_elapsed_s=total_elapsed,
        stages=entries,
        judgment_register=judgments,
    )

    lines = [
        f"# Capture-to-tour dry run: {cfg['id']}",
        "",
        f"- **Verdict:** `{verdict}` ({sum(1 for e in entries if e['status'] == 'pass')}/{len(entries)} steps passed, {len(judgments)} open judgment item(s))",
        f"- **Total wall time:** {total_elapsed:.2f} s",
        "",
        "## Stage timings and status",
        "",
        "| Stage | Step | Automation | Status | Time (s) | Summary |",
        "|---|---|---|---|---:|---|",
    ]
    for e in entries:
        lines.append(f"| {e['stage_number']} | `{e['stage']}` | {e['automation']} | **{e['status']}** | {e['elapsed_s']:.2f} | {e['summary']} |")
    lines += ["", "## Stage 10 — Judgment register", ""]
    if not judgments:
        lines.append("No open judgment items.")
    else:
        for i, j in enumerate(judgments, start=1):
            lines.append(f"{i}. **{j['stage']}** ({j['owner']}): {j['question']} (`{j['evidence']}`)")
    md_text = "\n".join(lines) + "\n"

    checklist_text = build_phone_checklist(cfg["id"], entries, judgments)
    base = work / "dry-run"
    base.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=base) as td:
        out_dir = Path(td) / "bundle"
        out_dir.mkdir()
        write_report(out_dir / "report.json", report)
        (out_dir / "report.md").write_text(md_text)
        (out_dir / "checklist.md").write_text(checklist_text)
        final = base / ("run-" + uuid4().hex[:12])
        out_dir.rename(final)
    (work / "checklist.md").write_text(checklist_text)
    print(f"dry-run ({cfg['id']}): {verdict}; {len(entries)} steps in {total_elapsed:.2f} s; {len(judgments)} open judgment item(s); {final / 'report.md'} (phone checklist: {final / 'checklist.md'})")
    if verdict != "pass":
        raise ValueError(f"Whole-space dry-run remains open ({len(judgments)} judgment item(s)): {final / 'report.md'}")
