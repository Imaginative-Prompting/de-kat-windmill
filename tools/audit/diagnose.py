"""Cross-view evidence for which lane should inspect an architectural mismatch."""

import numpy as np


def exposure(row):
    # Older anchor rows may have multiple alternate poses for the same photo.
    return row["frame"] if row.get("frame") is not None else row["image"]


def diagnose(frames):
    poses = []
    for row in frames:
        tested = {name: m for name, m in row["objects"].items() if m["verdict"] in ("pass", "fail")}
        recovered = {}
        for name, m in tested.items():
            if m["verdict"] != "fail":
                continue
            elsewhere = [
                f["camera"]
                for f in frames
                if exposure(f) != exposure(row) and f["objects"].get(name, {}).get("verdict") == "pass"
            ]
            if elsewhere:
                recovered[name] = elsewhere
        if len(tested) >= 2 and len(recovered) > len(tested) / 2:
            poses.append(
                dict(
                    camera=row["camera"],
                    frame=row.get("frame"),
                    time_s=row["time_s"],
                    objects_tested=len(tested),
                    failing_here_passing_elsewhere=recovered,
                )
            )
    pose_ids = {p["camera"] for p in poses}
    geometry = []
    for name in sorted({n for row in frames for n in row["objects"]}):
        failing = {}
        for row in frames:
            obj = row["objects"].get(name, {})
            if row["camera"] in pose_ids or obj.get("verdict") != "fail":
                continue
            failing.setdefault(exposure(row), (row, obj))
        if len(failing) < 3:
            continue
        evidence = list(failing.values())
        directions = np.array([obj["view_direction"] for _, obj in evidence])
        # Opposite looking directions have 180 degrees between them. Avoid duplicate poses
        # of one exposure and require real viewpoint separation in world space.
        i, j = np.unravel_index(np.argmin(directions @ directions.T), (len(evidence), len(evidence)))
        separation = float(np.degrees(np.arccos(np.clip(directions[i] @ directions[j], -1, 1))))
        if separation >= 25:
            geometry.append(
                dict(
                    object=name,
                    distinct_failing_frames=len(failing),
                    view_spread_deg=separation,
                    separated_cameras=[evidence[i][0]["camera"], evidence[j][0]["camera"]],
                    frames=[
                        dict(
                            camera=row["camera"],
                            frame=row.get("frame"),
                            time_s=row["time_s"],
                            p90_px=obj["p90_px"],
                            p90_cm=obj["p90_cm"],
                        )
                        for row, obj in evidence
                    ],
                )
            )
    return dict(
        pose_rule="More than half of >=2 measured objects fail here and pass on another exposure.",
        geometry_rule="Fails on >=3 distinct exposures outside pose suspects with >=25 degrees of view separation. Inspect shared alignment before editing geometry.",
        pose_suspects=poses,
        geometry_suspects=geometry,
    )
