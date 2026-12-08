"""Integration checks through the same entry point a new space uses."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

CLI = Path(__file__).resolve().with_name("capture.mjs")


class CaptureTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.project = Path(self.tmp.name) / "project with spaces"
        self.project.mkdir()
        self.media = self.project.parent / "camera originals"
        self.media.mkdir()
        self.still = self.media / "corner.jpg"
        Image.new("RGB", (30, 20)).save(self.still)
        self.cfg = dict(version=1, id="room", mediaRoot="../camera originals", clips=[],
                        photos=[dict(id="corner", file=self.still.name)], floors=[], anchors=[], knownDimensions=[])

    def run_cli(self, *args, ok=True):
        (self.project / "capture.json").write_text(json.dumps(self.cfg))
        p = subprocess.run(["node", CLI, self.project, *args], env={**os.environ, "CAPTURE_PYTHON": sys.executable},
                           text=True, capture_output=True)
        self.assertEqual(p.returncode == 0, ok, p.stdout + p.stderr)
        return p

    def test_unlisted_media_stale_sha_and_missing_exif(self):
        self.cfg["photos"][0]["sha256"] = hashlib.sha256(self.still.read_bytes()).hexdigest()
        self.run_cli("ingest")
        output = self.project / ".capture/ingest.json"
        previous = output.read_bytes()
        doc = json.loads(previous)
        self.assertEqual(doc["missing"]["focal"], ["corner"])
        self.assertEqual(doc["media"][0]["display_size"], [30, 20])
        extra = self.media / "another.jpeg"
        extra.write_bytes(self.still.read_bytes())
        self.assertIn("Unlisted", self.run_cli("ingest", ok=False).stderr)
        extra.unlink()
        self.still.write_bytes(b"changed")
        self.assertIn("SHA-256", self.run_cli("ingest", ok=False).stderr)
        self.assertEqual(output.read_bytes(), previous)

    def test_frames_retry_and_damaged_proxy(self):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                        "testsrc2=size=120x80:rate=8:duration=1", "-c:v", "libx264",
                        "-threads", "1", str(self.media / "turn.mp4")], check=True)
        self.cfg["clips"] = [dict(id="turn", file="turn.mp4")]
        self.run_cli("ingest")
        self.run_cli("frames", "--clip", "turn")
        bundle, = (self.project / ".capture/frames/turn").glob("v1-*")
        rows = json.loads((bundle / "frames.json").read_text())["frames"]
        self.assertEqual([r["time_s"] for r in rows], [i/8 for i in range(8)])
        self.run_cli("frames")
        from inventory import check_exposure
        work = self.project / ".capture"
        clip = json.loads((work/"ingest.json").read_text())["media"][0]
        observation = dict(frame=3,pts=rows[3]["pts"],time_s=rows[3]["time_s"])
        indexes = {}
        self.assertIsNone(check_exposure(observation,clip,work,indexes))
        self.assertIn("indexed PTS",check_exposure(dict(frame=3,pts_s=.5),clip,work,indexes))
        self.assertIn("different exposures",check_exposure({**observation,"pts":rows[4]["pts"]},clip,work,indexes))
        self.assertIn("ordinal",check_exposure({"time_s":.375},clip,work,indexes))
        (bundle / "frames/f000004.jpg").write_bytes(b"damaged")
        self.assertIn("checksum mismatch", self.run_cli("frames", ok=False).stderr)
        self.cfg["clips"][0]["id"] = "new-id"
        self.assertIn("run ingest again", self.run_cli("frames", ok=False).stderr)

    def test_world_alignment_rejects_outlier_and_holds_out_control(self):
        # Scale 2, +90° about Z, offset (3,4,1). One bad fit observation.
        xyz = [[0,0,0],[1,0,0],[0,2,0],[0,0,1],[1,1,1],[0,1,2]]
        self.cfg["floors"] = [dict(id="room", label="Room", media=["corner"])]
        self.cfg["knownDimensions"] = [dict(id="width", between=["left","right"], metres=2, source="tape")]
        for i,(x,y,z) in enumerate(xyz):
            self.cfg["anchors"].append(dict(id=f"p{i}", floor="room", feature=f"unique corner {i}", source="survey",
                role="bearing" if i==0 else "control" if i==5 else "fit",
                observations=[dict(media="corner")], worldXYZm=[3-2*y,4+2*x,1+2*z]))
        source = self.project / "points.json"
        source.write_text(json.dumps(xyz))
        points = [dict(anchor=f"p{i}", xyz=p) for i,p in enumerate(xyz)]
        points[4]["xyz"] = [40,30,20]
        component = dict(id="walk", reconstruction=source.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                         points=points, inlierToleranceM=.01, controlToleranceM=.02,
                         scaleCheck=dict(dimension="width", endpoints=xyz[:2], toleranceM=.01),
                         up=dict(direction=[0,0,1], toleranceDeg=1, source="plumb"))
        world = self.project / "world.json"
        world.write_text(json.dumps(dict(components=[component])))
        self.run_cli("world")
        out = self.project / ".capture/world.json"
        first = json.loads(out.read_text())["components"][0]
        self.assertEqual(first["inliers"], 4)
        self.assertAlmostEqual(first["scale"], 2)
        self.assertFalse(first["points"][4]["within_tolerance"])
        self.cfg["anchors"][5]["worldXYZm"][2] += 1
        self.run_cli("world", ok=False)
        second = json.loads(out.read_text())["components"][0]
        self.assertEqual(first["rotation"], second["rotation"])
        self.assertEqual(first["translation_m"], second["translation_m"])
        self.assertAlmostEqual(second["points"][5]["residual_cm"], 100)
        for i in range(5):
            component["points"][i]["xyz"] = [i+1,0,0]
        world.write_text(json.dumps(dict(components=[component])))
        self.assertIn("non-collinear", self.run_cli("world", ok=False).stderr)

    def test_world_segmented_alignment_and_masked_joins(self):
        # Two segments on one walk with different similarity transforms and a masked join between them.
        xyz = [[0,0,0],[1,0,0],[0,2,0],[0,0,1],[1,1,1],[0,1,2]]
        self.cfg["floors"] = [dict(id="out", label="Out", media=["corner"]), dict(id="in", label="In", media=["corner"])]
        self.cfg["knownDimensions"] = [dict(id="w1", between=["a","b"], metres=2, source="tape"),
                                       dict(id="w2", between=["c","d"], metres=3, source="tape")]
        seg1_pts, seg2_pts = [], []
        for i, (x, y, z) in enumerate(xyz):
            role = "bearing" if i == 0 else "control" if i == 5 else "fit"
            self.cfg["anchors"].append(dict(id=f"s1_{i}", floor="out", feature=f"out {i}", source="survey", role=role,
                observations=[dict(media="corner")], worldXYZm=[1 + 2*x, 2 + 2*y, 3 + 2*z]))
            self.cfg["anchors"].append(dict(id=f"s2_{i}", floor="in", feature=f"in {i}", source="survey", role=role,
                observations=[dict(media="corner")], worldXYZm=[-3*y, 3*x, 3*z]))
            seg1_pts.append(dict(anchor=f"s1_{i}", xyz=[x, y, z]))
            seg2_pts.append(dict(anchor=f"s2_{i}", xyz=[x, y, z]))
        src = self.project / "seg_ref.json"
        src.write_text(json.dumps({"segments": 2}))
        comp = dict(
            id="walk", reconstruction=src.name, sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
            maskedJoins=[dict(frames=[100, 140], reason="Doorway height jump")],
            segments=[
                dict(id="outside", floor="out", frames=[0, 120], reliableFrames=[0, 99],
                     inlierToleranceM=.02, controlToleranceM=.03, points=seg1_pts,
                     up=dict(direction=[0,0,1], toleranceDeg=1, source="plumb"),
                     scaleCheck=dict(dimension="w1", endpoints=xyz[:2], toleranceM=.02)),
                dict(id="inside", floor="in", frames=[121, 300], reliableFrames=[141, 300],
                     inlierToleranceM=.02, controlToleranceM=.03, points=seg2_pts,
                     up=dict(direction=[0,0,1], toleranceDeg=1, source="plumb"),
                     scaleCheck=dict(dimension="w2", endpoints=xyz[:2], toleranceM=.02)),
            ],
        )
        world = self.project / "world.json"
        world.write_text(json.dumps(dict(components=[comp])))
        self.run_cli("world")
        out = json.loads((self.project / ".capture/world.json").read_text())["components"][0]
        self.assertTrue(out["segmented"])
        self.assertEqual(out["verdict"], "pass")
        self.assertEqual(len(out["masked_joins"]), 1)
        self.assertAlmostEqual(out["segments"][0]["scale"], 2.0)
        self.assertAlmostEqual(out["segments"][1]["scale"], 3.0)
        # reliableFrames outside frames must be rejected, and overlapping reliableFrames must be rejected.
        comp["segments"][1]["reliableFrames"] = [90, 300]
        world.write_text(json.dumps(dict(components=[comp])))
        self.assertIn("lie inside frames", self.run_cli("world", ok=False).stderr)
        comp["segments"][1]["frames"] = [80, 300]
        world.write_text(json.dumps(dict(components=[comp])))
        self.assertIn("overlap", self.run_cli("world", ok=False).stderr)

    def test_independent_inventory_reviews_bind_to_current_evidence(self):
        self.cfg["floors"] = [dict(id="room",label="Room",media=["corner"])]
        self.run_cli("ingest")
        base = self.project/"inventory"
        reviewed = [dict(file="corner",sampling="full-resolution photo")]
        item = dict(id="wall",kind="wall",description="studio wall",relative_position="behind desk",
                    size="2 m high",model=dict(status="present",node="wall"),
                    evidence=[dict(clip="corner",frame_region="upper half")],
                    plan_points=[dict(clip="corner",pixels=[[0,18],[20,18]], image_size=[30,20])])
        doc = dict(floor="room",clips_audited=reviewed,items=[item],boundary=[dict(wall="wall",beyond="unfilmed")])
        def put(path, data):
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps(data))
            return hashlib.sha256(path.read_bytes()).hexdigest()
        inputs = {k: put(base/k/"room.json",{**doc,"pass":k,"auditor":k}) for k in ["a","b"]}
        final = {**doc,"pass":"reconciled","auditor":"editor","inputs":inputs}
        sha = put(base/"room.json",final)
        fresh = dict(floor="room",auditor="fresh",inventory_sha256=sha,clips_audited=reviewed,additions=[])
        self.assertIn("Awaiting fresh",self.run_cli("inventory",ok=False).stdout)
        put(base/"reviews/room/c.json",fresh)
        self.run_cli("inventory")
        put(base/"reviews/room/d.json",{**fresh,"auditor":"fourth","additions":["cabinet"]})
        self.assertIn("Reconcile new",self.run_cli("inventory",ok=False).stdout)
        item["size"]="corrected from tape"
        put(base/"room.json",final)
        self.assertIn("Awaiting fresh",self.run_cli("inventory",ok=False).stdout)

    def test_inventory_sightings_vs_measured_contacts_and_extras(self):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                        "testsrc2=size=120x80:rate=8:duration=1", "-c:v", "libx264",
                        "-threads", "1", str(self.media / "walk.mp4")], check=True)
        self.cfg["clips"] = [dict(id="walk", file="walk.mp4")]
        self.cfg["floors"] = [dict(id="room", label="Room", media=["walk", "corner"])]
        self.run_cli("ingest")
        self.run_cli("frames", "--clip", "walk")
        bundle, = (self.project / ".capture/frames/walk").glob("v1-*")
        rows = json.loads((bundle / "frames.json").read_text())["frames"]
        base = self.project / "inventory"
        reviewed = [dict(file="walk", sampling="2 fps + native"), dict(file="corner", sampling="full photo")]
        wall = dict(id="wall", kind="wall", description="north wall", relative_position="ahead", size="3 m",
                    model=dict(status="present", node="wall"),
                    evidence=[dict(clip="walk", time_s=0.25, where="center"), dict(clip="corner", frame=0, time_s=0, where="top")],
                    plan_points=[dict(clip="walk", frame=3, time_s=rows[3]["time_s"], pixels=[[10, 70], [100, 70]], image_size=[120, 80])])
        extra = dict(id="ghost", kind="prop", description="model-only prop", relative_position="floor", size="0.5 m",
                     model=dict(status="extra", node="obj:ghost"), evidence=[], plan_points=[])
        doc = dict(floor="room", clips_audited=reviewed, items=[wall, extra], boundary=[dict(wall="wall", beyond="outside")])
        def put(path, data):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data))
            return hashlib.sha256(path.read_bytes()).hexdigest()
        inputs = {k: put(base / k / "room.json", {**doc, "pass": k, "auditor": k}) for k in ["a", "b"]}
        sha = put(base / "room.json", {**doc, "pass": "merged", "auditor": "editor", "inputs": inputs})
        put(base / "reviews/room/c.json", dict(floor="room", auditor="fresh", inventory_sha256=sha, clips_audited=reviewed, additions=[]))
        self.run_cli("inventory")
        # Measured pixel contact with nominal (wrong) time must fail even when sightings pass.
        wall["plan_points"][0]["time_s"] = 0.5
        put(base / "a/room.json", {**doc, "pass": "a", "auditor": "a"})
        self.assertIn("annotation or coverage issues", self.run_cli("inventory", ok=False).stdout)
        # Open disputes on reconciled doc must keep the gate open.
        wall["plan_points"][0]["time_s"] = rows[3]["time_s"]
        inputs = {k: put(base / k / "room.json", {**doc, "pass": k, "auditor": k}) for k in ["a", "b"]}
        sha = put(base / "room.json", {**doc, "pass": "reconciled", "auditor": "editor", "inputs": inputs,
                                       "disputed_items": [dict(id="wall", status="disputed")]})
        put(base / "reviews/room/c.json", dict(floor="room", auditor="fresh", inventory_sha256=sha, clips_audited=reviewed, additions=[]))
        self.assertIn("Open disputes", self.run_cli("inventory", ok=False).stdout)

    def test_material_held_out_view_passes_and_catches_mismatch(self):
        import numpy as np
        im = np.zeros((20, 30, 3), np.uint8)
        im[:, :, 0] = np.arange(30) * 7 + 20
        im[:, :, 1] = np.arange(20)[:, None] * 6 + 30
        im[:, :, 2] = 90
        Image.fromarray(im).save(self.still)
        second = self.media / "corner_b.jpg"
        Image.fromarray(np.clip(im.astype(np.float32) * 0.85, 0, 255).astype(np.uint8)).save(second)
        self.cfg["photos"].append(dict(id="corner_b", file=second.name))
        self.run_cli("ingest")
        recipe = dict(surface="wall", media="corner", mode="patch", quad_px=[[1, 1], [28, 1], [28, 18], [1, 18]],
                      size_m=[.24, .12], metres_per_pixel=.01, scale_basis="taped sample", delight_strength=0.0,
                      normal_rms=5, roughness_range=[.65, .82],
                      held_out=[dict(id="second", media="corner_b", quad_px=[[1, 1], [28, 1], [28, 18], [1, 18]])])
        p = self.project / "wall-ho.json"
        p.write_text(json.dumps(recipe))
        self.run_cli("materials", "--input", str(p))
        result, = (self.project / ".capture/materials").glob("run-*/material.json")
        report = json.loads(result.read_text())
        self.assertEqual(report["verdict"], "pass")
        self.assertTrue(report["held_out"][0]["within_tolerance"])
        self.assertTrue((result.parent / report["held_out"][0]["compare_file"]).is_file())
        # Same-exposure held-out must be rejected.
        recipe["held_out"][0]["media"] = "corner"
        p.write_text(json.dumps(recipe))
        self.assertIn("different exposure", self.run_cli("materials", "--input", str(p), ok=False).stderr)
        # Inverted surface in held-out view must fail tolerance.
        Image.fromarray(255 - im).save(second)
        self.run_cli("ingest")
        recipe["held_out"][0]["media"] = "corner_b"
        p.write_text(json.dumps(recipe))
        self.assertIn("Held-out material check requires review", self.run_cli("materials", "--input", str(p), ok=False).stderr)

    def test_light_held_out_basis_and_rendered_proof(self):
        import numpy as np
        h, w = 24, 36
        sky = np.full((h, w, 3), 0.05, dtype=np.float32)
        lamp = np.full((h, w, 3), 0.25, dtype=np.float32)
        # True scene uses lamp at 200 W (ref_power_w=100, orig_power_w=50, warm color [1, 0.7, 0.35]).
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "blender/bake"))
        import fit_area_lights
        true_lin = sky + lamp * 2.0 * np.array([1.0, 0.7, 0.35], dtype=np.float32)
        true_srgb = np.rint(fit_area_lights.khronos_pbr_neutral_to_srgb(true_lin) * 255).astype(np.uint8)
        Image.fromarray(true_srgb).save(self.still)
        second = self.media / "cam2.png"
        Image.fromarray(true_srgb).save(second)
        self.cfg["photos"].append(dict(id="cam2", file=second.name))
        self.run_cli("ingest")
        basis_dir = self.project / "basis_room"
        basis_dir.mkdir()
        np.save(basis_dir / "world_sky.npy", sky)
        np.save(basis_dir / "lamp_a.npy", lamp)
        meta = dict(area="room", width=w, height=h, orig_exposure_scale=1.0, base_tm_exp=1.0,
                    basis=[dict(id="lamp_a", kind="lantern", orig_power_w=50.0, ref_power_w=100.0,
                                orig_color=[1.0, 0.7, 0.35], mean_lin=float(lamp.mean()), is_neighbor=False)])
        (basis_dir / "meta.json").write_text(json.dumps(meta))
        rendered_ok = self.project / "rendered_cam2.png"
        Image.fromarray(true_srgb).save(rendered_ok)
        recipe = dict(area="room", basis="basis_room", reference=str(self.still),
                      exposure=dict(media="corner"), observed_sources=dict(lamp_a="overhead bulb"),
                      max_window_w=200, max_lamp_w=400,
                      held_out=[
                          dict(id="ho-basis", basis="basis_room", reference=str(second), exposure=dict(media="cam2")),
                          dict(id="ho-render", rendered="rendered_cam2.png", reference=str(second), exposure=dict(media="cam2")),
                      ])
        lp = self.project / "light.json"
        lp.write_text(json.dumps(recipe))
        self.run_cli("light", "--input", str(lp))
        report_path, = (self.project / ".capture/light/room").glob("run-*/light.json")
        rep = json.loads(report_path.read_text())
        self.assertEqual(rep["verdict"], "pass")
        self.assertEqual(len(rep["held_out"]), 2)
        self.assertTrue(all(h["within_tolerance"] for h in rep["held_out"]))
        # Black rendered proof must fail held-out tolerance.
        Image.fromarray(np.zeros((h, w, 3), np.uint8)).save(rendered_ok)
        self.assertIn("Held-out lighting proof requires review", self.run_cli("light", "--input", str(lp), ok=False).stderr)

    def test_tour_package_and_dry_run_standalone(self):
        # Build a minimal valid GLB v2 binary.
        gltf_json = json.dumps({"asset": {"version": "2.0"}}).encode()
        gltf_json += b" " * ((4 - len(gltf_json) % 4) % 4)
        total_len = 12 + 8 + len(gltf_json)
        glb = b"glTF" + (2).to_bytes(4, "little") + total_len.to_bytes(4, "little") + \
              len(gltf_json).to_bytes(4, "little") + b"JSON" + gltf_json
        dist = self.project / "dist"
        (dist / "models").mkdir(parents=True)
        (dist / "index.html").write_text("<!doctype html><title>Room</title>")
        model_path = dist / "models/room.glb"
        model_path.write_bytes(glb)
        model_sha = hashlib.sha256(glb).hexdigest()
        tracks_doc = dict(sha256=model_sha, tracks=[
            dict(id="overview", section="room", label="Room overview", kind="path",
                 points=[[0, 1.6, 2], [1, 1.6, 2]], look=dict(mode="target", target=[0, 1.2, 0]),
                 yawLimit=60, pitchLimit=30, fov=[35, 70], driftSpeed=0.2, start=0.5),
            dict(id="inside-box", section="special", label="Inside mechanism", kind="loop",
                 points=[[0, 1, 0], [1, 1, 0], [0, 1, 1]], look=dict(mode="along"),
                 yawLimit=45, pitchLimit=25, fov=[40, 75], driftSpeed=0.1, start=0.0),
        ])
        (dist / "models/room.tracks.json").write_text(json.dumps(tracks_doc))
        content = dict(
            tracks=dict(
                overview=dict(partIds=["wall"], en=dict(title="Overview", text="The main room wall.")),
                **{"inside-box": dict(partIds=["wall"], en=dict(title="Inside", text="Visitors cannot enter this cavity."))},
            ),
            parts=dict(wall=dict(confidence="measured", source="tape")),
        )
        (self.project / "content.json").write_text(json.dumps(content))
        (self.project / "tour.json").write_text(json.dumps(dict(
            model="dist/models/room.glb", tracks="dist/models/room.tracks.json", content="content.json", languages=["en"])))
        (self.project / "budget.json").write_text(json.dumps(dict(limits=dict(sessionTotalMB=5))))
        (self.project / "delivery.json").write_text(json.dumps(dict(
            dist="dist", model="models/room.glb", tracksFile="models/room.tracks.json", budget="budget.json")))
        self.run_cli("tour")
        self.run_cli("package")
        # Dry-run executes ingest, frames, tour, package and records Stage 10 judgment items cleanly.
        self.run_cli("run", ok=False)
        dry_md, = (self.project / ".capture/dry-run").glob("run-*/report.md")
        self.assertIn("Stage 10 — Judgment register", dry_md.read_text())
        chk = self.run_cli("checklist")
        self.assertIn("## Needs your call", chk.stdout)
        self.assertIn("Quick Check (phone)", chk.stdout)
        self.assertNotIn(str(self.project), chk.stdout)
        # Corrupting tracks.json SHA must fail both tour and package.
        tracks_doc["sha256"] = "0" * 64
        (dist / "models/room.tracks.json").write_text(json.dumps(tracks_doc))
        self.run_cli("tour", ok=False)
        self.run_cli("package", ok=False)

    def test_sheets_contact_sheets_native_grids_and_exif_photo(self):
        subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                        "testsrc2=size=120x80:rate=8:duration=1", "-c:v", "libx264",
                        "-threads", "1", str(self.media / "turn.mp4")], check=True)
        # Save a JPEG with EXIF Orientation=6 (90° CW -> displayed 20x30 portrait).
        portrait = self.media / "portrait.jpg"
        im = Image.new("RGB", (30, 20), (40, 80, 120))
        exif = im.getexif()
        exif[274] = 6
        im.save(portrait, exif=exif)
        self.cfg["clips"] = [dict(id="turn", file="turn.mp4")]
        self.cfg["photos"].append(dict(id="portrait", file="portrait.jpg"))
        self.run_cli("ingest")
        self.run_cli("frames", "--clip", "turn")
        self.run_cli("sheets", "--clip", "turn", "--photo", "portrait", "--fps", "2", "--grid-window", "0.5",
                     "--cols", "2", "--rows", "2", "--tile-width", "120", "--grid-step", "40", "--minor-grid", "20")
        clip_manifest, = (self.project / ".capture/sheets/turn").glob("v1-fps2-*/sheets.json")
        cm = json.loads(clip_manifest.read_text())
        self.assertEqual(cm["total_clip_frames"], 8)
        self.assertGreaterEqual(cm["sheet_tiles"], 2)
        self.assertEqual(cm["grid_count"], 2)
        self.assertTrue((clip_manifest.parent / cm["sheets"][0]["file"]).is_file())
        self.assertTrue((clip_manifest.parent / cm["grids"][0]["file"]).is_file())
        photo_manifest, = (self.project / ".capture/sheets/portrait").glob("v1-*/sheets.json")
        pm = json.loads(photo_manifest.read_text())
        self.assertEqual(pm["native_size"], [20, 30])
        self.assertTrue((photo_manifest.parent / pm["grids"][0]["file"]).is_file())
        # Exhaustive every-frame mode (Pass C/D).
        self.run_cli("sheets", "--clip", "turn", "--every-frame", "--no-grids", "--cols", "4", "--rows", "2", "--tile-width", "120")
        all_manifest, = (self.project / ".capture/sheets/turn").glob("v1-all-*/sheets.json")
        am = json.loads(all_manifest.read_text())
        self.assertEqual(am["sheet_tiles"], 8)
        self.assertEqual(am["grid_count"], 0)

    def test_geometry_wall_and_opening_fit_synthetic(self):
        import cv2
        import numpy as np
        rng = np.random.default_rng(7)
        # Synthesize a 4.0 m x 3.0 m room (x in [0,4], y in [0,3], z in [0.4, 2.5]) + cabinet front at y=0.35.
        def wall_pts(p0, p1, n, n_dir):
            t = rng.uniform(0.0, 1.0, n)
            z = rng.uniform(0.45, 2.45, n)
            xy = p0[None, :] + t[:, None] * (p1 - p0)[None, :] + rng.normal(0, 0.015, (n, 1)) * n_dir[None, :]
            return np.column_stack([xy, z])
        cloud = np.vstack([
            wall_pts(np.array([0.0, 0.0]), np.array([4.0, 0.0]), 2400, np.array([0.0, 1.0])),
            wall_pts(np.array([4.0, 0.0]), np.array([4.0, 3.0]), 1800, np.array([-1.0, 0.0])),
            wall_pts(np.array([4.0, 3.0]), np.array([0.0, 3.0]), 2400, np.array([0.0, -1.0])),
            wall_pts(np.array([0.0, 3.0]), np.array([0.0, 0.0]), 1800, np.array([1.0, 0.0])),
            wall_pts(np.array([0.8, 0.35]), np.array([2.6, 0.35]), 1100, np.array([0.0, 1.0])),
        ])
        cloud_path = self.project / "cloud.npy"
        np.save(cloud_path, cloud)
        # Camera at (2.0, 1.5, 1.5) looking +Y (towards north wall y=3.0) with known pinhole intrinsics.
        K = np.array([[800.0, 0.0, 640.0], [0.0, 800.0, 360.0], [0.0, 0.0, 1.0]])
        dist = np.zeros(5)
        # Camera axes: +X right = world +X, +Y down = world -Z, +Z forward = world +Y
        R = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        pos = np.array([2.0, 1.5, 1.5])
        rvec, _ = cv2.Rodrigues(R)
        tvec = (-R @ pos).reshape(3)
        # Project a 0.90 m wide door on the north wall (x in [1.55, 2.45], y=3.0, z=0.0)
        door_3d = np.array([[1.55, 3.0, 0.0], [2.45, 3.0, 0.0]], dtype=np.float64)
        door_px = cv2.projectPoints(door_3d, rvec, tvec, K, dist)[0].reshape(-1, 2).tolist()
        # Project a 0.80 m wide window on the north wall (x in [0.50, 1.30], y=3.0, z=1.4)
        win_3d = np.array([[0.50, 3.0, 1.4], [1.30, 3.0, 1.4]], dtype=np.float64)
        win_px = cv2.projectPoints(win_3d, rvec, tvec, K, dist)[0].reshape(-1, 2).tolist()
        cams = [dict(clip="walk", frame=i, reliable=True, registered=True, aligned=True,
                     pos=[1.2 + 0.08 * i, 1.5, 1.5], width=1280, height=720,
                     K=K.tolist(), distCoeffs=dist.tolist(),
                     rvec=rvec.ravel().tolist(), tvec=tvec.tolist()) for i in range(20)]
        cams[10]["pos"] = pos.tolist()
        (self.project / "cameras.json").write_text(json.dumps(dict(frames=cams)))
        inv = dict(floor="room", pass_="reconciled", items=[
            dict(id="north-door", kind="door", plan_points=[dict(clip="walk", frame=10, pixels=door_px, image_size=[1280, 720])]),
            dict(id="north-win", kind="window", plan_points=[dict(clip="walk", frame=10, pixels=win_px, image_size=[1280, 720])]),
        ])
        (self.project / "inv.json").write_text(json.dumps(inv))
        fit_cfg = dict(floors=dict(room=dict(
            z_floor_m=0.0, height_band_m=[0.4, 2.5],
            tracks=[dict(clip="walk", points="cloud.npy", cameras="cameras.json")],
            inventory="inv.json",
        )))
        (self.project / "fit.json").write_text(json.dumps(fit_cfg))
        self.cfg["floors"] = [dict(id="room", label="Room", media=["corner"])]
        self.run_cli("geometry", "--floor", "room")
        plan_path, = (self.project / ".capture/geometry/room").glob("run-*/plan.json")
        self.assertTrue((plan_path.parent / "plan.png").is_file())
        rep = json.loads(plan_path.read_text())
        self.assertEqual(rep["verdict"], "pass")
        self.assertEqual(rep["summary"]["boundary_walls"], 4)
        self.assertEqual(rep["summary"]["cabinet_fronts"], 1)
        self.assertEqual(rep["summary"]["corners"], 4)
        self.assertEqual(rep["summary"]["openings_placed"], 2)
        self.assertLess(rep["summary"]["median_wall_rms_cm"], 3.0)
        by_op = {o["id"]: o for o in rep["openings"]}
        self.assertAlmostEqual(by_op["north-door"]["width_m"], 0.90, delta=0.05)
        self.assertEqual(by_op["north-door"]["width_status"], "measured_span")
        self.assertAlmostEqual(by_op["north-win"]["width_m"], 0.80, delta=0.05)
        self.assertAlmostEqual(by_op["north-win"]["z_range_m"][0], 1.40, delta=0.08)
        # A narrow door pixel span (<0.70 m) must be flagged explicitly instead of assumed full width.
        narrow_3d = np.array([[1.75, 3.0, 0.0], [2.25, 3.0, 0.0]], dtype=np.float64)
        narrow_px = cv2.projectPoints(narrow_3d, rvec, tvec, K, dist)[0].reshape(-1, 2).tolist()
        inv["items"][0]["plan_points"][0]["pixels"] = narrow_px
        (self.project / "inv.json").write_text(json.dumps(inv))
        self.run_cli("geometry", "--floor", "room")
        latest_plan = sorted((self.project / ".capture/geometry/room").glob("run-*/plan.json"), key=lambda p: p.stat().st_mtime_ns)[-1]
        rep2 = json.loads(latest_plan.read_text())
        self.assertEqual({o["id"]: o for o in rep2["openings"]}["north-door"]["width_status"],
                         "narrow_span_check_partial_leaf_or_occlusion")

    def test_geometry_adapter_publishes_only_exact_model_results(self):
        (self.project/"scene.glb").write_bytes(b"fixture model identity")
        (self.project/"source.glb").write_bytes(b"fixture source identity")
        (self.project/"geometry.json").write_text(json.dumps(dict(adapter="inspect.mjs",model="scene.glb",sourceModel="source.glb")))
        adapter = self.project/"inspect.mjs"
        adapter.write_text("export async function inspect(r) { return {model_sha256:r.modelSHA,samples:3,verdict:'pass'} }")
        self.run_cli("placement")
        result, = (self.project/".capture/placement/scene").glob("run-*/gate.json")
        self.assertEqual(json.loads(result.read_text())["model_sha256"],hashlib.sha256(b"fixture model identity").hexdigest())
        adapter.write_text("export async function inspect(r) { return {model_sha256:r.modelSHA,samples:0,verdict:'pass'} }")
        self.assertIn("invalid verdict", self.run_cli("placement",ok=False).stderr)
        self.assertEqual(len(list(result.parent.parent.glob("run-*/gate.json"))),1)

    def test_photo_material_and_repeat(self):
        import numpy as np
        from materials import tile_edges
        im = np.zeros((20,30,3), np.uint8)
        im[:,:,0] = np.arange(30)*8
        im[:,:,1] = np.arange(20)[:,None]*7
        Image.fromarray(im).save(self.still)
        self.run_cli("ingest")
        recipe = dict(surface="wall",media="corner",mode="tile",quad_px=[[1,1],[28,1],[28,18],[1,18]],
                      size_m=[.24,.12],metres_per_pixel=.01,scale_basis="taped sample",delight_strength=.4,
                      normal_rms=5,roughness_range=[.65,.82])
        p = self.project/"wall.json"
        p.write_text(json.dumps(recipe))
        self.run_cli("materials","--input",str(p))
        result, = (self.project/".capture/materials").glob("run-*/material.json")
        report = json.loads(result.read_text())
        self.assertEqual(report["output_size"],[24,12])
        self.assertEqual(set(report["map_sha256"]),{"albedo","normal","orm"})
        a = im.astype(np.float32)
        tiled = tile_edges(a)
        np.testing.assert_array_equal(tiled[8:12,10:20],a[8:12,10:20])
        self.assertLessEqual(np.max(np.abs(tiled[:,0]-tiled[:,-1])),8)
        self.assertLessEqual(np.max(np.abs(tiled[0]-tiled[-1])),7)

    def test_world_structural_planes_rings_and_uncertified_guard(self):
        import math
        import numpy as np
        recon = self.project / "structural.bin"
        recon.write_bytes(b"structural reconstruction fixture")
        sha = hashlib.sha256(b"structural reconstruction fixture").hexdigest()
        # Ground-truth world -> SfM inverse transform (scale=0.85, rotated 35 deg yaw + 4 deg pitch, shifted)
        yaw, pitch = math.radians(35.0), math.radians(4.0)
        Rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        Rx = np.array([[1, 0, 0], [0, math.cos(pitch), -math.sin(pitch)], [0, math.sin(pitch), math.cos(pitch)]])
        R_true = Rz @ Rx
        s_true = 1.25
        t_true = np.array([1.2, -0.7, 0.3])
        def to_sfm(pts_w):
            return ((np.asarray(pts_w, dtype=float) - t_true) / s_true) @ R_true

        ang = np.linspace(0, 2 * math.pi, 24, endpoint=False)
        C = np.array([0.5, -1.5, 1.0])
        ring_w = np.c_[C[0] + 1.35 * np.cos(ang), C[1] + 1.35 * np.sin(ang), np.full_like(ang, 1.0)]
        west_w = np.array([[-5.0, y, z] for y in np.linspace(-3, 3, 6) for z in (0.5, 1.8)])
        north_w = np.array([[x, 4.0, z] for x in np.linspace(-4, 2, 6) for z in (0.5, 1.8)])
        floor_w = np.array([[x, y, 0.0] for x in (-3, -1, 1, 3) for y in (-3, -1, 1)])
        up_sfm = (R_true.T @ np.array([0.0, 0.0, 1.0])).tolist()

        self.cfg["floors"] = [dict(id="upper", label="Upper", media=["corner"]), dict(id="lower", label="Lower", media=["corner"])]
        self.cfg["anchors"] = [dict(id="bed-center", floor="upper", feature="bed center", source="survey",
                                    role="fit", observations=[dict(media="corner")], worldXYZm=C.tolist())]
        self.cfg["knownDimensions"] = [dict(id="bed-radius", between=["center", "rim"], metres=1.35, source="taped")]
        world_in = dict(components=[
            dict(
                id="clipA-structural", clip="clipA", reconstruction="structural.bin", sha256=sha,
                inlierToleranceM=0.05, controlToleranceM=0.05,
                up=dict(direction=up_sfm, source="floor plane", toleranceDeg=1.0),
                scaleCheck=dict(dimension="bed-radius", endpoints=[to_sfm(C).tolist(), to_sfm(ring_w[0]).tolist()], toleranceM=0.03),
                points=[dict(anchor="bed-center", xyz=to_sfm(C).tolist())],
                rings=[
                    dict(id="bed-rim", role="fit", center=C.tolist(), radiusM=1.35, toleranceM=0.05, samples=to_sfm(ring_w[:18]).tolist()),
                    dict(id="ctrl-bed-rim", role="control", center=C.tolist(), radiusM=1.35, toleranceM=0.05, samples=to_sfm(ring_w[18:]).tolist()),
                ],
                planes=[
                    dict(id="west-wall", role="fit", normal=[1, 0, 0], offsetM=-5.0, toleranceM=0.05, samples=to_sfm(west_w[:9]).tolist()),
                    dict(id="ctrl-west", role="control", normal=[1, 0, 0], offsetM=-5.0, toleranceM=0.05, samples=to_sfm(west_w[9:]).tolist()),
                    dict(id="north-wall", role="fit", normal=[0, -1, 0], offsetM=-4.0, toleranceM=0.05, samples=to_sfm(north_w[:9]).tolist()),
                    dict(id="floor", role="fit", normal=[0, 0, 1], offsetM=0.0, toleranceM=0.05, samples=to_sfm(floor_w[:8]).tolist()),
                    dict(id="ctrl-floor", role="control", normal=[0, 0, 1], offsetM=0.0, toleranceM=0.05, samples=to_sfm(floor_w[8:]).tolist()),
                ],
            ),
            dict(
                id="clipB-seg", clip="clipB", reconstruction="structural.bin", sha256=sha,
                segments=[
                    dict(id="good-seg", floor="upper", frames=[0, 100], reliableFrames=[10, 90],
                         inlierToleranceM=0.05, controlToleranceM=0.05,
                         up=dict(direction=up_sfm, source="floor", toleranceDeg=1.0),
                         scaleCheck=dict(dimension="bed-radius", endpoints=[to_sfm(C).tolist(), to_sfm(ring_w[0]).tolist()], toleranceM=0.03),
                         points=[dict(anchor="bed-center", xyz=to_sfm(C).tolist())],
                         rings=[dict(id="r1", role="fit", center=C.tolist(), radiusM=1.35, toleranceM=0.05, samples=to_sfm(ring_w[:12]).tolist()),
                                dict(id="rc", role="control", center=C.tolist(), radiusM=1.35, toleranceM=0.05, samples=to_sfm(ring_w[12:18]).tolist())],
                         planes=[dict(id="w1", role="fit", normal=[1, 0, 0], offsetM=-5.0, toleranceM=0.05, samples=to_sfm(west_w[:8]).tolist())]),
                    dict(id="bad-seg", floor="lower", frames=[101, 250], status="uncertified",
                         reason="Withheld check failed across segment"),
                ],
            ),
        ])
        (self.project / "world.json").write_text(json.dumps(world_in))
        self.run_cli("world")
        out = json.loads((self.project / ".capture/world.json").read_text())
        c0, c1 = out["components"]
        self.assertEqual(c0["verdict"], "pass")
        self.assertAlmostEqual(c0["scale"], s_true, delta=0.01)
        self.assertLess(c0["gravity_error_deg"], 0.2)
        self.assertEqual(c1["verdict"], "pass")
        self.assertEqual(c1["uncertified_segments"], ["bad-seg"])
        self.assertTrue(c1["segments"][1]["metric_use_blocked"])
        # Verify metric guard blocks uncertified frames while allowing certified ones
        from world import check_metric_certified
        check_metric_certified(self.project / ".capture", "clipB", frames_used=[20, 50, 80])
        with self.assertRaises(ValueError):
            check_metric_certified(self.project / ".capture", "clipB", frames_used=[120, 150])
        with self.assertRaises(ValueError):
            check_metric_certified(self.project / ".capture", "clipB", floor_id="lower")

    def test_wall_texture_projection_and_occluder_rejection(self):
        import cv2
        import numpy as np
        # Planar wall along y = 0, x in [0, 4.0], z in [0, 2.0], inward normal = [0, +1, 0] (viewer stands at y > 0)
        # Looking at wall from y > 0 toward y = 0: left = x=4.0, right = x=0.0!
        w_tex, h_tex = 400, 200
        tex = np.zeros((h_tex, w_tex, 3), dtype=np.uint8)
        for y in range(h_tex):
            for x in range(w_tex):
                chk = ((x // 25) + (y // 25)) % 2
                tex[y, x] = (210, 170, 95) if chk else (65, 95, 130)
        tex[60:140, 140:260] = (180, 75, 55)
        frames_dir = self.project / "kfs"
        frames_dir.mkdir()
        K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.zeros(5, dtype=np.float64)
        cam_positions = [
            (10, [1.2, 3.2, 1.0]),
            (20, [2.0, 3.0, 1.0]),
            (30, [2.8, 3.2, 1.0]),
            (40, [1.6, 2.8, 1.05]),
            (50, [2.4, 2.9, 0.95]),
        ]
        kfs = []
        target = np.array([2.0, 0.0, 1.0], dtype=np.float64)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        # Precompute pixel rays for rendering synthetic wall views cleanly
        yy, xx = np.meshgrid(np.arange(480, dtype=np.float64), np.arange(640, dtype=np.float64), indexing="ij")
        rays_c = np.stack([(xx - 320.0) / 500.0, (yy - 240.0) / 500.0, np.ones_like(xx)], axis=-1)
        for idx, (fn, pos_l) in enumerate(cam_positions):
            pos = np.array(pos_l, dtype=np.float64)
            z_cam = (target - pos); z_cam /= np.linalg.norm(z_cam)
            x_cam = np.cross(z_cam, up); x_cam /= np.linalg.norm(x_cam)
            y_cam = np.cross(z_cam, x_cam)
            R = np.vstack([x_cam, y_cam, z_cam])
            rvec, _ = cv2.Rodrigues(R)
            tvec = (-R @ pos).reshape(3)
            rays_w = rays_c @ R
            # Intersect y = 0 plane: pos[1] + t * rays_w[..., 1] = 0
            t_hit = -pos[1] / np.where(np.abs(rays_w[..., 1]) > 1e-6, rays_w[..., 1], 1e-6)
            hit_x = pos[0] + t_hit * rays_w[..., 0]
            hit_z = pos[2] + t_hit * rays_w[..., 2]
            ok = (t_hit > 0.2) & (hit_x >= 0.0) & (hit_x <= 4.0) & (hit_z >= 0.0) & (hit_z <= 2.0)
            img = np.full((480, 640, 3), 30, dtype=np.uint8)
            # Atlas left-to-right runs x=4 -> x=0 (u_tex = (4 - x)/4 * w_tex), top-to-bottom z=2 -> z=0
            tx = np.clip(((4.0 - hit_x[ok]) / 4.0 * w_tex).astype(int), 0, w_tex - 1)
            tz = np.clip(((2.0 - hit_z[ok]) / 2.0 * h_tex).astype(int), 0, h_tex - 1)
            img[ok] = tex[tz, tx]
            # Paste a bright magenta foreground occluder onto ONE view (frame 30) to verify median rejection!
            if fn == 30:
                img[180:300, 260:380] = (255, 0, 255)
            fname = f"f{fn:06d}.png"
            Image.fromarray(img).save(frames_dir / fname)
            kfs.append(dict(
                clip="walk", frame=fn, pts=fn * 10, time_s=fn / 30.0, name=fname,
                width=640, height=480, sharpness=45.0, reliable=True,
                K=K.tolist(), distCoeffs=dist.tolist(),
                rvec=rvec.ravel().tolist(), tvec=tvec.tolist(), pos=pos.tolist(),
            ))
        (self.project / "keyframes.json").write_text(json.dumps(dict(frames=kfs)))
        proj_cfg = dict(floors=dict(room=dict(
            pixels_per_metre=100, max_atlas_edge=512, delight_strength=0.0, mask_people=False, max_views_per_wall=5,
            tracks=[dict(clip="walk", keyframes="keyframes.json", frames_dir="kfs")],
            walls=[dict(id="south-wall", endpoints_xy=[[0.0, 0.0], [4.0, 0.0]], inward_normal=[0.0, 1.0], z_range_m=[0.0, 2.0])],
        )))
        (self.project / "project.json").write_text(json.dumps(proj_cfg))
        self.cfg["floors"] = [dict(id="room", label="Room", media=["corner"])]
        self.run_cli("project", "--floor", "room")
        rep_path, = (self.project / ".capture/project/room").glob("run-*/projection.json")
        rep = json.loads(rep_path.read_text())
        self.assertEqual(rep["verdict"], "pass")
        wrep = rep["walls"][0]
        self.assertEqual(wrep["verdict"], "pass")
        self.assertGreater(wrep["coverage_pct"], 90.0)
        self.assertTrue(wrep["held_out"]["within_tolerance"])
        self.assertGreater(wrep["held_out"]["luminance_corr"], 0.90)
        self.assertLess(wrep["held_out"]["mean_abs_rgb_01"], 0.05)
        wdir = rep_path.parent / "south-wall"
        for fn in ("observed.png", "albedo.png", "coverage.png", "views.png", "heldout-compare.png"):
            self.assertTrue((wdir / fn).is_file())
        # Verify the magenta occluder from frame 30 was cleanly rejected in the center box!
        obs = np.asarray(Image.open(wdir / "observed.png"))[:, :, :3].astype(float)
        center_err = float(np.mean(np.abs(obs[70:130, 150:250] - np.array([180.0, 75.0, 55.0]))))
        self.assertLess(center_err, 12.0)
        # Verify optional prop-exclusion boxes cleanly mask coverage.png to 0 inside the excluded rectangle.
        proj_cfg["floors"]["room"]["walls"][0]["exclude_boxes_m"] = [[1.5, 2.5, 0.5, 1.5]]
        (self.project / "project.json").write_text(json.dumps(proj_cfg))
        self.run_cli("project", "--floor", "room")
        rep2_path = sorted((self.project / ".capture/project/room").glob("run-*/projection.json"), key=lambda p: p.stat().st_mtime_ns)[-1]
        rep2 = json.loads(rep2_path.read_text())
        self.assertGreater(rep2["walls"][0]["prop_excluded_texels"], 9000)
        cov2 = np.asarray(Image.open(rep2_path.parent / "south-wall/coverage.png"))
        self.assertEqual(int(cov2[70:130, 165:235].max()), 0)

    def test_room_bake_dry_run_early_stop_and_stubbed_verify(self):
        import struct
        import numpy as np
        # Build a tiny valid GLB v2 with part:room-wall carrying TEXCOORD_0, TEXCOORD_1, TEXCOORD_2 + extras.
        def make_glb(path, with_uv1=True):
            uv0 = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32).tobytes()
            uv1 = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]], dtype=np.float32).tobytes()
            uv2 = np.array([[0, 0], [2, 0], [0, 2]], dtype=np.float32).tobytes()
            bin_blob = uv0 + uv1 + uv2
            while len(bin_blob) % 4:
                bin_blob += b"\x00"
            attrs = {"TEXCOORD_0": 0, "TEXCOORD_2": 2}
            if with_uv1:
                attrs["TEXCOORD_1"] = 1
            gltf = {
                "asset": {"version": "2.0"},
                "buffers": [{"byteLength": len(bin_blob)}],
                "bufferViews": [
                    {"buffer": 0, "byteOffset": 0, "byteLength": len(uv0)},
                    {"buffer": 0, "byteOffset": len(uv0), "byteLength": len(uv1)},
                    {"buffer": 0, "byteOffset": len(uv0) + len(uv1), "byteLength": len(uv2)},
                ],
                "accessors": [
                    {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC2", "min": [0, 0], "max": [1, 1]},
                    {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2", "min": [0.1, 0.1], "max": [0.9, 0.9]},
                    {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC2", "min": [0, 0], "max": [2, 2]},
                ],
                "meshes": [{"primitives": [{"attributes": attrs}]}],
                "nodes": [
                    {"name": "part:room-wall", "mesh": 0, "extras": {"nl": "muur", "dims": "4x2 m"}},
                    {"name": "anchor:room", "translation": [0, 1.5, 0]},
                ],
            }
            js = json.dumps(gltf).encode("utf-8")
            while len(js) % 4:
                js += b" "
            total = 12 + 8 + len(js) + 8 + len(bin_blob)
            path.write_bytes(
                struct.pack("<4sII", b"glTF", 2, total)
                + struct.pack("<II", len(js), 0x4E4F534A) + js
                + struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
            )

        src_glb = self.project / "room.glb"
        make_glb(src_glb, with_uv1=False)
        areas_json = self.project / "areas.json"
        areas_json.write_text(json.dumps({
            "lighting_preset_file": "lighting.json",
            "default_preset": "overcast",
            "areas": {
                "studio": {
                    "label": "Studio",
                    "static_objects": [{"name": "part:room-wall", "uv_weight": 1.0}],
                    "window_portals": [{"id": "win_n"}],
                    "interior_lamps": [{"id": "lamp_1"}],
                    "probe_volume": {"bounds_min": [-2, -2, 0], "bounds_max": [2, 2, 2.5], "resolution": [2, 2, 2]},
                }
            },
        }))
        # Stub the GPU queue (gpuQueue) and Blender executables so we test exact ticket wrapping, early-stop, and verify_bake on CPU!
        ticket_log = self.project / "gpu_tickets.log"
        fake_gpu = self.project / "fake_gpu.py"
        fake_gpu.write_text(
            "import json, subprocess, sys\n"
            "args = sys.argv[1:]\n"
            f"open({str(ticket_log)!r}, 'a').write(json.dumps(args) + '\\n')\n"
            "assert '--kind' not in args and 'parallel' not in args, 'bake must never use parallel lane'\n"
            "sep = args.index('--')\n"
            "sys.exit(subprocess.run(args[sep+1:]).returncode)\n"
        )
        fake_blender = self.project / "fake_blender.py"
        baked_src_glb = self.project / "baked_room.glb"
        make_glb(baked_src_glb, with_uv1=True)
        fake_blender.write_text(
            f"#!{sys.executable}\n"
            "import json, shutil, sys\n"
            "from pathlib import Path\n"
            "argv = sys.argv[sys.argv.index('--') + 1:]\n"
            "out = Path(argv[argv.index('--out') + 1])\n"
            "out.mkdir(parents=True, exist_ok=True)\n"
            "if '--only-probes' in argv:\n"
            "    sh = [[1.5, 1.5, 1.5]] + [[0.0, 0.0, 0.0]] * 8\n"
            "    probes = {'resolution': [2, 2, 2], 'probe_count': 8, 'average_sh': sh, 'probes': [sh] * 8}\n"
            "    (out / 'probes.json').write_text(json.dumps(probes))\n"
            "    m = json.loads((out / 'manifest.json').read_text())\n"
            "    m['probes'] = {'url': 'bake/studio/probes.json', 'probe_count': 8, 'resolution': [2, 2, 2]}\n"
            "    (out / 'manifest.json').write_text(json.dumps(m))\n"
            "else:\n"
            f"    shutil.copyfile({str(baked_src_glb)!r}, out / 'room-studio.glb')\n"
            "    (out / 'lightmap_1k.ktx2').write_bytes(b'KTX2-1K-STUB' * 20)\n"
            "    (out / 'lightmap_2k.ktx2').write_bytes(b'KTX2-2K-STUB' * 40)\n"
            "    m = {\n"
            "        'area': 'studio', 'static_objects': ['part:room-wall'],\n"
            "        'glb': {'url': 'bake/studio/room-studio.glb'},\n"
            "        'lightmap': {'hdr_scale': 1.5, 'threejs_lightMapIntensity': 4.712, 'phone_1k': {'bytes': 240}, 'desktop_2k': {'bytes': 480}},\n"
            "        'probes': None,\n"
            "    }\n"
            "    (out / 'manifest.json').write_text(json.dumps(m))\n"
        )
        fake_blender.chmod(0o755)
        # 1. --dry-run produces exact queued commands with 0 GPU tickets submitted
        bake_cfg = {
            "model": "room.glb",
            "areasConfig": "areas.json",
            "projectRoot": ".",
            "gpuQueue": "fake_gpu.py",
            "blender": str(fake_blender),
            "who": "test-baker",
            "maxTicketMinutes": 15,
            "areas": {"studio": {"phoneBudgetKB": 1200, "skipBasisu": True}},
        }
        (self.project / "bake.json").write_text(json.dumps(bake_cfg))
        self.run_cli("bake", "--area", "studio", "--dry-run")
        dry_path, = (self.project / ".capture/bake/studio").glob("run-*/bake.json")
        dry = json.loads(dry_path.read_text())
        self.assertEqual(dry["verdict"], "dry-run")
        self.assertEqual(dry["gpu_tickets_submitted"], 0)
        self.assertFalse(ticket_log.exists())
        # 2. Full stubbed run executes separate bake + probes queue tickets and passes verify_bake.py
        self.run_cli("bake", "--area", "studio", "--steps", "plan,bake,probes,verify")
        run_path = sorted((self.project / ".capture/bake/studio").glob("run-*/bake.json"), key=lambda p: p.stat().st_mtime_ns)[-1]
        rep = json.loads(run_path.read_text())
        self.assertEqual(rep["verdict"], "pass")
        self.assertEqual(rep["gpu_tickets_submitted"], 2)
        self.assertEqual(rep["verify"]["verdict"], "pass")
        self.assertEqual(rep["verify"]["uv2_checked"], 1)
        logged = [json.loads(line) for line in ticket_log.read_text().splitlines()]
        self.assertEqual(len(logged), 2)
        self.assertIn("--skip-probes", logged[0])
        self.assertIn("--only-probes", logged[1])
        # 3. Early-stop gate: if fitRecipe fails held-out lighting check, ZERO GPU tickets are submitted!
        ticket_log.unlink()
        bad_light = self.project / "bad-light.json"
        bad_light.write_text(json.dumps({"area": "studio", "basis": "missing_basis"}))
        bake_cfg["areas"]["studio"]["fitRecipe"] = "bad-light.json"
        (self.project / "bake.json").write_text(json.dumps(bake_cfg))
        self.run_cli("bake", "--area", "studio", "--steps", "plan,fit,bake,probes,verify", ok=False)
        fail_path = sorted((self.project / ".capture/bake/studio").glob("run-*/bake.json"), key=lambda p: p.stat().st_mtime_ns)[-1]
        frep = json.loads(fail_path.read_text())
        self.assertEqual(frep["verdict"], "review")
        self.assertEqual(frep["early_stop"], "held_out_light_failed")
        self.assertEqual(frep["gpu_tickets_submitted"], 0)
        self.assertFalse(ticket_log.exists())

    def test_reprojection_floor_bands_and_crossover(self):
        from reprojection_floor import crossover_distance_m, summarize_by_band, evaluate_reprojection_report
        # Optical crossover for f_1080=835.56 px at 10 cm / 12 px is 6.96 m
        self.assertAlmostEqual(crossover_distance_m(835.56, 10.0, 12.0), 6.963, places=2)
        rows = [
            {"d": 1.0, "cm": 4.0, "px": 33.4},
            {"d": 1.2, "cm": 5.0, "px": 34.8},
            {"d": 2.2, "cm": 5.0, "px": 19.0},
            {"d": 4.5, "cm": 6.0, "px": 11.1},
            {"d": 7.5, "cm": 7.0, "px": 7.8},
        ]
        summary = summarize_by_band(rows, cm_limit=10.0, px_limit=12.0)
        self.assertEqual(summary["< 1.5 m"]["n"], 2)
        self.assertEqual(summary["< 1.5 m"]["pct_le_cm"], 100.0)
        self.assertEqual(summary["< 1.5 m"]["pct_le_px"], 0.0)
        self.assertEqual(summary["3-6 m"]["pct_le_px"], 100.0)
        self.assertEqual(summary["> 6 m"]["pct_le_px"], 100.0)

        # Synthetic 4K report check: 12 px @ 1080p == 24 px @ 4K
        rep_path = self.project / "synth_report.json"
        kf_path = self.project / "synth_keys.json"
        kf_path.write_text(json.dumps({
            "frames": [{"frame": 1, "width": 3840, "height": 2160, "params": [1671.12, 1920.0, 1080.0, 0.0, 0.0]}]
        }))
        rep_path.write_text(json.dumps({
            "model_sha256": "deadbeef",
            "frames": [{
                "frame": 1, "image_size": [3840, 2160], "p90_threshold_px": 24.0,
                "objects": {
                    # 5 cm at 1.0 m -> 83.56 px @ 4K (41.78 px @ 1080p) -> fails px only
                    "obj:close": {"verdict": "fail", "p90_cm": 5.0, "p90_px": 83.556},
                    # 5 cm at 7.0 m -> 11.94 px @ 4K (5.97 px @ 1080p) -> passes both
                    "obj:far": {"verdict": "pass", "p90_cm": 5.0, "p90_px": 11.937},
                },
            }],
        }))
        ev = evaluate_reprojection_report(rep_path, kf_path, cutoffs_m=(0.0, 1.5, 3.0))
        self.assertEqual(ev["verdict_split"], {"pass_both": 1, "fail_px_only": 1, "fail_cm_only": 0, "fail_both": 0})
        self.assertEqual(ev["gate_sensitivity"][0]["frames_pass"], 0)  # cutoff 0.0 m
        self.assertEqual(ev["gate_sensitivity"][1]["frames_pass"], 1)  # cutoff 1.5 m clears 1.0 m close object

    def test_starter_shell_from_geometry_plan(self):
        # Synthetic 5m x 4m room with 4 boundary walls, 4 corners, 1 cabinet front,
        # 1 valid door, 1 valid window, 1 high-residual mis-projected door, and 1 unplaced window.
        self.cfg["floors"] = [dict(id="room", label="Room", media=["corner"])]
        plan_dir = self.project / ".capture/geometry/room/run-synth0001"
        plan_dir.mkdir(parents=True, exist_ok=True)
        plan = {
            "schema": "capture-wall-plan-v1",
            "project": "demo",
            "floor": "room",
            "z_floor_m": 0.0,
            "height_band_m": [0.4, 2.6],
            "tracks": [{"clip": "walk"}],
            "walls": [
                {
                    "id": "wall-1", "role": "boundary",
                    "observed_endpoints_xy": [[0.2, 0.0], [4.8, 0.0]],
                    "extended_endpoints_xy": [[0.0, 0.0], [5.0, 0.0]],
                    "inward_normal": [0.0, 1.0], "plane_offset_m": 0.0,
                    "length_m": 4.6, "extended_span_m": [-0.2, 4.8],
                    "inliers": 2000, "rms_cm": 1.2, "p90_cm": 2.1, "z_range_m": [0.4, 2.5],
                },
                {
                    "id": "wall-2", "role": "boundary",
                    "observed_endpoints_xy": [[5.0, 0.2], [5.0, 3.8]],
                    "extended_endpoints_xy": [[5.0, 0.0], [5.0, 4.0]],
                    "inward_normal": [-1.0, 0.0], "plane_offset_m": -5.0,
                    "length_m": 3.6, "extended_span_m": [-0.2, 3.8],
                    "inliers": 1800, "rms_cm": 1.4, "p90_cm": 2.3, "z_range_m": [0.4, 2.5],
                },
                {
                    "id": "wall-3", "role": "boundary",
                    "observed_endpoints_xy": [[4.8, 4.0], [0.2, 4.0]],
                    "extended_endpoints_xy": [[5.0, 4.0], [0.0, 4.0]],
                    "inward_normal": [0.0, -1.0], "plane_offset_m": -4.0,
                    "length_m": 4.6, "extended_span_m": [-0.2, 4.8],
                    "inliers": 1900, "rms_cm": 1.3, "p90_cm": 2.2, "z_range_m": [0.4, 2.5],
                },
                {
                    "id": "wall-4", "role": "boundary",
                    "observed_endpoints_xy": [[0.0, 3.8], [0.0, 0.2]],
                    "extended_endpoints_xy": [[0.0, 4.0], [0.0, 0.0]],
                    "inward_normal": [1.0, 0.0], "plane_offset_m": 0.0,
                    "length_m": 3.6, "extended_span_m": [-0.2, 3.8],
                    "inliers": 1700, "rms_cm": 1.5, "p90_cm": 2.4, "z_range_m": [0.4, 2.5],
                },
                {
                    "id": "wall-5", "role": "cabinet-front", "host_wall": "wall-1", "proud_m": 0.42,
                    "observed_endpoints_xy": [[2.8, 0.42], [4.4, 0.42]],
                    "extended_endpoints_xy": [[2.8, 0.42], [4.4, 0.42]],
                    "inward_normal": [0.0, 1.0], "plane_offset_m": 0.42,
                    "length_m": 1.6, "extended_span_m": [0.0, 1.6],
                    "inliers": 600, "rms_cm": 1.8, "p90_cm": 2.9, "z_range_m": [0.4, 2.1],
                },
            ],
            "corners": [
                {"id": "corner-1", "walls": ["wall-1", "wall-2"], "xy_m": [5.0, 0.0], "angle_deg": 90.0, "extrapolation_m": [0.2, 0.2]},
                {"id": "corner-2", "walls": ["wall-2", "wall-3"], "xy_m": [5.0, 4.0], "angle_deg": 90.0, "extrapolation_m": [0.2, 0.2]},
                {"id": "corner-3", "walls": ["wall-3", "wall-4"], "xy_m": [0.0, 4.0], "angle_deg": 90.0, "extrapolation_m": [0.2, 0.2]},
                {"id": "corner-4", "walls": ["wall-4", "wall-1"], "xy_m": [0.0, 0.0], "angle_deg": 90.0, "extrapolation_m": [0.2, 0.2]},
            ],
            "openings": [
                {
                    "id": "door-south", "kind": "door", "status": "placed", "wall_id": "wall-1",
                    "along_wall_m": [0.8, 1.7], "width_m": 0.9, "z_range_m": [-0.01, 0.02],
                    "wall_residual_cm": 3.2, "width_status": "measured_span",
                },
                {
                    "id": "window-east", "kind": "window", "status": "placed", "wall_id": "wall-2",
                    "along_wall_m": [1.0, 2.2], "width_m": 1.2, "z_range_m": [0.95, 2.05],
                    "wall_residual_cm": 4.1, "width_status": "measured_span",
                },
                {
                    "id": "door-bad-proj", "kind": "door", "status": "placed", "wall_id": "wall-2",
                    "along_wall_m": [2.5, 3.2], "width_m": 0.7, "z_range_m": [0.0, 0.05],
                    "wall_residual_cm": 82.5, "width_status": "measured_span",
                },
                {
                    "id": "window-unseen", "kind": "window", "status": "unplaced",
                    "reason": "No plan_points with verified frame ordinal",
                },
            ],
            "verdict": "pass",
        }
        (plan_dir / "plan.json").write_text(json.dumps(plan))

        # 1. Metric-certification guard: if world.json marks clip uncertified, shell refuses to build.
        world_path = self.project / ".capture/world.json"
        world_path.write_text(json.dumps({
            "components": [{"id": "walk-comp", "clip": "walk", "status": "uncertified", "metric_use_blocked": True,
                            "reason": "no structural scale"}]
        }))
        err = self.run_cli("shell", "--floor", "room", ok=False).stderr
        self.assertIn("Metric use blocked", err)

        # 2. Once certified, shell builds a watertight zero-clash GLB + preview PNG.
        world_path.write_text(json.dumps({
            "components": [{"id": "walk-comp", "clip": "walk", "verdict": "pass", "metric_use_blocked": False}]
        }))
        self.run_cli("shell", "--floor", "room", "--ceiling-height", "2.80")
        rep_path, = (self.project / ".capture/shell/room").glob("run-*/shell.json")
        rep = json.loads(rep_path.read_text())
        self.assertEqual(rep["verdict"], "pass")
        self.assertEqual(rep["summary"]["boundary_wall_meshes"], 4)
        self.assertEqual(rep["summary"]["cabinet_meshes"], 1)
        self.assertEqual(rep["summary"]["openings_cut"], 2)
        self.assertEqual(rep["summary"]["openings_skipped"], 2)
        self.assertEqual(rep["summary"]["solid_overlaps"], 0)
        self.assertLessEqual(rep["summary"]["max_interior_plane_error_mm"], 0.1)
        self.assertEqual(rep["verification"]["non_manifold_edges"], 0)
        self.assertEqual(rep["verification"]["degenerate_triangles"], 0)
        self.assertEqual(rep["verification"]["flipped_normals"], 0)
        self.assertEqual(rep["verification"]["non_positive_volumes"], 0)
        self.assertEqual(rep["verification"]["openings_aperture_checked"], 2)
        self.assertEqual(rep["verification"]["blocked_openings"], [])
        self.assertTrue((rep_path.parent / "shell.glb").is_file())
        self.assertTrue((rep_path.parent / "shell-preview.png").is_file())
        cut_by_id = {o["id"]: o for o in rep["openings_cut"]}
        self.assertEqual(cut_by_id["door-south"]["height_source"], "default_door_height")
        self.assertEqual(cut_by_id["window-east"]["height_source"], "measured_z_range")
        skipped_by_id = {o["id"]: o for o in rep["openings_skipped"]}
        self.assertIn("wall_residual_cm", skipped_by_id["door-bad-proj"]["reason"])

    def test_fit_geometry_removed_contact_wall_and_nonfloor_window(self):
        # Verify: (1) status=='removed' inventory items are excluded; (2) 2 collinear unhosted doors synthesize a
        # contact-inferred wall and place cleanly with orthogonal floor-contact projection; (3) non-floor window
        # opening_points cut exact sill/head z_range_m on a cloud-fitted wall.
        import numpy as np
        import cv2
        from fit_geometry import _fit_contact_walls, _recompute_corners_and_spans, place_openings_from_inventory

        # One cloud-fitted north wall along y = 4.0 (x in [0, 5], inward normal (0, -1)).
        e0 = np.array([0.0, 4.0]); e1 = np.array([5.0, 4.0])
        td = np.array([1.0, 0.0]); nv = np.array([0.0, -1.0])
        walls = [dict(
            id="wall-1", role="boundary", _e0=e0, _e1=e1, _td=td, _nv=nv,
            observed_endpoints_xy=[[0.0, 4.0], [5.0, 4.0]],
            extended_endpoints_xy=[[0.0, 4.0], [5.0, 4.0]],
            inward_normal=[0.0, -1.0], plane_offset_m=-4.0,
            length_m=5.0, extended_span_m=[0.0, 5.0],
            inliers=1000, rms_cm=1.5, p90_cm=2.4, contrast=6.0, front_ratio=6.0, fill=0.6, z_range_m=[0.4, 2.5],
        )]

        # Two calibrated cameras inside the room looking at the north wall (y=4) and east recessed wall (x=6).
        K = np.array([[800.0, 0.0, 640.0], [0.0, 800.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        def make_cam(frame, pos, target):
            pos = np.asarray(pos, dtype=np.float64)
            fwd = np.asarray(target, dtype=np.float64) - pos
            fwd /= np.linalg.norm(fwd)
            right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
            right /= np.linalg.norm(right)
            down = np.cross(fwd, right)
            R = np.vstack([right, down, fwd])
            rvec, _ = cv2.Rodrigues(R)
            tvec = -R @ pos
            return dict(frame=frame, pos=pos.tolist(), rvec=rvec.ravel().tolist(), tvec=tvec.ravel().tolist(),
                        K=K.tolist(), distCoeffs=[0, 0, 0, 0, 0], width=1280, height=720)

        cam_e = make_cam(10, [2.0, 1.5, 1.6], [6.0, 1.5, 0.8])
        cam_n = make_cam(20, [2.5, 1.0, 1.5], [2.5, 4.0, 1.5])
        cams = {"walk": {10: cam_e, 20: cam_n}}

        def proj(cam, pts3):
            uv, _ = cv2.projectPoints(np.asarray(pts3, dtype=np.float64),
                                      np.asarray(cam["rvec"]), np.asarray(cam["tvec"]), K, np.zeros(5))
            return [[float(u), float(v)] for u, v in uv.reshape(-1, 2)]

        # Two collinear doors on unmodeled recessed east wall x = 6.0 (y in [0.4, 1.2] and [2.0, 2.8]).
        inv_doc = {
            "items": [
                {"id": "door-e1", "kind": "door", "plan_points": [
                    {"clip": "walk", "frame": 10, "image_size": [1280, 720],
                     "pixels": proj(cam_e, [[6.0, 0.4, 0.0], [6.0, 1.2, 0.0]])}
                ]},
                {"id": "door-e2", "kind": "door", "plan_points": [
                    {"clip": "walk", "frame": 10, "image_size": [1280, 720],
                     "pixels": proj(cam_e, [[6.0, 2.0, 0.0], [6.0, 2.8, 0.0]])}
                ]},
                {"id": "win-north", "kind": "window", "plan_points": []},
                {"id": "door-removed", "kind": "door", "status": "removed", "plan_points": []},
            ]
        }
        opening_pts = {
            "win-north": [{
                "clip": "walk", "frame": 20, "image_size": [1280, 720], "non_floor": True,
                "pixels": proj(cam_n, [[1.8, 4.0, 1.0], [3.0, 4.0, 1.0], [3.0, 4.0, 2.0], [1.8, 4.0, 2.0]]),
            }]
        }
        added = _fit_contact_walls([(Path("inv.json"), inv_doc)], walls, cams, np.zeros((0, 3)), z_floor=0.0)
        self.assertEqual(len(added), 1)
        self.assertEqual(added[0]["role"], "contact-inferred")
        walls.extend(added)
        _recompute_corners_and_spans(walls)
        ops = place_openings_from_inventory([(Path("inv.json"), inv_doc)], walls, cams, z_floor=0.0,
                                            opening_points=opening_pts)
        ids = [o["id"] for o in ops]
        self.assertNotIn("door-removed", ids)
        by_id = {o["id"]: o for o in ops}
        self.assertEqual(by_id["door-e1"]["status"], "placed")
        self.assertEqual(by_id["door-e1"]["wall_id"], "wall-2")
        self.assertAlmostEqual(by_id["door-e1"]["width_m"], 0.80, places=2)
        self.assertEqual(by_id["door-e2"]["status"], "placed")
        self.assertEqual(by_id["door-e2"]["wall_id"], "wall-2")
        self.assertEqual(by_id["win-north"]["status"], "placed")
        self.assertEqual(by_id["win-north"]["wall_id"], "wall-1")
        self.assertAlmostEqual(by_id["win-north"]["width_m"], 1.20, places=2)
        self.assertAlmostEqual(by_id["win-north"]["z_range_m"][0], 1.00, places=2)
        self.assertAlmostEqual(by_id["win-north"]["z_range_m"][1], 2.00, places=2)

    def test_bake_probes_irradiance_delighting(self):
        # Verify baked 3D Three.js L2 SH probes.json evaluation + linear de-lighting + .capture/bake auto-discovery.
        import math
        import numpy as np
        from project import evaluate_probes_on_wall, delight_wall, _resolve_bake_probes

        # 2x2x2 probe grid covering Blender x in [0, 4], y in [0, 4], z in [0, 3] -> glTF x:[0,4], y:[0,3], z:[-4,0].
        # Left probes (ix=0) have warm bright radiance (1.6, 1.1, 0.7); right probes (ix=1) have cool dim (0.6, 0.7, 0.9).
        # DC coeff c0 = L * 2*sqrt(pi) gives irradiance/pi = L for any normal.
        scale_c0 = 2.0 * math.sqrt(math.pi)
        left_rgb = np.array([1.6, 1.1, 0.7], dtype=np.float64)
        right_rgb = np.array([0.6, 0.7, 0.9], dtype=np.float64)
        probes = []
        for iz in range(2):
            for iy in range(2):
                for ix in range(2):
                    c = np.zeros((9, 3), dtype=np.float64)
                    c[0] = (left_rgb if ix == 0 else right_rgb) * scale_c0
                    probes.append(c.tolist())
        probes_doc = {
            "version": 1, "coord_space": "gltf_y_up", "sh_convention": "threejs_sh3_l2_radiance",
            "sh_bands": 9, "index_order": "ix + nx * (iy + ny * iz)", "cell_centered": True,
            "bounds_min": [0.0, 0.0, -4.0], "bounds_max": [4.0, 3.0, 0.0],
            "resolution": [2, 2, 2], "probe_count": 8, "probes": probes,
        }
        e0 = np.array([0.0, 4.0], dtype=np.float64)
        e1 = np.array([4.0, 4.0], dtype=np.float64)
        nv = np.array([0.0, -1.0], dtype=np.float64)
        irr = evaluate_probes_on_wall(probes_doc, e0, e1, nv, 0.0, 3.0, (64, 128))
        self.assertEqual(irr.shape, (64, 128, 3))
        # Left edge should match warm left_rgb, right edge should match cool right_rgb.
        self.assertTrue(np.allclose(irr[32, 0], left_rgb, rtol=1e-2))
        self.assertTrue(np.allclose(irr[32, -1], right_rgb, rtol=1e-2))
        # Uniform neutral grey wall (true albedo 0.45) illuminated by irr -> delight_wall recovers flat neutral grey!
        obs_lin = np.clip(0.45 * irr, 0.0, 1.0).astype(np.float32)
        mask = np.full((64, 128), 255, dtype=np.uint8)
        alb_lin, method = delight_wall(obs_lin, mask, strength=1.0, bake_irradiance=irr,
                                       irradiance_label="baked SH probe irradiance (studio)")
        self.assertIn("baked SH probe irradiance (studio)", method)
        self.assertGreater(float(np.std(obs_lin)), 0.10)
        self.assertLess(float(np.std(alb_lin)), 0.015)

        # Auto-discovery from .capture/bake/<floor>/run-*/probes.json prefers passing bake run.
        work = self.project / ".capture"
        run_dir = work / "bake/room-rest/run-test01"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "probes.json").write_text(json.dumps(probes_doc))
        (run_dir / "bake.json").write_text(json.dumps({"verdict": "pass"}))
        found_p, meta = _resolve_bake_probes(work, "room", {}, self.project)
        self.assertEqual(found_p, run_dir / "probes.json")
        self.assertEqual(meta["kind"], "auto_bake_probes")
        self.assertEqual(meta["bake_area"], "room-rest")

    def test_world_free_offset_yaw_refinement(self):
        import math, sys
        import numpy as np
        if str(Path(__file__).resolve().parent) not in sys.path:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
        from world import _align_structural

        # Synthetic room rotated +4 deg CCW from a coarse initialTransform: freeOffset wall planes recover true yaw without biasing scale!
        ang = math.radians(4.0)
        Rz_true = np.array([[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]])
        s_true = 2.0
        t_true = np.array([1.0, -0.5, 3.7])
        to_sfm = lambda pts: ((pts - t_true) @ Rz_true) / s_true

        floor_w = np.array([[x, y, 3.7] for x in (-2.0, -0.5, 1.0, 2.0) for y in (-2.0, 0.0, 2.0)])
        wall_x_w = np.array([[3.5, y, z] for y in (-2.0, -0.5, 1.0, 2.5) for z in (4.2, 5.2, 6.0)])
        wall_y_w = np.array([[x, 3.8, z] for x in (-2.0, -0.5, 1.0, 2.5) for z in (4.2, 5.2, 6.0)])
        ctrl_w = np.array([[-3.2, y, z] for y in (-2.0, 0.0, 2.0) for z in (4.3, 5.5)])
        shaft_w = np.array([[0.0, 0.0, z] for z in (4.0, 4.6, 5.2, 5.8)])
        # Coarse bearing anchor intentionally 4 deg off (simulating chained-segment yaw drift)
        coarse_w = np.array([2.5, 1.5, 4.5])
        coarse_sfm = to_sfm(coarse_w.reshape(1, 3))[0]
        coarse_drifted = np.array([coarse_w[0] * math.cos(-ang) - coarse_w[1] * math.sin(-ang),
                                   coarse_w[0] * math.sin(-ang) + coarse_w[1] * math.cos(-ang), coarse_w[2]])
        cfg = {
            "anchors": [{"id": "coarse-a", "role": "bearing", "worldXYZm": coarse_drifted.tolist()}],
            "knownDimensions": [{"id": "span", "metres": 4.0}],
        }
        entry = {
            "initialTransform": {"scale": s_true, "rotation": np.eye(3).tolist(), "translation": t_true.tolist()},
            "pointsWeight": 0.15,
            "inlierToleranceM": 0.30,
            "controlToleranceM": 0.30,
            "up": {"direction": (Rz_true.T @ np.array([0.0, 0.0, 1.0])).tolist(), "source": "synthetic floor", "toleranceDeg": 1.0},
            "scaleCheck": {"dimension": "span", "endpoints": [to_sfm(np.array([[-2.0, 0.0, 4.5]]))[0].tolist(),
                                                              to_sfm(np.array([[2.0, 0.0, 4.5]]))[0].tolist()], "toleranceM": 0.05},
            "points": [{"anchor": "coarse-a", "xyz": coarse_sfm.tolist()}],
            "planes": [
                {"id": "floor", "role": "fit", "normal": [0, 0, 1], "offsetM": 3.7, "toleranceM": 0.03, "weight": 3.0, "samples": to_sfm(floor_w).tolist()},
                {"id": "shaft-x", "role": "fit", "normal": [1, 0, 0], "offsetM": 0.0, "toleranceM": 0.03, "weight": 2.0, "samples": to_sfm(shaft_w).tolist()},
                {"id": "shaft-y", "role": "fit", "normal": [0, 1, 0], "offsetM": 0.0, "toleranceM": 0.03, "weight": 2.0, "samples": to_sfm(shaft_w).tolist()},
                {"id": "wall-x", "role": "fit", "normal": [1, 0, 0], "freeOffset": True, "toleranceM": 0.03, "normalToleranceDeg": 0.5, "weight": 4.0, "samples": to_sfm(wall_x_w).tolist()},
                {"id": "wall-y", "role": "fit", "normal": [0, 1, 0], "freeOffset": True, "toleranceM": 0.03, "normalToleranceDeg": 0.5, "weight": 4.0, "samples": to_sfm(wall_y_w).tolist()},
                {"id": "ctrl-wall", "role": "control", "normal": [-1, 0, 0], "freeOffset": True, "toleranceM": 0.03, "normalToleranceDeg": 0.5, "samples": to_sfm(ctrl_w).tolist()},
            ],
        }
        rep = _align_structural(cfg, entry, "synthetic")
        self.assertEqual(rep["verdict"], "pass", rep)
        self.assertLess(abs(rep["scale"] - s_true) / s_true, 0.01)
        R_fit = np.array(rep["rotation"])
        yaw_fit = math.degrees(math.atan2(R_fit[1, 0], R_fit[0, 0]))
        self.assertAlmostEqual(yaw_fit, 4.0, delta=0.15)
        ctrl_p = next(p for p in rep["planes"] if p["id"] == "ctrl-wall")
        self.assertTrue(ctrl_p["free_offset"])
        self.assertLess(ctrl_p["normal_angle_deg"], 0.2)

    def test_bad_reference(self):
        self.cfg["floors"] = [dict(id="room", label="Room", media=["typo"])]
        self.assertIn("unknown media", self.run_cli("plan", ok=False).stderr)


if __name__ == "__main__":
    unittest.main()
