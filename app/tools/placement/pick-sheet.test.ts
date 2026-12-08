// node --test tools/placement/pick-sheet.test.ts : the pick sheet shows each pick on the source frame, its crop centred on the pick.
import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const tool = fileURLToPath(new URL("./pick-sheet.py", import.meta.url));
const py = (code: string, ...args: string[]) => spawnSync("python3", ["-I", "-c", code, ...args], { encoding: "utf8" });

test("each pick (control, contact, feature) is drawn on the frame alone, and its full-resolution crop is centred on it", () => {
  const root = mkdtempSync(join(tmpdir(), "pick-sheet-"));
  const labels = join(root, "labels"), sheets = join(root, "sheets"), out = join(root, "out"), frame = join(root, "his.png");
  mkdirSync(labels); mkdirSync(join(sheets, "cam-x"), { recursive: true });
  // The frame: mid grey, one magenta pixel at each pick (the model's dots are never drawn: only the frame is read).
  const picks: [number, number][] = [[200, 150], [640, 400], [1000, 650], [37, 700]];
  const made = py(`import sys, json
from PIL import Image
im = Image.new("RGB", (1280, 720), (128, 128, 128))
for x, y in json.loads(sys.argv[2]): im.putpixel((x, y), (255, 0, 255))
im.save(sys.argv[1])`, frame, JSON.stringify(picks));
  assert.equal(made.status, 0, made.stderr);
  writeFileSync(join(sheets, "cam-x", "objects.json"), JSON.stringify({ frame }));
  writeFileSync(join(labels, "cam-x.json"), JSON.stringify({
    camera: "cam-x",
    controls: [{ on: "part:base", his: picks[0], model_xyz: [0, 0, 0] }],
    objects: [{ id: "obj:door", on: "floor", contacts: [picks[1], picks[2]] }, { id: "obj:lamp", features: [{ his: picks[3], model_xyz: [0, 0, 0] }] }],
  }));
  writeFileSync(join(labels, "known-x.json"), "{}"); // a baseline: skipped
  const r = spawnSync("python3", ["-I", tool, "--labels", labels, "--sheets", sheets, "--out", out], { encoding: "utf8" });
  assert.equal(r.status, 0, r.stderr + r.stdout);
  for (const f of ["cam-x-picks.jpg", "cam-x-crops.png", "cam-x-picks.json"]) assert.ok(existsSync(join(out, f)), f);
  const list = JSON.parse(readFileSync(join(out, "cam-x-picks.json"), "utf8"));
  assert.deepEqual(list.picks.map((p: { kind: string }) => p.kind), ["control", "contact", "contact", "feature"]);
  assert.deepEqual(list.picks.map((p: { object: string }) => p.object), ["control 1 on part:base", "obj:door", "obj:door", "obj:lamp"]);
  // Each crop's centre is the pick's own pixel (magenta), the ring round it leaving it visible.
  const centres = py(`import sys, json
from PIL import Image
g = Image.open(sys.argv[1]).convert("RGB"); d = json.load(open(sys.argv[2])); tile = d["crop_px"] * d["zoom"]; cols = max(1, min(8, len(d["picks"])))
out = []
for i, _ in enumerate(d["picks"]):
    X, Y = (i % cols) * tile, (i // cols) * (tile + 16) + 16
    out.append(g.getpixel((X + tile // 2, Y + tile // 2)))
print(json.dumps(out))`, join(out, "cam-x-crops.png"), join(out, "cam-x-picks.json"));
  assert.equal(centres.status, 0, centres.stderr);
  for (const [R, G, B] of JSON.parse(centres.stdout) as number[][]) assert.ok(R === 255 && G === 0 && B === 255, `crop centre ${R},${G},${B} is the pick's pixel`);
  rmSync(root, { recursive: true });
});
