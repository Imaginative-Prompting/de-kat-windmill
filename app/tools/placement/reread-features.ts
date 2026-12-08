// node tools/placement/reread-features.ts --from <old.glb> --to <new.glb> --labels <spec/placement> [--sheets <review/placement>] [--write]
// Carries features labels from the pack their points were read on to a new one (the review, 2 Dec: a label names the
// pack its feature points were read on, "read_on", and the placement gate refuses any other). For every features label
// whose read_on is --from's: its object's move between the two packs (check.ts rigidTransfer, fitted on the object's
// vertices); a rigid move (every vertex within 1 cm) carries the points and stamps read_on with --to's sha; anything
// else (its geometry changed, it's in only one pack, read on a third pack) is left as it is and listed for a re-pick.
// A piece of a merged prop ("runner-barrier #6") moves with its prop (--sheets gives the outline pass's pieces).
// The CONTROLS too (release 11, the re-stack: every ground-floor control read 28-51 cm off and every drive-floor one
// 110-160 cm, their model points still release 10's): each control's model point moves with its node ("on") the same way,
// and gets its own read_on. A control without read_on is taken as read on --from (the pack its camera last passed on).
// A control on a part that was reshaped (no whole-part rigid move: the base, the weeg, the thatch, the stage) is carried
// by how the part's geometry round it moved (check.ts localShift): one of the release's own moves (every exact
// whole-node move among the nodes the labels name, and none) fitting its surroundings to 1 cm, else a re-pick.
// Without --write it only says what it would do. It writes only the label files under --labels (no default target).
import { createHash } from "node:crypto";
import { existsSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { loadModel, setState } from "../clash/analyze.ts";
import { Vector3 } from "three";
import { carryFeatures, fromBlender, isLabelFile, localShift, objectPoints, pieceOf, rigidTransfer, toBlender } from "./check.ts";

const args = process.argv.slice(2), opt = (k: string) => { const i = args.indexOf(`--${k}`); return i >= 0 ? args[i + 1] : null; };
const from = opt("from"), to = opt("to"), labels = opt("labels"), sheets = opt("sheets"), write = args.includes("--write");
if (!from || !to || !labels || !existsSync(from) || !existsSync(to) || !existsSync(labels)) {
  console.error("usage: node tools/placement/reread-features.ts --from <old.glb> --to <new.glb> --labels <dir> [--sheets <dir>] [--write]");
  process.exit(2);
}
const sha = (f: string) => createHash("sha256").update(readFileSync(f)).digest("hex");
const fromSha = sha(from), toSha = sha(to);
const drive = fileURLToPath(new URL("../../../spec/drive.json", import.meta.url));
const A = await loadModel(resolve(from), drive), B = await loadModel(resolve(to), drive);
for (const m of [A, B]) setState(m, { sailDeg: 0, capYawDeg: 0, label: "reread" });
let carried = 0, kept = 0, repick = 0, carriedControls = 0, carriedLocally = 0, keptControls = 0, repickControls = 0;
// The release's own moves: no move, and every exact turn-free whole-node move among the nodes the labels name.
const moves: Vector3[] = [new Vector3()], named = new Set<string>();
for (const f of readdirSync(labels).filter(isLabelFile)) {
  const L = JSON.parse(readFileSync(join(labels, f), "utf8"));
  for (const id of [...(L.objects ?? []).map((o: { id: string }) => o.id), ...(L.controls ?? []).map((c: { on: string }) => c.on)]) if (typeof id === "string" && !id.includes("#")) named.add(id);
}
for (const id of named) {
  const a = objectPoints(A, id, []), b = objectPoints(B, id, []);
  if (!a || !b) continue;
  const x = rigidTransfer(a.pts, b.pts);
  if (!x.exact || x.turnDeg > 0.1) continue;
  const s = x.map(a.pts[0]).sub(a.pts[0]);
  if (!moves.some((m) => m.distanceTo(s) <= 0.01)) moves.push(s);
}
console.log(`the release's moves (from ${named.size} named nodes): ${moves.map((m) => `[${m.toArray().map((v) => v.toFixed(3)).join(", ")}]`).join(" ")}`);
for (const f of readdirSync(labels).filter(isLabelFile)) {
  const path = join(labels, f), L = JSON.parse(readFileSync(path, "utf8"));
  const sheet = sheets && existsSync(join(sheets, L.camera, "objects.json")) ? JSON.parse(readFileSync(join(sheets, L.camera, "objects.json"), "utf8")).objects : [];
  let changed = false;
  // A node's vertices in both packs: a piece moves with its prop, a node with its node.
  const both = (label: string) => {
    const piece = pieceOf(label, sheet);
    const id = piece ? `obj:${piece.part}` : label;
    const a = objectPoints(A, id, []) ?? (piece ? objectPoints(A, piece.part, []) : null), b = objectPoints(B, id, []) ?? (piece ? objectPoints(B, piece.part, []) : null);
    return a && b ? { a, b } : null;
  };
  for (const o of L.objects ?? []) {
    if (!o.features?.length) continue;
    if (typeof o.read_on !== "string" || !fromSha.startsWith(o.read_on.toLowerCase())) {
      if (typeof o.read_on === "string" && toSha.startsWith(o.read_on.toLowerCase())) { kept++; continue; }
      console.log(`${L.camera}: ${o.id}: read on ${o.read_on ?? "(no pack named)"}, not --from (${fromSha.slice(0, 8)}): left; re-pick its points on ${toSha.slice(0, 8)}`);
      repick++; continue;
    }
    const n = both(o.id);
    if (!n) { console.log(`${L.camera}: ${o.id}: not in both packs: left; re-pick`); repick++; continue; }
    const c = carryFeatures(o.features, n.a.pts, n.b.pts);
    if ("problem" in c) { console.log(`${L.camera}: ${o.id}: ${c.problem}`); repick++; continue; }
    o.features = c.features; o.read_on = toSha.slice(0, 16); changed = true; carried++;
    console.log(`${L.camera}: ${o.id}: carried (it moved ${c.shiftCm} cm${c.turnDeg ? `, turned ${c.turnDeg}°` : ""})`);
  }
  for (const [k, ctl] of (L.controls ?? []).entries()) {
    const what = `control ${k + 1} on ${ctl.on}`;
    if (typeof ctl.read_on === "string" && toSha.startsWith(ctl.read_on.toLowerCase())) { keptControls++; continue; }
    if (typeof ctl.read_on === "string" && !fromSha.startsWith(ctl.read_on.toLowerCase())) {
      console.log(`${L.camera}: ${what}: read on ${ctl.read_on}, not --from (${fromSha.slice(0, 8)}): left; re-pick it on ${toSha.slice(0, 8)}`);
      repickControls++; continue;
    }
    const n = both(ctl.on);
    if (!n) { console.log(`${L.camera}: ${what}: its node isn't in both packs: left; re-pick`); repickControls++; continue; }
    const c = carryFeatures([ctl], n.a.pts, n.b.pts);
    if (!("problem" in c)) {
      L.controls[k] = { ...c.features[0], read_on: toSha.slice(0, 16) }; changed = true; carriedControls++;
      console.log(`${L.camera}: ${what}: carried (it moved ${c.shiftCm} cm${c.turnDeg ? `, turned ${c.turnDeg}°` : ""})`);
      continue;
    }
    // Its part was reshaped: carried by how the geometry round it moved, or a re-pick.
    const p = fromBlender(ctl.model_xyz), l = localShift(p, n.a.pts, n.b.pts, moves);
    if ("problem" in l) { console.log(`${L.camera}: ${what}: its part was reshaped and ${l.problem.replace(/^its /, "the control's ")}`); repickControls++; continue; }
    L.controls[k] = { ...ctl, model_xyz: toBlender(p.clone().add(l.shift)).map((v) => +v.toFixed(4)), read_on: toSha.slice(0, 16) }; changed = true; carriedLocally++;
    console.log(`${L.camera}: ${what}: carried by its surroundings (${l.patch} vertices moved ${(l.shift.length() * 100).toFixed(1)} cm together; the part itself was reshaped)`);
  }
  // In the file's own indentation (the audits write 2; a re-key shouldn't rewrite every line).
  const indent = (readFileSync(path, "utf8").split("\n")[1]?.match(/^ */)?.[0].length) || 2;
  if (changed && write) writeFileSync(path, JSON.stringify(L, null, indent) + "\n");
}
console.log(`reread-features ${fromSha.slice(0, 8)} -> ${toSha.slice(0, 8)}${write ? "" : " (dry run: --write to write)"}: features labels ${carried} carried, ${kept} already on ${toSha.slice(0, 8)}, ${repick} to re-pick; controls ${carriedControls} carried with their part, ${carriedLocally} by their surroundings, ${keptControls} already on ${toSha.slice(0, 8)}, ${repickControls} to re-pick`);
process.exit(repick || repickControls ? 1 : 0);
