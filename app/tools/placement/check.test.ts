// node --test tools/placement/check.test.ts : the placement gate's ray agrees with the app's held camera, the
// footprint fit recovers a known shift, and every solved camera is labelled or validly excluded.
import { test } from "node:test";
import assert from "node:assert/strict";
import { Matrix4, PerspectiveCamera, Quaternion, Vector2, Vector3 } from "three";
import { FEATURE_ON_OBJECT_M, HIDDEN_M, carryFeatures, hiddenBy, judgeFeatures, pieceOf, pixelOf, readOnProblem, rigidTransfer, surfaceDistance, proudProblem, selfCastProblem, PHASE_FREE_M, phaseTravel, baselinePackProblem, beyondReach, circularControl, controlReach, controlSpread, SPREAD_REACH, SPREAD_SHARE, contactProblem, controlOffset, coverage, fitFootprint, fitOn, gateSwingsOf, hull, isLabelFile, judgePieces, labelledNames, nearestPiece, outlineGaps, piecePoints, stateDiffersProblem, pixelRay, ratchet, readBaseline, staleCensus, toBlender, unseenToReview } from "./check.ts";
import type { Failure } from "./check.ts";

// main.ts holdCamera, verbatim in its math: the camera a still is taken through.
function held(c: { pos: [number, number, number]; ypr: [number, number, number]; f_mm: number; aspect: number }): PerspectiveCamera {
  const [yaw, pitch, roll] = c.ypr.map((d) => (d * Math.PI) / 180);
  const fwdB = new Vector3(Math.sin(yaw) * Math.cos(pitch), Math.cos(yaw) * Math.cos(pitch), Math.sin(pitch));
  const toG = (v: Vector3) => new Vector3(v.x, v.z, -v.y);
  const fwd = toG(fwdB).normalize();
  const right0 = new Vector3().crossVectors(fwd, new Vector3(0, 1, 0)).normalize();
  const up0 = new Vector3().crossVectors(right0, fwd);
  const right = right0.clone().multiplyScalar(Math.cos(roll)).addScaledVector(up0, Math.sin(roll));
  const up = up0.clone().multiplyScalar(Math.cos(roll)).addScaledVector(right0, -Math.sin(roll));
  const m = new Matrix4().makeBasis(right, up, fwd.clone().negate());
  const cam = new PerspectiveCamera((2 * Math.atan(36 / c.aspect / 2 / c.f_mm) * 180) / Math.PI, c.aspect, 0.05, 500);
  cam.position.copy(toG(new Vector3(...c.pos)));
  cam.quaternion.copy(new Quaternion().setFromRotationMatrix(m));
  cam.updateMatrixWorld(true);
  return cam;
}

test("a pixel's ray passes through the world point the held camera shows there (16:9, 4:3, rolled, tilted)", () => {
  const cams = [
    { pos: [-3.56, 1.21, 6.45], ypr: [108.2, -16.0, 0.25], f_mm: 12.8, aspect: 16 / 9, W: 3840, H: 2160 },
    { pos: [12.5, -68.9, 2.15], ypr: [353.2, 7.9, -1.4], f_mm: 44.7, aspect: 4 / 3, W: 4032, H: 3024 },
    { pos: [0.4, -1.4, 14.1], ypr: [289.9, 60.2, -31.4], f_mm: 22.9, aspect: 1920 / 1440, W: 1920, H: 1440 },
  ] as const;
  for (const c of cams) {
    const cam = held({ pos: [...c.pos], ypr: [...c.ypr], f_mm: c.f_mm, aspect: c.aspect });
    const fwd = new Vector3(0, 0, -1).applyQuaternion(cam.quaternion);
    for (let k = 0; k < 20; k++) {
      // Points in front of it, scattered across the view.
      const p = cam.position.clone().addScaledVector(fwd, 3 + k).add(new Vector3(Math.sin(k) * 0.8, Math.cos(k * 1.7) * 0.6, Math.sin(k * 2.3) * 0.8));
      const ndc = p.clone().project(cam);
      if (Math.abs(ndc.x) > 1 || Math.abs(ndc.y) > 1) continue;
      const px = ((ndc.x + 1) / 2) * c.W, py = ((1 - ndc.y) / 2) * c.H;
      const { origin, dir } = pixelRay({ pos: [...c.pos], ypr: [...c.ypr], f_mm: c.f_mm, aspect: c.aspect, rms_px: null, capYawDeg: 0, sailDeg: 0 }, px, py, c.W, c.H);
      const off = p.clone().sub(origin), miss = off.clone().sub(dir.clone().multiplyScalar(off.dot(dir))).length();
      assert.ok(miss < 1e-6 * Math.max(1, off.length()), `${miss} m off the ray (camera at ${c.pos})`);
    }
  }
});

test("the footprint fit recovers a shift from contacts on its outline (only the near side seen, too)", () => {
  const square = [new Vector2(-0.4, -0.4), new Vector2(0.4, -0.4), new Vector2(0.4, 0.4), new Vector2(-0.4, 0.4)];
  const shift = new Vector2(0.23, -0.11);
  const all = [[-0.4, -0.2], [-0.4, 0.3], [0.1, -0.4], [0.4, 0.0], [0.2, 0.4], [-0.3, 0.4]].map(([x, y]) => new Vector2(x, y).add(shift));
  const t = fitFootprint(square, all);
  assert.ok(t.distanceTo(shift) < 0.005, `${t.toArray()} vs ${shift.toArray()}`);
  // A barrel's foot as a camera sees it: an arc of its near side only.
  const circle = Array.from({ length: 48 }, (_, i) => new Vector2(Math.cos((i / 48) * Math.PI * 2) * 0.3, Math.sin((i / 48) * Math.PI * 2) * 0.3));
  const near = Array.from({ length: 7 }, (_, i) => { const a = Math.PI * (1.15 + (i / 6) * 0.7); return new Vector2(Math.cos(a) * 0.3, Math.sin(a) * 0.3).add(shift); });
  const t2 = fitFootprint(circle, near);
  assert.ok(t2.distanceTo(shift) < 0.01, `${t2.toArray()} vs ${shift.toArray()}`);
});

test("every solved camera is labelled or excluded, and an exclusion holds only while nothing placed is in view", async () => {
  const SHA = "a".repeat(64);
  const census: Record<string, { sha: string | null; objects: { name: string; share: number }[] }> = {
    "c-achtkant": { sha: SHA, objects: [{ name: "ladder-4-cap", share: 0.0004 }, { name: "sack-1", share: 0 }] },
    "c-vangbalk": { sha: SHA, objects: [{ name: "ladder-4-cap", share: 0.0078 }] },
  };
  const of = (cam: string) => census[cam] ?? null;
  const solved = ["2037", "2053", "c-achtkant", "c-bovenwiel", "c-vangbalk"];
  // Nothing labelled, nothing excluded: every camera fails.
  assert.deepEqual(coverage(solved, new Set(), {}, of, SHA).notLabelled, solved);
  // Labelled or excluded with nothing over 0.1% in view: clean. c-bovenwiel has no census: its exclusion can't be checked.
  const r = coverage(solved, new Set(["2037", "2053", "c-vangbalk"]), { "c-achtkant": "structure only", "c-bovenwiel": "machinery only" }, of, SHA);
  assert.deepEqual(r.notLabelled, []);
  assert.equal(r.failures.length, 1);
  assert.match(r.failures[0], /^c-bovenwiel: excluded .* no census\.json/);
  // An excluded camera with a placed object over 0.1% fails, naming the object.
  const v = coverage(["c-vangbalk"], new Set(), { "c-vangbalk": "the cap interior" }, of, SHA);
  assert.equal(v.failures.length, 1);
  assert.match(v.failures[0], /^c-vangbalk: excluded \("the cap interior"\) but ladder-4-cap is in view \(0\.78% of the frame\)/);
  // A labelled camera that is also excluded is judged by its labels, not the exclusion.
  assert.deepEqual(coverage(["c-vangbalk"], new Set(["c-vangbalk"]), { "c-vangbalk": "x" }, of, SHA).failures, []);
  // A RE-SOLVE exclusion (its pose invalid on this model): excluded even with a placed object in view, census not checked.
  const rs = coverage(["c-vangbalk", "c-bovenwiel"], new Set(), { "c-vangbalk": "re-solve: inside floor 4", "c-bovenwiel": "Re-solve: under floor 4" }, of, SHA);
  assert.deepEqual(rs, { notLabelled: [], failures: [] });
  const { isResolveExclusion } = await import("./check.ts");
  assert.equal(isResolveExclusion("re-solve: x"), true);
  assert.equal(isResolveExclusion("structure only"), false);
  assert.equal(isResolveExclusion(undefined), false);
});

test("an unmeasured label says why, per cause", () => {
  assert.match(contactProblem("part:bse", 4, { kept: 0, missed: 4, otherFloor: 0, offPlane: 0, noNode: true }), /"part:bse" names no node/);
  const m = contactProblem("floor", 7, { kept: 1, missed: 1, otherFloor: 4, offPlane: 1, noNode: false });
  assert.match(m, /^only 1 of 7 contacts measure on "floor" \(3 needed\): 1 miss "floor".*; 4 reach a floor only beyond.*; 1 lie over 5 cm above or below/);
  assert.doesNotMatch(contactProblem("part:spindle-s", 4, { kept: 2, missed: 2, otherFloor: 0, offPlane: 0, noNode: false }), /another floor|above or below/);
});

test("a census made from another model fails, excluded or not (the review: exclusions passed on stale censuses)", () => {
  const SHA = "b".repeat(64), OLD = "c".repeat(64);
  const of = (cam: string) => ({ "2042-f93": { sha: OLD, objects: [{ name: "x", share: 0 }] }, "2058": { sha: null, objects: [] } } as Record<string, { sha: string | null; objects: { name: string; share: number }[] }>)[cam] ?? null;
  const r = coverage(["2042-f93", "2058"], new Set(), { "2042-f93": "nothing placed", "2058": "nothing placed" }, of, SHA);
  assert.equal(r.failures.length, 2);
  assert.match(r.failures[0], /^2042-f93: census stale \(made from cccccccccccccccc, checking bbbbbbbbbbbbbbbb\)/);
  assert.match(r.failures[1], /^2058: census stale \(made from an unrecorded model/);
  assert.equal(staleCensus("2037", { sha: SHA, objects: [] }, SHA), null);
  assert.match(staleCensus("2037", { sha: SHA, objects: [], older: true }, SHA)!, /older than its outline pass/);
});

test("a control's offset: its world point's distance from the pixel's ray (0 on it; the perpendicular off it; none behind)", () => {
  const c = { pos: [1, -4, 1.6] as [number, number, number], ypr: [20, -5, 1] as [number, number, number], f_mm: 15.7, aspect: 16 / 9, rms_px: null, capYawDeg: 0, sailDeg: 0 };
  const { origin, dir } = pixelRay(c, 2300, 900, 3840, 2160);
  const on = toBlender(origin.clone().addScaledVector(dir, 4.2));
  assert.ok(controlOffset(c, [2300, 900], 3840, 2160, on)! < 1e-9);
  // 12 cm off the ray, square to it.
  const side = new Vector3().crossVectors(dir, new Vector3(0, 1, 0)).normalize();
  const off = toBlender(origin.clone().addScaledVector(dir, 4.2).addScaledVector(side, 0.12));
  assert.ok(Math.abs(controlOffset(c, [2300, 900], 3840, 2160, off)! - 0.12) < 1e-9);
  const behind = toBlender(origin.clone().addScaledVector(dir, -2));
  assert.equal(controlOffset(c, [2300, 900], 3840, 2160, behind), null);
});

test("a circular control (its model point is the source pixel's cast) fails; one a few mm off, or whose ray misses, doesn't", () => {
  assert.equal(circularControl([1.2, -3.4, 0.85], [1.2, -3.4, 0.85]), true);
  assert.equal(circularControl([1.2, -3.4, 0.85], [1.2004, -3.4003, 0.8502]), true, "0.5 mm: circular");
  assert.equal(circularControl([1.2, -3.4, 0.85], [1.203, -3.4, 0.85]), false, "3 mm: a real control");
  assert.equal(circularControl([1.2, -3.4, 0.85], null), false, "the ray misses the node: not circular");
});

test("a footprint of one point (or one repeated) is still fitted: a lone point is its own hull", () => {
  const one = [new Vector2(0.4, -0.2), new Vector2(0.4, -0.2), new Vector2(0.4, -0.2)];
  assert.equal(hull(one).length, 1);
  const t = fitFootprint(hull(one), [new Vector2(0.9, 0.1), new Vector2(0.7, 0.3), new Vector2(0.8, 0.2)]);
  assert.ok(t.distanceTo(new Vector2(0.4, 0.4)) < 1e-6, `${t.toArray()}`);
  assert.equal(hull([new Vector2(0, 0), new Vector2(1, 0)]).length, 2);
});

test("a split piece's footprint is its plan hull, not its box: an oblique thin wall in place fits at 0, its box didn't", () => {
  // A wall 3 m long, 9 cm thick, turned 35° in plan, standing on the floor (y 0..2.8); the contacts are points on its base.
  const ang = (35 * Math.PI) / 180, dir = new Vector2(Math.cos(ang), Math.sin(ang)), nrm = new Vector2(-dir.y, dir.x);
  const corners = [[-1.5, -0.045], [1.5, -0.045], [1.5, 0.045], [-1.5, 0.045]].map(([a, b]) => dir.clone().multiplyScalar(a).addScaledVector(nrm, b));
  const lo = [Math.min(...corners.map((c) => c.x)), 0, Math.min(...corners.map((c) => c.y))], hi = [Math.max(...corners.map((c) => c.x)), 2.8, Math.max(...corners.map((c) => c.y))];
  const contacts = [-1.2, -0.4, 0.4, 1.2].map((a) => dir.clone().multiplyScalar(a).addScaledVector(nrm, 0.045)); // the base points, the wall's face
  const fit = (pts: Vector3[]) => fitFootprint(hull(pts.filter((p) => p.y < 0.1).map((p) => new Vector2(p.x, p.z))), contacts).length();
  const withHull = piecePoints({ lo, hi, hull: corners.map((c) => [c.x, c.y]) }), boxOnly = piecePoints({ lo, hi });
  assert.equal(withHull.boxOnly, false);
  assert.equal(boxOnly.boxOnly, true);
  assert.ok(fit(withHull.pts) < 0.005, `hull: ${fit(withHull.pts)}`);
  assert.ok(fit(boxOnly.pts) > 0.2, `box: ${fit(boxOnly.pts)} (the inflation the hull removes)`);
});

// The baseline ratchet (the review, 2 Dec): every known failure listed passes; anything new, or worse by over 5 cm / 5°,
// fails; a labelling or process fault can never be listed; a malformed baseline is refused.
const F = (camera: string, object: string, kind: Failure["kind"], value: number | null): Failure => ({ camera, object, kind, value, text: `${camera}: ${object}: ${kind} ${value ?? ""}` });
const base = (known: unknown[]) => readBaseline({ known });
const K = { class: "model-error", owner: "audit-d", release: "r10" };
const known = base([
  { camera: "2037", object: "drive-fence-2", kind: "offset", value: 23.4, ...K },
  { camera: "2042-f93", object: "(controls)", kind: "re-solve", value: 60.2, ...K, class: "re-solve", owner: "audit-g" },
  { camera: "2051-f195", object: "stage-gate", kind: "turned", value: 96, ...K, class: "state", owner: "audit-g", note: "open ~106° in the frame" },
  { camera: "2053", object: "missing:hook", kind: "missing", value: null, ...K },
]);

test("ratchet: every current failure listed and none worse passes; drift within 5 cm / 5° either way is the same failure", () => {
  const r = ratchet([F("2037", "drive-fence-2", "offset", 27.9), F("2042-f93", "(controls)", "re-solve", 56), F("2051-f195", "stage-gate", "turned", 100.9), F("2053", "missing:hook", "missing", null)], known);
  assert.equal(r.ok, true);
  assert.equal(r.known, 4);
  assert.deepEqual([r.fresh.length, r.worse.length, r.improved.length, r.resolved.length], [0, 0, 0, 0]);
});

test("ratchet: a failure the baseline doesn't list fails, and so does the same object failing another way", () => {
  const r = ratchet([F("2037", "drive-fence-2", "offset", 23.4), F("2037", "drive-fence-3", "offset", 12), F("2037", "drive-fence-2", "turned", 14)], known);
  assert.equal(r.ok, false);
  assert.deepEqual(r.fresh.map((f) => `${f.object}/${f.kind}`), ["drive-fence-3/offset", "drive-fence-2/turned"]);
});

test("ratchet: worse by over 5 cm (or 5°) fails; better by over 5 is reported to tighten; a listed failure gone is reported resolved", () => {
  const worse = ratchet([F("2037", "drive-fence-2", "offset", 28.5)], known);
  assert.equal(worse.ok, false);
  assert.equal(worse.worse[0].listed, 23.4);
  assert.equal(ratchet([F("2051-f195", "stage-gate", "turned", 101.5)], known).ok, false);
  const better = ratchet([F("2037", "drive-fence-2", "offset", 17)], known);
  assert.equal(better.ok, true);
  assert.equal(better.improved.length, 1);
  assert.deepEqual(better.resolved.map((k) => k.camera).sort(), ["2042-f93", "2051-f195", "2053"]);
});

test("ratchet: labelling and process faults are never listable; a baseline missing a field, mis-classed or listing a key twice is refused", () => {
  assert.throws(() => base([{ camera: "2037", object: "x", kind: "not-labelled", value: null, ...K }]), /can't be listed/);
  assert.throws(() => base([{ camera: "2037", object: "x", kind: "stale", value: null, ...K }]), /can't be listed/);
  assert.throws(() => base([{ camera: "2037", object: "x", kind: "offset", value: 12, ...K, owner: "" }]), /no owner/);
  assert.throws(() => base([{ camera: "2037", object: "x", kind: "offset", value: 12, ...K, class: "fine" }]), /class "fine"/);
  assert.throws(() => base([{ camera: "2037", object: "x", kind: "offset", ...K }]), /needs its measured value/);
  assert.throws(() => base([{ camera: "2037", object: "x", kind: "offset", value: 12, ...K }, { camera: "2037", object: "x", kind: "offset", value: 13, ...K }]), /listed twice/);
  assert.throws(() => readBaseline([]), /known/);
  // A failure of a kind no baseline can list always fails the gate.
  assert.equal(ratchet([F("2037", "x", "not-labelled", null)], known).ok, false);
});

test("label files: a camera's own; never excluded.json or a baseline (known-*.json)", () => {
  assert.deepEqual(["2037.json", "excluded.json", "known-r9-gd.json", "known-r9-se.json", "st-2040-tail.json", "notes.md"].filter(isLabelFile), ["2037.json", "st-2040-tail.json"]);
});

// Placed objects recorded piece by piece (release 10, the review): each visible piece on its own hull.

test("nearestPiece: the outline a point lies in, else the nearest", () => {
  const a = [[0, 0], [1, 0], [1, 1], [0, 1]], b = [[4, 0], [5, 0], [5, 1], [4, 1]];
  assert.equal(nearestPiece([4.5, 0.5], [a, b]), 1);
  assert.equal(nearestPiece([1.4, 0.5], [a, b]), 0);
  assert.equal(nearestPiece([3.2, 0.5], [a, b]), 1);
});

test("a compound object: a hidden piece is skipped (the visible one passes); two visible with one off fails, naming that piece", () => {
  const square = (x0: number) => ({ lo: [x0, 0, 0], hi: [x0 + 1, 0.8, 1], hull: [[x0, 0], [x0 + 1, 0], [x0 + 1, 1], [x0, 1]] });
  const pieces = [{ name: "yard-millstones", part: "yard", piece: 1, pieces: 2, world: square(0) }, { name: "yard-millstones", part: "yard", piece: 2, pieces: 2, world: square(4) }];
  const up = new Vector3(0, 1, 0);
  // The contacts: each stone's feet on the ground. Stone 1 where the model has it; stone 2 seen 0.3 m further along +x.
  const feet = (x0: number) => [[x0, 0], [x0 + 1, 0], [x0 + 1, 1], [x0, 1]].map(([x, z]) => ({ p: new Vector3(x, 0, z), n: up }));
  const hits = [...feet(0), ...feet(4.3)];
  // Stone 2 hidden in this view: only stone 1 judged, and it passes; stone 2's contacts are never lent to stone 1.
  const hidden = judgePieces("yard-millstones", pieces, [{ name: "yard-millstones", piece: 1, share: 0.02 }, { name: "yard-millstones", piece: 2, share: 0 }], hits, 0.1);
  assert.deepEqual(hidden.verdicts.map((v) => [v.piece, v.verdict]), [[1, "ok"]]);
  assert.ok(hidden.verdicts[0].offsetCm! < 1, String(hidden.verdicts[0].offsetCm));
  // Both visible: stone 2 fails by its own 30 cm, named; stone 1 still passes.
  const both = judgePieces("yard-millstones", pieces, [{ name: "yard-millstones", piece: 1, share: 0.02 }, { name: "yard-millstones", piece: 2, share: 0.01 }], hits, 0.1);
  assert.deepEqual(both.verdicts.map((v) => [v.piece, v.of, v.verdict]), [[1, 2, "ok"], [2, 2, "FAIL"]]);
  assert.ok(Math.abs(both.verdicts[1].offsetCm! - 30) < 1, String(both.verdicts[1].offsetCm));
});

test("the outline pass's guard: every obj:* node is outlined or reasoned out in not-placed.json; a part can't silently drop out", () => {
  const nodes = ["railing-stage-c0-c1", "ext-yard-millstones-1", "prop-gf-ceiling-lamps", "drive-broom-1"];
  // The 2 Dec gap: the stage and the yard (structure parts) skipped whole, their objects with them.
  const skippedParts = outlineGaps(nodes, new Set(["prop-gf-ceiling-lamps", "drive-broom-1"]), {});
  assert.equal(skippedParts.length, 2);
  assert.match(skippedParts.join("; "), /obj:railing-stage-c0-c1: in the model, but not in the outline pass/);
  assert.deepEqual(outlineGaps(nodes, new Set(nodes), {}), []);
  // An explicit, reasoned skip passes; one without a reason, or for a name the model doesn't have, doesn't.
  assert.deepEqual(outlineGaps(nodes, new Set(nodes.slice(1)), { "railing-stage-c0-c1": "the stage's own rail, judged as structure" }), []);
  assert.match(outlineGaps(nodes, new Set(nodes.slice(1)), { "railing-stage-c0-c1": " " }).join("; "), /has no reason/);
  assert.match(outlineGaps(nodes, new Set(nodes), { ghost: "gone" }).join("; "), /obj:ghost isn't in the model/);
});

test("stateDiffers: a moving part in another state isn't judged on its position, with its reason; anything else, or no reason, is refused", () => {
  assert.equal(stateDiffersProblem("stage-gate", "open ~106° in the frame, the model at rest", true), null);
  assert.equal(stateDiffersProblem("obj:door-flat-2", "the leaf open ~160° toward the thatch eave", false), null);
  assert.equal(stateDiffersProblem("obj:ext-wsw-window-shutter-1", "shutter folded back", false), null);
  assert.match(stateDiffersProblem("obj:ext-yard-millstones-1", "it moved", false)!, /moving parts .* only/);
  assert.match(stateDiffersProblem("obj:door-flat-2", "  ", false)!, /needs its reason/);
  assert.match(stateDiffersProblem("stage-gate", undefined, true)!, /needs its reason/);
});

test("a stage gate posed at the angle (its label's swingDeg, through its hinge) passes; the same gate left closed fails", async () => {
  const { BoxGeometry, Group, Mesh } = await import("three");
  const { Swings } = await import("../../src/model/swings.ts");
  // A hinged leaf: its origin at the hinge, local +Y up, 1.2 m long along +x at rest (closed), opening 110° about +Y.
  const hinge = new Group(); hinge.userData.gate = { open_deg: 110 };
  const g = new BoxGeometry(1.2, 1, 0.04); g.translate(0.6, 0.5, 0);
  const leaf = new Mesh(g); hinge.add(leaf);
  const swings = new Swings({ parts: new Map([["stage-gate", hinge]]) } as never);
  const footAt = () => { hinge.updateMatrixWorld(true); const P = leaf.geometry.attributes.position, out: Vector3[] = []; for (let i = 0; i < P.count; i++) out.push(new Vector3().fromBufferAttribute(P, i).applyMatrix4(leaf.matrixWorld)); return out; };
  // The frame: the gate open 106°. The contacts are the leaf's bottom corners there, on the deck.
  swings.setDeg("stage-gate", 106);
  const up = new Vector3(0, 1, 0);
  const his = footAt().filter((p) => p.y < 0.01).map((p) => ({ p, n: up }));
  // The gate's pose from the label: swingDeg 106 → the hinge turned the way open_deg turns it.
  const { swings: pose, problems } = gateSwingsOf([{ id: "stage-gate", swingDeg: 106 }], () => 110);
  assert.deepEqual(problems, []);
  swings.setDeg("stage-gate", pose["stage-gate"]);
  assert.ok(fitOn(footAt(), his).offM < 0.01, "posed as the frame: on the contacts");
  swings.setDeg("stage-gate", 0); // left closed
  assert.ok(fitOn(footAt(), his).offM > 0.3, `closed: ${fitOn(footAt(), his).offM.toFixed(2)} m off`);
  // Only on a hinged gate, and within its swing.
  assert.match(gateSwingsOf([{ id: "obj:door-flat-2", swingDeg: 90 }], () => NaN).problems[0], /hinged stage gates/);
  assert.match(gateSwingsOf([{ id: "stage-gate", swingDeg: 140 }], () => 110).problems[0], /outside its swing/);
  assert.deepEqual(gateSwingsOf([{ id: "part:stage-gate-se", swingDeg: 30 }], () => -95).swings, { "stage-gate-se": -30 });
});

test("an 'unseen' entry the model shows on over 2% of the frame is flagged for review; modelShows or a small share passes; extra: is a listable model error", () => {
  const shares: Record<string, number> = { "guardrail-stage-door": 0.17, "lantern-drive-1": 0.004, "red-room": 0.44 };
  const shareOf = (n: string) => shares[n] ?? 0;
  const flagged = unseenToReview([
    { id: "obj:guardrail-stage-door" },                                      // the model shows its posts; the frame doesn't
    { id: "obj:lantern-drive-1" },                                           // a glimpse: not prominent
    { id: "red-room", modelShows: "the camera looks through the viewing window; the wall is right there, its base occluded" },
  ], shareOf);
  assert.deepEqual(flagged.map((x) => x.id), ["obj:guardrail-stage-door"]);
  assert.ok(Math.abs(flagged[0].share - 0.17) < 1e-9);
  assert.deepEqual(unseenToReview([{ id: "red-room", modelShows: " " }], shareOf).map((x) => x.id), ["red-room"], "an empty modelShows is no reason");
  // "extra:" (the model shows what the frame doesn't) is a model error a baseline may list, valueless like "missing:".
  const known = readBaseline({ known: [{ camera: "st-2046-thatch", object: "obj:stage-weeg-red-eye-plate-1", kind: "extra", value: null, class: "model-error", owner: "audit-g", release: "r10" }] });
  assert.equal(known[0].kind, "extra");
  assert.equal(ratchet([{ camera: "st-2046-thatch", object: "obj:stage-weeg-red-eye-plate-1", kind: "extra", value: null, text: "x" }], known).ok, true);
});

test("a camera's labels name their objects whatever the prefix: obj:, bare, extra:obj: (an extra: label never also reads 'not labelled')", () => {
  const names = labelledNames([{ id: "obj:drive-fence-1" }, { id: "red-room" }, { id: "extra:obj:guardrail-stage-door" }, { id: "missing:hook" }]);
  assert.ok(names.has("drive-fence-1") && names.has("red-room") && names.has("guardrail-stage-door"));
  assert.ok(!names.has("extra:obj:guardrail-stage-door"));
});

test("a baseline counts only on the pack it was measured on: another pack, or none named, is refused", () => {
  const sha = "2a76a80286f092dd0cddfe9036e79415e32ac15245410000000000000000000a";
  assert.equal(baselinePackProblem("2a76a802", sha), null);
  assert.equal(baselinePackProblem(sha, sha), null);
  assert.match(baselinePackProblem("8be59689", sha)!, /measured on pack 8be59689, and this model is 2a76a802: rebuild it/);
  assert.match(baselinePackProblem(undefined, sha)!, /names no pack/);
  assert.match(baselinePackProblem("2a76", sha)!, /names no pack/, "too short to mean one model");
});

// st-2051-cap's and 2058's controls and judged contacts (the pixels) as labelled on 2 Dec (83a5e67), frozen here so the
// rule's test doesn't move when the audits re-pick them.
const SPREAD_CASES = {"st-2051-cap":{"controls":[[1115,635],[1745,748],[1320,480]],"contacts":[[1652,912],[1725,955],[1750,1088],[1670,1052],[925,1380],[1100,1365],[965,1690],[740,1735]]},"2058":{"controls":[[1212,2006],[3042,2006],[1832,1110],[2372,1054]],"contacts":[[1868,1244],[1900,1248],[1900,1306],[1868,1302],[2024,2480],[2122,2480],[2122,2718],[2024,2718],[1838,2548],[1918,2548],[1918,2612],[1838,2612],[2676,2554],[2746,2554],[2746,2640],[2676,2640],[926,2605],[1014,2605],[1014,2710],[926,2710],[3022,2838],[3105,2843],[3182,2838],[2260,2890],[2330,2890],[2395,2885],[1465,1972],[1525,1965],[1585,1957],[2025,1936],[2165,1936],[2310,1938],[2725,1964],[2805,1976],[2880,1988]]}} as Record<string, { controls: [number, number][]; contacts: [number, number][] }>;

test("controls that cluster are flagged: st-2051-cap (three on the cap ring, its labels below) is; 2058 (four spanning the stage) isn't", () => {
  const cap = controlSpread(SPREAD_CASES["st-2051-cap"].controls, SPREAD_CASES["st-2051-cap"].contacts)!;
  assert.ok(cap.share > SPREAD_SHARE, `st-2051-cap: ${cap.beyond} of ${cap.of} beyond`);
  const good = controlSpread(SPREAD_CASES["2058"].controls, SPREAD_CASES["2058"].contacts)!;
  assert.ok(good.share <= SPREAD_SHARE, `2058: ${good.beyond} of ${good.of} beyond`);
  // Re-picking fixes it: add one control among st-2051-cap's labels (the lowest window's sill) and they're in reach.
  const low = SPREAD_CASES["st-2051-cap"].contacts.reduce((a, p) => (p[1] > a[1] ? p : a));
  const repicked = controlSpread([...SPREAD_CASES["st-2051-cap"].controls, low], SPREAD_CASES["st-2051-cap"].contacts)!;
  assert.ok(repicked.share <= SPREAD_SHARE, `re-picked: ${repicked.beyond} of ${repicked.of} beyond`);
  // Geometry: a contact inside the hull is in reach; one spread outside is the edge; a single control spans nothing.
  const sq: [number, number][] = [[0, 0], [100, 0], [100, 100], [0, 100]];
  assert.equal(controlSpread(sq, [[50, 50]])!.beyond, 0);
  assert.equal(controlSpread(sq, [[100 + 141, 50]])!.beyond, 0, "just inside one spread (141 px)");
  assert.equal(controlSpread(sq, [[100 + 145, 50]])!.beyond, 1);
  assert.equal(controlSpread([[10, 10]], [[12, 10]])!.beyond, 1);
  assert.equal(controlSpread(sq, []), null);
  // A baseline may list it (a camera fault, like a re-solve), with its share beyond in %.
  assert.equal(readBaseline({ pack: "x", known: [{ camera: "st-2051-cap", object: "(controls)", kind: "spread", value: 87.5, class: "re-solve", owner: "audit-g", release: "r10" }] })[0].kind, "spread");
});

test("blocked per object: only an object with a contact beyond the controls' reach is unverified; the rest are judged", () => {
  const sq: [number, number][] = [[0, 0], [100, 0], [100, 100], [0, 100]]; // spread 141 px
  assert.equal(beyondReach(sq, [[10, 10], [90, 20], [50, 150]]), false, "within one spread below");
  assert.equal(beyondReach(sq, [[10, 10], [90, 20], [50, 300]]), true, "one contact 200 px out");
  assert.equal(beyondReach([], [[50, 300]]), false, "no controls fails on its own, not here");
  // st-2051-cap (frozen): its window contacts beyond the cap ring's reach are unverified, any within it judged.
  const cap = SPREAD_CASES["st-2051-cap"], { reachOf } = controlReach(cap.controls);
  const near = cap.contacts.filter((p) => reachOf(p) <= SPREAD_REACH), far = cap.contacts.filter((p) => reachOf(p) > SPREAD_REACH);
  assert.equal(beyondReach(cap.controls, near), false);
  assert.equal(beyondReach(cap.controls, far), true);
});

test("a listed entry the gate couldn't judge is 'unverified', not 'resolved' (blocking never looks like fixing), pieces included", () => {
  const known = readBaseline({ pack: "x", known: [
    { camera: "st-2051-cap", object: "obj:window-thatch-flat-2", kind: "offset", value: 77, class: "model-error", owner: "audit-g", release: "r10" },
    { camera: "gf-2053-runners-se", object: "obj:board-gf-south-gallery piece 3", kind: "offset", value: 23.6, class: "model-error", owner: "audit-d", release: "r10" },
    { camera: "2058", object: "obj:ext-outhouse", kind: "offset", value: 48.4, class: "model-error", owner: "audit-g", release: "r10" },
  ] });
  const rt = ratchet([], known, [
    { camera: "st-2051-cap", object: "obj:window-thatch-flat-2", why: "camera reach" },
    { camera: "gf-2053-runners-se", object: "obj:board-gf-south-gallery", why: "camera re-solve" },
  ]);
  assert.deepEqual(rt.unverified.map((k) => [k.object, k.why]), [["obj:window-thatch-flat-2", "camera reach"], ["obj:board-gf-south-gallery piece 3", "camera re-solve"]]);
  assert.deepEqual(rt.resolved.map((k) => k.object), ["obj:ext-outhouse"], "only a judged object that no longer fails is resolved");
  assert.equal(rt.ok, true, "unverified is counted on its own; it doesn't fail the ratchet");
});

test("a control that rides a turning part is measured for its phase travel: a wheel's rim moves, its axis and static structure don't", async () => {
  const { Box3, Vector3: V } = await import("three");
  const { readFileSync } = await import("node:fs");
  const { buildModel } = await import("../clash/analyze.ts");
  const { buildStandin } = await import("../../src/model/standin.ts");
  const spec = JSON.parse(readFileSync(new URL("../../../spec/drive.json", import.meta.url), "utf8"));
  const model = buildModel(buildStandin(), spec, "standin");
  const at = { sailDeg: 0, capYawDeg: 0, label: "test" };
  const blender = (g: InstanceType<typeof V>) => [g.x, -g.z, g.y];
  const wheel = model.mill.parts.get("cam-wheel")!, box = new Box3().setFromObject(wheel);
  const rim = blender(new V(box.max.x, (box.min.y + box.max.y) / 2, box.max.z));
  assert.ok(phaseTravel(model, "part:cam-wheel", rim, at) > PHASE_FREE_M, "a point on the cam wheel's rim moves with the phase");
  const shaft = model.mill.parts.get("camshaft")!;
  const axis = blender(shaft.getWorldPosition(new V()));
  assert.ok(phaseTravel(model, "part:camshaft", axis, at) < 0.001, "its shaft's axis doesn't");
  const base = model.mill.parts.get("base")!, b2 = new Box3().setFromObject(base);
  assert.equal(phaseTravel(model, "part:base", blender(b2.max), at), 0, "static structure");
  const cap = model.mill.parts.get("cap");
  if (cap) assert.equal(phaseTravel(model, "part:cap", blender(new Box3().setFromObject(cap).max), at), 0, "the cap's yaw is the camera's state");
});

test("a control's model point the model hides from the camera is reported (not its own shaft, not a turning part); a visible one isn't", async () => {
  const { Box3, Vector3: V } = await import("three");
  const { readFileSync } = await import("node:fs");
  const { buildModel, setState } = await import("../clash/analyze.ts");
  const { buildStandin } = await import("../../src/model/standin.ts");
  const spec = JSON.parse(readFileSync(new URL("../../../spec/drive.json", import.meta.url), "utf8"));
  const model = buildModel(buildStandin(), spec, "standin");
  setState(model, { sailDeg: 0, capYawDeg: 0, label: "test" });
  const blender = (g: InstanceType<typeof V>) => [g.x, -g.z, g.y];
  const base = model.mill.parts.get("base")!, bb = new Box3().setFromObject(base), centre = bb.getCenter(new V());
  // A camera well outside the base, level with its middle, looking at it.
  const eye = new V(centre.x + (bb.max.x - bb.min.x) * 3, centre.y, centre.z);
  const cam = { pos: blender(eye) as [number, number, number], ypr: [0, 0, 0] as [number, number, number], f_mm: 24, aspect: 16 / 9, rms_px: 1, capYawDeg: 0, sailDeg: 0 };
  const near = blender(new V(bb.max.x, centre.y, centre.z));                     // the base's wall facing the camera
  const far = blender(new V(bb.min.x - 0.5, centre.y, centre.z));                 // behind the base
  assert.equal(hiddenBy(model, cam, "part:base", near), null, "on the facing wall: visible");
  const floor = [...model.mill.parts.keys()].find((id) => /^floor-\d$/.test(id) || id === "ground");
  const h = hiddenBy(model, cam, floor ? `part:${floor}` : "part:stage", far);
  assert.ok(h && h.inFrontM > HIDDEN_M, `behind the base: hidden (${JSON.stringify(h)})`);
  assert.equal(hiddenBy(model, cam, "part:base", blender(centre)), null, "inside its own node (a shaft's axis): its own surface doesn't count");
});

test("an object cast onto itself is refused; a hanging one is judged by its features (the pixel against the model's point), not circularly", () => {
  assert.match(selfCastProblem("obj:lantern-drive-2", "obj:lantern-drive-2")!, /cast onto the object itself/);
  assert.match(selfCastProblem("obj:lantern-drive-2", "lantern-drive-2")!, /cast onto the object itself/);
  assert.equal(selfCastProblem("obj:lantern-drive-2", "part:floor-2"), null);
  // A camera 1.5 m up looking north; a lantern 5 m ahead. The lantern's corners; the model's hangs 25 cm lower.
  const cam = { pos: [0, 0, 1.5] as [number, number, number], ypr: [0, 0, 0] as [number, number, number], f_mm: 24, aspect: 16 / 9, rms_px: 1, capYawDeg: 0, sailDeg: 0 };
  const W = 3840, H = 2160;
  const his3 = [[-0.1, 5, 2.0], [0.1, 5, 2.0], [-0.1, 5, 1.6], [0.1, 5, 1.6]];
  const low = his3.map(([x, y, z]) => [x, y, z - 0.25]);
  const feats = (model: number[][]) => his3.map((p, i) => ({ his: pixelOf(cam, p, W, H)!, model_xyz: model[i] as [number, number, number] }));
  const anywhere = () => true, never = () => null;
  const right = judgeFeatures(cam, W, H, feats(his3), anywhere, never);
  assert.ok(right.offM! < 0.001, `where the frame's is: ${right.offM}`);
  const hung = judgeFeatures(cam, W, H, feats(low), anywhere, never);
  assert.ok(Math.abs(hung.offM! - 0.25) < 0.01, `hanging 25 cm low: ${hung.offM}`);
  assert.ok(hung.off.y > 0.2, "move it up");
  // Circular (the model point is the pixel cast onto the object), off the object, or too few: refused, never ~0.
  const circ = judgeFeatures(cam, W, H, feats(low), anywhere, (px) => { const f = feats(low).find((x) => x.his === px || (x.his[0] === px[0] && x.his[1] === px[1])); return f ? f.model_xyz : null; });
  assert.equal(circ.offM, null);
  assert.match(circ.problems.join("; "), /circular/);
  const off = judgeFeatures(cam, W, H, feats(low), () => false, never);
  assert.equal(off.offM, null);
  assert.match(off.problems.join("; "), /off the object/);
  assert.equal(judgeFeatures(cam, W, H, feats(low).slice(0, 2), anywhere, never).offM, null, "two features are too few");
  // A lean (st-2040-deck-e's railing, 2 Dec): the feet where the frame's are, the tops 25 cm off. The object reads its worst
  // feature, never the median (which read the lean as ~0).
  const lean = judgeFeatures(cam, W, H, feats([his3[0], his3[1], low[2], low[3]]), anywhere, never);
  assert.ok(Math.abs(lean.offM! - 0.25) < 0.01, `leaning: worst ${lean.offM}`);
  assert.equal(lean.eachM.filter((m) => m < 0.001).length, 2, "two features where the frame's are");
});

test("contacts that land on the object through its containing surface: flush (within 5 cm) kept, proud refused with how far", () => {
  assert.equal(proudProblem("part:weeg", []), null, "none landed on the object");
  assert.equal(proudProblem("part:weeg", [0.01, 0.03, 0.049]), null, "a window flush in its wall");
  const railing = proudProblem("stage", [0.02, 0.33, 0.28]);
  assert.match(railing!, /^2 of its contacts land on the object itself up to 33 cm proud of stage/);
  assert.match(proudProblem("part:base", [Infinity])!, /far proud of part:base/, "nothing of the surface within 1 m");
});

test("a listed entry whose label the gate refused this run reads unverified (label refused), not resolved", () => {
  const known = readBaseline({ pack: "x", known: [{ camera: "st-2046-thatch", object: "obj:railing-stage-c7-c0", kind: "offset", value: 28.6, class: "model-error", owner: "audit-g", release: "r10" }] });
  const rt = ratchet([], known, [{ camera: "st-2046-thatch", object: "obj:railing-stage-c7-c0", why: "label refused" }]);
  assert.deepEqual(rt.unverified.map((k) => k.why), ["label refused"]);
  assert.equal(rt.resolved.length, 0);
});

test("features may name a merged prop's piece ('runner-barrier #6'): its points must lie on that piece, not a neighbour", async () => {
  const { Box3, Vector3: V } = await import("three");
  const sheet = [
    { name: "runner-barrier #2", part: "runner-barrier", world: { lo: [-1.07, 0.47, 1.71], hi: [-0.35, 0.81, 3.5] } },
    { name: "runner-barrier #6", part: "runner-barrier", world: { lo: [0.4, 0, 2.0], hi: [0.46, 0.86, 2.06] } },
    { name: "lantern-drive-1", part: "base", world: { lo: [0, 3, 0], hi: [0.2, 3.4, 0.2] } },
  ];
  const six = pieceOf("obj:runner-barrier #6", sheet)!;
  assert.equal(six.part, "runner-barrier");
  assert.equal(pieceOf("runner-barrier #6", sheet)?.name, "runner-barrier #6");
  assert.equal(pieceOf("obj:lantern-drive-1", sheet), null, "a node's own label isn't a piece");
  assert.equal(pieceOf("obj:runner-barrier #9", sheet), null, "no such piece");
  // The gate's on-object test for a piece: its own box (2 cm slack), so a point on #6 counts and one on #2 doesn't.
  const box = new Box3().setFromPoints(piecePoints(six.world).pts).expandByScalar(FEATURE_ON_OBJECT_M);
  assert.ok(box.containsPoint(new V(0.43, 0.86, 2.03)), "#6's post top");
  assert.ok(!box.containsPoint(new V(-0.7, 0.81, 2.6)), "#2's rail");
});

test("an object's move between packs carries its feature points: rigid (a shift and a turn about the vertical) exactly; changed geometry approximately", async () => {
  const { Vector3: V } = await import("three");
  // A board's corners (glTF), then turned round (180°) and lifted 0.68 m, shifted: release 10's exit board.
  const a = [new V(0, 1, 0), new V(0.6, 1, 0), new V(0.6, 1.3, 0.05), new V(0, 1.3, 0.05), new V(0.3, 1.15, 0.02)];
  const turn = (p: InstanceType<typeof V>) => new V(-p.x, p.y, -p.z).add(new V(2, 0.68, -1));
  const b = a.map(turn);
  const x = rigidTransfer(a, b);
  assert.equal(x.exact, true);
  assert.ok(x.map(new V(0.45, 1.2, 0.03)).distanceTo(turn(new V(0.45, 1.2, 0.03))) < 1e-6, "a point on it lands where it moved to");
  // Its geometry changed (a wider leaf): carried by its box's shift, approximate.
  const y = rigidTransfer(a, [...b, new V(2.4, 1.68, -1)]);
  assert.equal(y.exact, false);
});

test("a point on a reshaped part is carried by how the geometry round it moved: one exact release move, else a re-pick", async () => {
  const { localShift } = await import("./check.ts");
  const { Vector3: V } = await import("three");
  // A wall (glTF, y up): a lower patch and an upper one, 10 cm grids. The re-stack raises the lower by 0.50 and the upper
  // by 1.59 and stretches the wall between them (more vertices: no whole-part rigid move).
  const grid = (y0: number) => { const out = []; for (let i = 0; i < 5; i++) for (let j = 0; j < 4; j++) out.push(new V(i * 0.1, y0 + j * 0.1, 0)); return out; };
  const lower = grid(0.2), upper = grid(3.0);
  const a = [...lower, ...upper];
  const b = [...lower.map((p) => p.clone().add(new V(0, 0.5, 0))), ...upper.map((p) => p.clone().add(new V(0, 1.59, 0))), ...grid(1.6), ...grid(2.4)];
  const moves = [new V(0, 0, 0), new V(0, 0.5, 0), new V(0, 1.59, 0)];
  const lo = localShift(new V(0.2, 0.3, 0), a, b, moves), hi = localShift(new V(0.2, 3.1, 0), a, b, moves);
  assert.ok("shift" in lo && Math.abs(lo.shift.y - 0.5) < 1e-9, JSON.stringify(lo));
  assert.ok("shift" in hi && Math.abs(hi.shift.y - 1.59) < 1e-9, JSON.stringify(hi));
  // A patch that moved by none of the release's moves (0.30) is a re-pick.
  const odd = localShift(new V(0.2, 0.3, 0), a, lower.map((p) => p.clone().add(new V(0, 0.3, 0))), moves);
  assert.ok("problem" in odd && /none of the release's moves/.test(odd.problem));
  // A repeating pattern (a 0.5 m period, taller than the patch) fits two moves: ambiguous, a re-pick.
  const tall: InstanceType<typeof V>[] = []; for (let i = 0; i < 5; i++) for (let j = 0; j < 40; j++) tall.push(new V(i * 0.1, j * 0.1, 0));
  const amb = localShift(new V(0.2, 1.0, 0), tall, tall, [new V(0, 0, 0), new V(0, 0.5, 0)]);
  assert.ok("problem" in amb && /repeating pattern/.test(amb.problem), JSON.stringify(amb));
  // Too few vertices round it to tell.
  const few = localShift(new V(5, 5, 5), a, b, moves);
  assert.ok("problem" in few && /too few vertices/.test(few.problem));
});

test("a feature's model point must lie on its object's surface on the pack scored (a stale point inside its box is refused)", async () => {
  const { Box3, Vector3: V } = await import("three");
  const { readFileSync } = await import("node:fs");
  const { buildModel, setState } = await import("../clash/analyze.ts");
  const { buildStandin } = await import("../../src/model/standin.ts");
  const spec = JSON.parse(readFileSync(new URL("../../../spec/drive.json", import.meta.url), "utf8"));
  const model = buildModel(buildStandin(), spec, "standin");
  setState(model, { sailDeg: 0, capYawDeg: 0, label: "test" });
  const base = model.mill.parts.get("base")!, bb = new Box3().setFromObject(base);
  let onWall = new V();
  base.traverse((o) => { const m = o as unknown as { isMesh?: boolean; geometry: { attributes: { position: unknown } }; matrixWorld: unknown }; if (m.isMesh && onWall.lengthSq() === 0) onWall = new V().fromBufferAttribute(m.geometry.attributes.position as never, 0).applyMatrix4(m.matrixWorld as never); });
  assert.ok(surfaceDistance(model, base, onWall, 0.1) <= FEATURE_ON_OBJECT_M, `on its wall: ${surfaceDistance(model, base, onWall, 0.1)}`);
  const inside = bb.getCenter(new V());
  assert.ok(bb.containsPoint(inside), "inside its box");
  assert.ok(surfaceDistance(model, base, inside, 0.1) > FEATURE_ON_OBJECT_M, "but metres from its surface: refused");
});

test("a features label names the pack its points were read on: another pack, or none named, is refused", () => {
  const sha = "6245b58f7d3f68a6ca5a05a33dde03c2fd45ac9080083f5b75b713547da4d22b";
  assert.equal(readOnProblem("6245b58f", sha), null);
  assert.equal(readOnProblem(sha, sha), null);
  assert.match(readOnProblem("2a76a802", sha)!, /read on pack 2a76a802, and this is 6245b58f: carry them \(tools\/placement\/reread-features\.ts\) or re-read them/);
  assert.match(readOnProblem(undefined, sha)!, /names no pack its feature points were read on/);
  assert.match(readOnProblem("6245", sha)!, /names no pack/, "too short to mean one model");
});

test("carrying a features label to a new pack: a rigid move carries its points, changed geometry asks for a re-pick", async () => {
  const { Vector3: V } = await import("three");
  const leaf = [new V(0, 0, 0), new V(0.9, 0, 0), new V(0.9, 2, 0), new V(0, 2, 0.04), new V(0.45, 1, 0.02)];
  const moved = leaf.map((p) => new V(p.x + 0.4, p.y + 0.1, p.z - 0.2));
  const feats = [{ his: [10, 20] as [number, number], model_xyz: [0.9, 0, 2] as [number, number, number] }]; // Blender: the leaf's top far corner (glTF 0.9, 2, 0)
  const c = carryFeatures(feats, leaf, moved);
  assert.ok(!("problem" in c));
  if (!("problem" in c)) {
    assert.deepEqual(c.features[0].model_xyz.map((v) => +v.toFixed(6)), [1.3, 0.2, 2.1], "moved with the leaf (Blender: x +0.4, y +0.2, z +0.1)");
    assert.equal(c.features[0].his, feats[0].his, "the pixel unchanged");
    assert.ok(Math.abs(c.shiftCm - Math.hypot(40, 10, 20)) < 0.2);
  }
  // A wider leaf (door-flat-2, release 9 -> 10): not a rigid move: re-pick.
  const wider = [...moved.slice(0, 4).map((p, i) => (i === 1 || i === 2 ? new V(p.x + 0.3, p.y, p.z) : p.clone())), moved[4]];
  assert.match((carryFeatures(feats, leaf, wider) as { problem: string }).problem, /geometry changed .* re-pick/);
});

test("a STRAY contact (beyond any plausible misplacement, or past the object along the ray) is refused; a real 30 cm misplacement is still measured", async () => {
  const { strayContact, STRAY_MIN_M } = await import("./check.ts");
  const { Box3: B, Vector3: V } = await import("three");
  // A shed door (glTF, y up): 1 m wide, 2 m tall, 5 cm thick, its foot on the ground at z = 0; the eye 6 m in front.
  const door = new B(new V(-0.5, 0, -0.025), new V(0.5, 2, 0.025)), eye = new V(0, 1.6, 6);
  // Release 11's trap: a contact whose ray went through the open doorway and met the shed wall 18 m behind.
  const wall = strayContact(door, new V(0.1, 0, -18), eye);
  assert.ok(wall && /m from the object/.test(wall), String(wall));
  // A contact at the door's foot, or 30 cm off it (what a door really misplaced 30 cm looks like): measured, not refused.
  assert.equal(strayContact(door, new V(0.2, 0, 0.02), eye), null);
  assert.equal(strayContact(door, new V(0.2, 0, 0.32), eye), null);
  assert.ok(STRAY_MIN_M >= 1);
  // A big object (a 6 m shed front): a hit within its size of its box but 1.5 m PAST it along the ray went through a gap.
  const front = new B(new V(-3, 0, -0.1), new V(3, 3, 0.1));
  const past = strayContact(front, new V(0, 0, -1.6), new V(0, 1.6, 6));
  assert.ok(past && /past the object along the ray/.test(past), String(past));
  assert.equal(strayContact(front, new V(0, 0, 0.3), new V(0, 1.6, 6)), null, "in front of it, 30 cm off: measured");
});

test("INCONSISTENT contacts are flagged per contact and still measured; contacts that agree on a real offset are not", async () => {
  const { inconsistentContacts } = await import("./check.ts");
  const { Vector3: V } = await import("three");
  // A post's base (glTF, y up): a 20 cm square footprint on the deck at y = 0, the object's points its corners top and foot.
  const pts: InstanceType<typeof V>[] = [];
  for (const [x, z] of [[0, 0], [0.2, 0], [0.2, 0.2], [0, 0.2]]) for (const y of [0, 1]) pts.push(new V(x, y, z));
  const up = new V(0, 1, 0), at = (x: number, z: number) => ({ p: new V(x, 0, z), n: up });
  // The contacts on the foot's edges, the whole post really 30 cm off along x: consistent, measured 30 cm, no flag.
  const shifted = [at(0.3, 0.1), at(0.5, 0.1), at(0.4, 0), at(0.4, 0.2)];
  const a = fitOn(pts, shifted);
  assert.ok(Math.abs(a.offM - 0.3) < 0.02, `offset ${a.offM.toFixed(3)}`);
  assert.ok(Math.max(...a.residualM) < 0.02);
  assert.equal(inconsistentContacts(a.residualM, 0.1), null);
  // Three on the foot, one picked 40 cm inward on the deck: flagged, with each contact's numbers, and still measured.
  const slipped = [at(0, 0.1), at(0.2, 0.1), at(0.1, 0), at(0.1, 0.6)];
  const b = fitOn(pts, slipped);
  assert.equal(b.eachM.length, 4);
  assert.ok(b.eachM[3] > 0.35, `the slipped one's own distance ${b.eachM[3].toFixed(2)}`);
  const flag = inconsistentContacts(b.residualM, 0.1);
  assert.ok(flag && /disagree/.test(flag) && /check the picks/.test(flag), String(flag));
  assert.ok(Number.isFinite(b.offM));
  // Large but equal residuals are contacts agreeing on an outline of another size (2058's north window), not a slip.
  assert.equal(inconsistentContacts([0.27, 0.27, 0.27, 0.27], 0.1), null);
  assert.match(String(inconsistentContacts([0.59, 0.16, 0.56, 0.13], 0.1)), /46 cm apart/);
});
