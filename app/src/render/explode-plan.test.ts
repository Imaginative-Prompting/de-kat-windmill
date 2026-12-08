import { test } from "node:test";
import assert from "node:assert/strict";
import { BIG_M, cut, islands, partition, type Corner, type Tri } from "./explode-cut.ts";
import { assign, cutsFor, drawsOf, FADES, fadeKey, flatNormal, flatOf, inDrawer, intoCapFrame, lightFade, offsetOf, opacityOf, placeOf, sideOf, VIEW_DEG, type Vec3 } from "./explode-plan.ts";
import { Matrix4, Vector3 } from "three";

const POSE = { windshaft: [0, -1, 0.2] as Vec3 };
const GROUPS = ["stay", "roof:l", "roof:r", "cap", "sails", "curb", "wallower", "floor-3", "floor-2", "drive", "chopper", "red-room", "shed:in", "shed:dry",
  ...Array.from({ length: 8 }, (_, i) => `thatch:${i}`), ...Array.from({ length: 8 }, (_, i) => `wall:${i}`), ...Array.from({ length: 8 }, (_, i) => `ring:${i}`), "shed:n", "shed:s", "shed:e", "shed:w"];
const AMOUNTS = Array.from({ length: 101 }, (_, i) => i / 100);

test("closed is exactly the mill as it stands: nothing moved, nothing faded, the bake's light", () => {
  for (const g of GROUPS) assert.deepEqual(offsetOf(g, 0, POSE), [0, 0, 0], g);
  assert.equal(opacityOf("shed", 0), 1);
  assert.equal(opacityOf("red-room", 0), 1);
  assert.equal(lightFade(0), 0);
});

test("nothing goes into the ground, nothing jumps, and what stays never moves", () => {
  for (const g of GROUPS) {
    let last: Vec3 = [0, 0, 0];
    for (const a of AMOUNTS) {
      const o = offsetOf(g, a, POSE);
      assert.ok(o[2] >= 0, `${g} sinks at ${a}`);
      assert.ok(Math.hypot(o[0] - last[0], o[1] - last[1], o[2] - last[2]) < 0.75, `${g} jumps at ${a}`);
      last = o;
      if (g === "stay" || g === "red-room" || g === "shed:in") assert.deepEqual(o, [0, 0, 0]);
    }
  }
});

test("each layer of the column goes further than the one under it, all the way", () => {
  const up = (g: string, a: number) => offsetOf(g, a, POSE)[2];
  for (const a of AMOUNTS) {
    for (const [above, below] of [["roof:l", "cap"], ["roof:r", "cap"], ["cap", "curb"], ["cap", "wallower"], ["floor-3", "floor-2"], ["floor-2", "drive"]]) {
      assert.ok(up(above, a) >= up(below, a) - 1e-9, `${below} catches ${above} at ${a}`);
    }
  }
  const open = ["drive", "floor-2", "floor-3", "wallower", "curb", "cap", "roof:l"].map((g) => up(g, 1));
  [2.5, 5.5, 8.5, 7.5, 9.5, 12.4, 12.62].forEach((v, i) => assert.ok(Math.abs(open[i] - v) < 1e-9, `layer ${i} ends at ${open[i]}, not ${v}`));
});

test("the eight sectors face out from the axis, each holding its own points, four to each side of the view", () => {
  const right = [Math.cos((VIEW_DEG + 90) * Math.PI / 180), Math.sin((VIEW_DEG + 90) * Math.PI / 180)];
  assert.deepEqual(Array.from({ length: 8 }, (_, i) => sideOf(i)).sort(), [-1, -1, -1, -1, 1, 1, 1, 1]);
  for (let i = 0; i < 8; i++) {
    const n = flatNormal(i);
    assert.equal(flatOf(n[0] * 4, n[1] * 4), i);
    for (const kind of ["wall", "thatch"]) {
      const o = offsetOf(`${kind}:${i}`, 1, POSE);
      assert.ok(o[0] * n[0] + o[1] * n[1] > 2, `${kind}:${i} doesn't go outward`);
      assert.ok((o[0] * right[0] + o[1] * right[1]) * sideOf(i) > 7, `${kind}:${i} doesn't go aside with its half`);
    }
  }
});

test("parts go to their groups", () => {
  assert.equal(assign(["sail-2", "sails", "windshaft", "cap"], [0, 0, 12]), "sails");
  assert.equal(assign(["brake-wheel", "windshaft", "cap"], [0, 0, 17]), "cap");
  assert.equal(assign(["cap-frame", "cap"], [0, 0, 17]), "cap");
  assert.equal(assign(["cap"], [0, 2, 19]), "roof:l");
  assert.equal(assign(["cap"], [0, -2, 19]), "roof:r");
  assert.equal(assign(["cap"], [-2.4, 1, 18]), "cap", "the back gable");
  assert.equal(assign(["cap"], [-2.5, 1, 18]), "cap", "the back gable");
  assert.equal(assign(["winding-wheel", "tail", "cap"], [0, 6, 9]), "cap");
  assert.match(assign(["weeg"], [8, -15, 9.8]), /^shed:[nsew]$/, "the shed's finial, which the weeg's node carries");
  assert.equal(assign(["chisel-3"], [-3, -1, 2]), "chopper");
  assert.equal(assign(["camshaft"], [-2, -1, 5.5]), "chopper");
  assert.equal(assign(["cam-wheel", "camshaft"], [-0.6, -0.3, 5.5]), "drive", "in mesh with the lower wallower");
  assert.equal(assign(["upright-shaft"], [0, 0, 10]), "drive");
  assert.equal(assign(["lantern", "upright-shaft"], [0, 0, 7.5]), "drive", "the lantern stays in the stone wheels' cogs");
  assert.equal(assign(["stone-wheel-n", "spindle-n"], [-0.7, 1.7, 7]), "drive");
  assert.equal(assign(["spindle-n"], [-0.7, 1.7, 3]), "stay");
  assert.equal(assign(["runner-n-1", "runner-frame-n", "spindle-n"], [-0.7, 2.3, 2]), "stay");
  assert.equal(assign(["wallower", "upright-shaft"], [0, 0, 16]), "wallower");
  assert.equal(assign(["weeg"], [20, 5, 0.4]), "stay", "the yard the weeg's node carries");
  assert.match(assign(["weeg"], [4.4, 0, 7.8]), /^thatch:\d$/, "the boarding under the thatch's hem");
  assert.match(assign(["weeg"], [4.4, 0, 3]), /^wall:\d$/);
  assert.match(assign(["weeg"], [6.5, 0, 7.5]), /^wall:\d$/, "on the stage");
  assert.match(assign(["ground-displays"], [3.3, -3.4, 1.4]), /^wall:\d$/, "against the wall");
  assert.equal(assign(["ground-displays"], [0.5, 1, 1.4]), "stay");
  assert.equal(assign(["drive-barrels"], [3, 0, 5.8]), "drive");
  assert.equal(assign(["drive-barrels"], [3, 0, 9.2]), "floor-2");
  assert.equal(fadeKey("shed:w"), "shed");
  assert.equal(fadeKey(assign(["drying-shed"], [1, -18, 2])), "shed");
  assert.equal(assign(["floor-2"], [-2.9, 1.8, 7.1]), "drive", "the landing at the stage door");
  assert.equal(assign(["floor-2"], [1, 1, 8.5]), "floor-2");
  assert.equal(assign(["floor-2"], [3.5, 1, 8.7]), "floor-2", "the planks");
  assert.equal(assign(["floor-2"], [-3, 2.9, 8.3]), "shed:in", "a beam's end through the boarding");
  assert.equal(assign(["cap"], [0, 2.9, 16.4]), "cap", "the roof's skirt");
  assert.equal(assign(["cap"], [3, 0.3, 17.8]), "cap", "the front under the windshaft's neck");
  assert.equal(assign(["cap"], [3, 1.5, 18]), "roof:l", "the front beside it opens");
  assert.equal(assign(["cap"], [3, -0.3, 19]), "roof:r", "the front over it opens");
  assert.equal(assign(["cap-frame", "cap"], [0, 2.5, 17.7]), "roof:l", "a middle rib");
  assert.equal(assign(["cap-frame", "cap"], [2, 1.5, 18.7]), "cap", "a gable rib");
  assert.match(assign(["shed"], [3, 6, 2]), /^ring:[0-7]$/, "the shed's wrap round the tower");
  assert.equal(fadeKey(assign(["shed"], [3, 6, 2])), "shed");
  assert.match(assign(["shed"], [12, -12, 2]), /^shed:[nsew]$/);
  assert.equal(fadeKey("wall:2"), "");
});

test("floor-1 gives up only the strip along the camshaft", () => {
  assert.equal(assign(["floor-1"], [-2.5, -1.1, 5]), "chopper");
  assert.equal(assign(["floor-1"], [2.5, 1.1, 5]), "drive");
  assert.equal(inDrawer(0, 0), false);
});

const area = (tri: Tri, P: [Vec3, Vec3, Vec3]) => {
  const at = (c: Corner) => [0, 1, 2].map((a) => c.w[0] * P[0][a] + c.w[1] * P[1][a] + c.w[2] * P[2][a]);
  const [a, b, c] = tri.map(at);
  const u = [0, 1, 2].map((i) => b[i] - a[i]), v = [0, 1, 2].map((i) => c[i] - a[i]);
  return Math.hypot(u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]) / 2;
};

test("cutting a triangle keeps all of it, in pieces that don't cross a plane", () => {
  const P: [Vec3, Vec3, Vec3] = [[-5, -4, 5], [6, -3, 5], [0.5, 5, 5]];
  const whole: Tri = [{ v: [0, 1, 2], w: [1, 0, 0] }, { v: [0, 1, 2], w: [0, 1, 0] }, { v: [0, 1, 2], w: [0, 0, 1] }];
  const cuts = cutsFor(["thatch"]);
  const pieces = cut(whole, P, cuts);
  assert.ok(pieces.length > 3);
  assert.ok(Math.abs(pieces.reduce((s, t) => s + area(t, P), 0) - area(whole, P)) < 1e-6);
  for (const t of pieces) for (const { n, d } of cuts) {
    const side = t.map((c) => [0, 1, 2].reduce((s, a) => s + n[a] * (c.w[0] * P[0][a] + c.w[1] * P[1][a] + c.w[2] * P[2][a]), 0) - d);
    assert.ok(side.every((v) => v >= -1e-5) || side.every((v) => v <= 1e-5));
  }
});

test("a small piece goes whole to one group; a big one is cut where its part says", () => {
  // Two quads: a small post at a sector's edge, and a long beam across several sectors.
  const quad = (x0: number, y0: number, x1: number, y1: number) => [x0, y0, 7.5, x1, y1, 7.5, x1, y1, 7.7, x0, y0, 7.7];
  const corner = (22.5 + 24.6) * (Math.PI / 180);
  const post = quad(4.4 * Math.cos(corner) - 0.1, 4.4 * Math.sin(corner), 4.4 * Math.cos(corner) + 0.1, 4.4 * Math.sin(corner));
  const beam = quad(-6, 4.5, 6, 4.5);
  assert.ok(Math.hypot(12, 0.2) > BIG_M);
  const index = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7];
  assert.equal(islands([...post, ...beam], index).length, 2);
  assert.equal(partition(post, index.slice(0, 6), ["stage"]).size, 1);
  assert.ok(partition(beam, index.slice(0, 6), ["stage"]).size >= 3);
});

test("a piece of the cap is told apart in the cap's own frame, whatever it has turned to", () => {
  for (const heading of [0, -101, 77]) {
    const h = heading * (Math.PI / 180);
    // 2 m ahead along the windshaft and 1 m to its left.
    const p = [2 * Math.cos(h) - Math.sin(h), 2 * Math.sin(h) + Math.cos(h), 18];
    intoCapFrame(p, h);
    assert.ok(Math.abs(p[0] - 2) < 1e-9 && Math.abs(p[1] - 1) < 1e-9 && p[2] === 18, `${heading}: ${p}`);
    // Open, each half's crown has swung away from the shaft, to its own side, and up with the cap.
    const ws: Vec3 = [Math.cos(h), Math.sin(h), 0];
    for (const [group, side] of [["roof:l", 1], ["roof:r", -1]] as const) {
      // A point of the half's crown, 0.5 m off the middle, in three's frame.
      const at = new Vector3(-Math.sin(h) * 0.5 * side, 19.3, -Math.cos(h) * 0.5 * side);
      const to = at.clone().applyMatrix4(placeOf(group, 1, { windshaft: ws }, new Matrix4()));
      const across = to.x * -Math.sin(h) + -to.z * Math.cos(h);
      assert.ok(across * side > 2.5, `${group} at ${heading}: the crown is ${across.toFixed(2)} off the shaft`);
      assert.ok(to.y > at.y + 11, `${group} at ${heading}: up with the cap`);
    }
  }
});

test("the shed is seen to slide before it fades, and is gone by 0.35", () => {
  const pose = { windshaft: [-0.18, -0.95, 0.26] as [number, number, number] };
  for (const a of [0, 0.05, 0.1, 0.17]) assert.equal(opacityOf("shed", a), 1, `solid at ${a}`);
  for (const a of [0.35, 0.5, 1]) assert.equal(opacityOf("shed", a), 0, `gone at ${a}`);
  for (const g of ["shed:s", "shed:e", "shed:dry"]) {
    const [x, y] = offsetOf(g, 0.17, pose);
    assert.ok(Math.hypot(x, y) > 2.5, `${g} has slid ${Math.hypot(x, y).toFixed(1)} m while still solid`);
    const [u, v] = offsetOf(g, 0.35, pose);
    assert.ok(Math.abs(Math.hypot(u, v) - 6) < 0.01, `${g} slides 6 m in all`);
  }
  for (let i = 0; i < 8; i++) assert.deepEqual(offsetOf(`ring:${i}`, 0.2, pose), offsetOf(`wall:${i}`, 0.2, pose));
});

test("what is still wholly there is one draw with the rest; part-way it is apart; gone it isn't drawn", () => {
  // A piece of one material: solid triangles, then the shed's, the Red Room's, the wall corners' ends.
  const runs = FADES.map((fade, slot) => ({ fade, slot, start: slot * 30, count: 30 }));
  assert.deepEqual(drawsOf(runs, 0, false), [{ start: 0, count: 120, materialIndex: 0 }]);
  assert.deepEqual(drawsOf(runs, 0.05, false), [{ start: 0, count: 60, materialIndex: 0 }, { start: 60, count: 30, materialIndex: 2 }, { start: 90, count: 30, materialIndex: 3 }]);
  assert.deepEqual(drawsOf(runs, 0.15, false), [{ start: 0, count: 60, materialIndex: 0 }, { start: 60, count: 30, materialIndex: 2 }]);
  assert.deepEqual(drawsOf(runs, 0.25, false), [{ start: 0, count: 30, materialIndex: 0 }, { start: 30, count: 30, materialIndex: 1 }]);
  assert.deepEqual(drawsOf(runs, 1, false), [{ start: 0, count: 30, materialIndex: 0 }]);
  // Glass is see-through of itself: what will fade wears the fading copy from the first, as it did on its own.
  assert.deepEqual(drawsOf(runs.slice(0, 2), 0.05, true), [{ start: 0, count: 30, materialIndex: 0 }, { start: 30, count: 30, materialIndex: 1 }]);
  // A mesh that isn't shown (a sail's other cloth) leaves a hole, not a wrong draw.
  const three = [0, 1, 2].map((i) => ({ fade: "", slot: 0, start: i * 30, count: 30 }));
  assert.deepEqual(drawsOf(three, 0.5, false, (i) => i !== 1), [{ start: 0, count: 30, materialIndex: 0 }, { start: 60, count: 30, materialIndex: 0 }]);
});

test("the fades are listed the last to go first, and the Red Room's walls are gone before the shed starts to fade", () => {
  const goneAt = (fade: string) => { for (let a = 0; a <= 1; a += 0.001) if (opacityOf(fade, a) <= 0.004) return a; return Infinity; };
  const order = FADES.slice(1).map(goneAt);
  assert.deepEqual(order, [...order].sort((x, y) => y - x), FADES.join(", "));
  for (let a = 0; a <= 1; a += 0.001) {
    const part = (fade: string) => opacityOf(fade, a) > 0.004 && opacityOf(fade, a) < 1;
    assert.ok(!(part("shed") && part("red-room")), `both see-through at ${a}`);
  }
});
