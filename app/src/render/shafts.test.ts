// node --test src/render/shafts.test.ts : the window shafts stay inside their walls and show only from inside a room.
import { test } from "node:test";
import assert from "node:assert/strict";
import { Vector3 } from "three";
import { enclosed, portals, shaftGeometry } from "./shafts.ts";
import areas from "../../../blender/bake/areas.json" with { type: "json" };
import model from "../../../blender/dimensions.json" with { type: "json" };

const toG = (v: number[]) => new Vector3(v[0], v[2], -v[1]);

test("every window's shaft starts inside its wall: no vertex on the outside of the window's plane", () => {
  const list = portals();
  assert.ok(list.length > 0);
  const g = shaftGeometry(list, 2.6);
  assert.equal(g.pos.length / 3, list.length * 18); // three cards of two triangles each
  list.forEach((p, i) => {
    const at = toG(p.position_b), inward = toG(p.target_b).sub(at).setY(0).normalize();
    for (let k = i * 18; k < (i + 1) * 18; k++) {
      const v = new Vector3(g.pos[k * 3], g.pos[k * 3 + 1], g.pos[k * 3 + 2]);
      assert.ok(v.sub(at).dot(inward) > 0, `${p.id}: vertex ${k - i * 18} is ${v.dot(inward).toFixed(3)} m outside`);
    }
  });
});

test("ground-floor bake lights read floor 0 (no typed heights), and a keyed window light stands that far above it", () => {
  type Light = { id: string; above?: string; position_b: number[] };
  const lights = Object.values(areas.areas as Record<string, { window_portals?: Light[]; interior_lamps?: Light[] }>)
    .flatMap((a) => [...(a.window_portals ?? []), ...(a.interior_lamps ?? [])]);
  const floors: Record<string, number> = model.dims["floors.z"].value;
  // typed on purpose: the ENE shed window is measured from the yard, not from the floor behind it
  const yard = new Set(["shop_win_e1"]);
  const typed = lights.filter((l) => !l.above && l.position_b[2] < floors["floor-1"] && !yard.has(l.id));
  assert.deepEqual(typed.map((l) => l.id), []);
  const windows = Object.values(areas.areas as Record<string, { window_portals?: Light[] }>).flatMap((a) => a.window_portals ?? []);
  const out = portals(); // same order as the file
  assert.equal(out.length, windows.length);
  assert.ok(windows.some((l) => l.above === "floor-0"));
  windows.forEach((l, i) => assert.ok(Math.abs(out[i].position_b[2] - (l.above ? floors[l.above] : 0) - l.position_b[2]) < 1e-9, l.id));
});

test("enclosed: inside a room (even by an open door) yes; out on the open no", () => {
  // A 6 x 6 m room round the origin with a doorway to +x: a level ray meets a wall unless it leaves by the door.
  const hit = (p: Vector3, d: Vector3, far: number) => {
    let t = Infinity;
    for (const [axis, wall] of [["x", 3], ["x", -3], ["z", 3], ["z", -3]] as const) {
      const dv = d[axis], pv = p[axis];
      if (Math.abs(dv) < 1e-9) continue;
      const s = (wall - pv) / dv;
      if (s <= 0) continue;
      const at = p.clone().addScaledVector(d, s);
      const other = axis === "x" ? at.z : at.x;
      if (Math.abs(other) > 3) continue;
      if (axis === "x" && wall === 3 && Math.abs(at.z) < 0.5) continue; // the doorway
      t = Math.min(t, s);
    }
    return t <= far ? t : Infinity;
  };
  assert.equal(enclosed(new Vector3(0, 1.6, 0), hit), true);
  assert.equal(enclosed(new Vector3(0, 1.6, 0.2), hit), true);
  assert.equal(enclosed(new Vector3(20, 1.6, 0), hit), false); // out on the dyke: only the rays back at the room hit
});
