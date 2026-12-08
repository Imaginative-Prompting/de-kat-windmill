import assert from "node:assert/strict";
import { test } from "node:test";
import { BoxGeometry, Group, InstancedMesh, Matrix4, Mesh, MeshStandardMaterial, Vector3 } from "three";
import type { Mill } from "../model/mill.ts";
import { modelThatch } from "./thatch.ts";

test("cut ends follow exported reed faces, retain the doorway, and leave the distant LOD", () => {
  const part = new Group();
  const wall = new MeshStandardMaterial();
  wall.userData.library = { material: "exterior-projected", variant: "thatch-body" };
  for (const x of [-1.1, 1.1]) {
    const m = new Mesh(new BoxGeometry(1, 2.5, 0.1), wall);
    m.position.set(x, 9.45, 3.1);
    part.add(m);
  }
  const update = modelThatch({ parts: new Map([["thatch", part]]) } as unknown as Mill);
  const ends = part.children.find((o) => o.name === "cut reed bundles") as InstancedMesh;
  const hem = part.children.find((o) => o.name === "green net binding") as InstancedMesh;
  update(new Vector3(0, 9.2, 5), true);
  assert.ok(ends.visible && ends.count > 0);
  assert.ok(hem.visible && hem.count > 0);
  const m = new Matrix4(),
    point = new Vector3();
  for (let i = 0; i < ends.count; i++) {
    ends.getMatrixAt(i, m);
    assert.ok(Math.abs(point.setFromMatrixPosition(m).x) >= 0.6 - 1e-6, "stalk in the door opening");
  }
  update(new Vector3(0, 9.2, 18), true);
  assert.equal(ends.count, 0);
  assert.equal(hem.visible, false);
  update(new Vector3(0, 9.2, 5), false);
  assert.equal(ends.visible, false);
});

test("coursed lightmapped faces keep their three charts and a bounded physical offset", async () => {
  const { BufferGeometry, Float32BufferAttribute } = await import("three");
  const { courseGeometry } = await import("./reed-courses.ts");
  const source = new BufferGeometry();
  source.setAttribute("position", new Float32BufferAttribute([0, 8.2, 4, 1, 8.2, 4, 0, 9.2, 4], 3));
  source.setAttribute("uv", new Float32BufferAttribute([0, 0, 1, 0, 0, 1], 2));
  source.setAttribute("uv1", new Float32BufferAttribute([0.2, 0.3, 0.4, 0.3, 0.2, 0.5], 2));
  source.setAttribute("uv2", new Float32BufferAttribute([0, 0, 2, 0, 0, 2], 2));
  source.setIndex([0, 1, 2]);
  const near = courseGeometry(source, false);
  const p = near.attributes.position,
    uv = near.attributes.uv,
    light = near.attributes.uv1,
    grain = near.attributes.uv2;
  const delta = new Vector3();
  assert.ok(near.index!.count > 180);
  let min = Infinity,
    max = -Infinity;
  for (let i = 0; i < p.count; i++) {
    delta.fromBufferAttribute(near.attributes.reedOffset, i);
    const length = delta.length();
    min = Math.min(min, length);
    max = Math.max(max, length);
    assert.ok(Math.abs(p.getX(i) - delta.x - uv.getX(i)) < 0.00001);
    assert.ok(Math.abs(p.getY(i) - delta.y - 8.2 - uv.getY(i)) < 0.00001);
    assert.ok(Math.abs(light.getX(i) - (0.2 + 0.2 * uv.getX(i))) < 0.00001);
    assert.ok(Math.abs(grain.getY(i) - 2 * uv.getY(i)) < 0.00001);
  }
  assert.ok(max - min > 0.02 && max < 0.05);
  assert.equal(source.attributes.position.count, 3);
});

test("rendering a nearby course leaves picking on the original shell and restores its BVH", async () => {
  const { courseLod } = await import("./reed-courses.ts");
  const { Raycaster } = await import("three");
  const root = new Group(), material = new MeshStandardMaterial();
  material.userData.library = {material:"exterior-projected",variant:"thatch-body"};
  const flat = new BoxGeometry(1,1,0.2).translate(0,8.6,4);
  const mesh = new Mesh(flat,material);
  let queryGeometry;
  mesh.raycast = function(){queryGeometry = this.geometry;};
  root.add(mesh);
  root.updateMatrixWorld(true);
  const select = courseLod(root);
  const restore = select(new Vector3(0,9,6),true);
  assert.notEqual(mesh.geometry,flat);
  mesh.raycast(new Raycaster(),[]);
  assert.equal(queryGeometry,flat);
  assert.notEqual(mesh.geometry,flat);
  restore();
  assert.equal(mesh.geometry,flat);
  select(new Vector3(0,9,24),true);
  assert.equal(mesh.geometry,flat);
});

test("a dressed roll keeps its exported profile and continuous grain chart under close LOD", async () => {
  const { BufferGeometry, Float32BufferAttribute } = await import("three");
  const { courseGeometry, hasRolledEave } = await import("./reed-courses.ts");
  const { default: eave } = await import("../../../spec/eave-roll.json", { with: { type: "json" } });
  // the exported section on a flat: [height, radius, grain V] at P1..P7
  const radius = [4.460, 4.503, 4.526, 4.487, 4.393, 4.223, 4.102];
  const stations = Object.values(eave.stations).map((s, i) => [s.z, radius[i], s.v]);
  const shell = new BufferGeometry();
  const position: number[] = [], uv: number[] = [], triangles: number[] = [];
  for (const [i, [y, z, v]] of stations.entries()) {
    position.push(0, y, z, 0.28, y, z);
    uv.push(0, v, 0.175, v);
    if (i) {
      const j = 2 * i;
      triangles.push(j - 2, j - 1, j, j, j - 1, j + 1);
    }
  }
  shell.setAttribute("position", new Float32BufferAttribute(position, 3));
  shell.setAttribute("uv2", new Float32BufferAttribute(uv, 2));
  shell.setIndex(triangles);
  assert.ok(hasRolledEave(shell));
  const near = courseGeometry(shell, false);
  const grain = near.attributes.uv2, offset = near.attributes.reedOffset;
  const displacement = new Vector3();
  for (let i = 0; i < grain.count; i++) {
    displacement.fromBufferAttribute(offset, i);
    assert.ok(displacement.length() < 0.0041);
    assert.ok(Math.abs(displacement.y) < 1e-8);
    assert.ok(grain.getY(i) >= 1 && grain.getY(i) <= eave.stations.P7.v + 1e-6);
  }
  for (const [i, station] of stations.entries()) {
    assert.ok(Math.abs(grain.getY(2*i) - station[2]) < 1e-6);
  }
  shell.attributes.uv2.setY(8, 1);
  shell.attributes.uv2.setY(9, 1);
  assert.equal(hasRolledEave(shell), false);
});

test("the rolled eave's underside carries no cut ends: from just above its lip they'd hang under it", async () => {
  const { BufferGeometry, Float32BufferAttribute } = await import("three");
  const { default: eave } = await import("../../../spec/eave-roll.json", { with: { type: "json" } });
  const radius = [4.460, 4.503, 4.526, 4.487, 4.393, 4.223, 4.102];
  const position: number[] = [], uv: number[] = [], triangles: number[] = [];
  Object.values(eave.stations).forEach((s, i) => {
    position.push(-0.75, s.z, radius[i], 0.75, s.z, radius[i]);
    uv.push(0, s.v, 0.94, s.v);
    if (i) triangles.push(2 * i - 2, 2 * i, 2 * i - 1, 2 * i, 2 * i + 1, 2 * i - 1); // facing out
  });
  const shell = new BufferGeometry();
  shell.setAttribute("position", new Float32BufferAttribute(position, 3));
  shell.setAttribute("uv2", new Float32BufferAttribute(uv, 2));
  shell.setIndex(triangles);
  const material = new MeshStandardMaterial();
  material.userData.library = { material: "exterior-projected", variant: "thatch-body" };
  const part = new Group();
  part.add(new Mesh(shell, material));
  const update = modelThatch({ parts: new Map([["thatch", part]]) } as unknown as Mill);
  const ends = part.children.find((o) => o.name === "cut reed bundles") as InstancedMesh;
  update(new Vector3(0, 8.6, 5), true);
  assert.ok(ends.count > 0);
  const m = new Matrix4(), n = new Vector3();
  for (let i = 0; i < ends.count; i++) {
    ends.getMatrixAt(i, m);
    n.setFromMatrixColumn(m, 2).normalize();
    assert.ok(n.y > -0.5, `a cut end under the eave (its face's normal y ${n.y.toFixed(2)})`);
  }
});
