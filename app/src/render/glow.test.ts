// node --test src/render/glow.test.ts : a highlight's glow over stood-in meshes is one draw per moving group, lies
// exactly on the originals' triangles, and moves with its group.
import { test } from "node:test";
import assert from "node:assert/strict";
import { BoxGeometry, Group, Mesh, MeshBasicMaterial, Vector3 } from "three";
import type { Object3D } from "three";
import { glowMaterial, glowOverlays } from "./glow.ts";

function scene() {
  const root = new Group(), runner = new Group();
  runner.position.set(2, 1, 0); runner.rotation.y = 0.7;
  root.add(runner);
  const at = (parent: Object3D, x: number, y: number, z: number) => { const m = new Mesh(new BoxGeometry(0.5, 0.3, 0.2), new MeshBasicMaterial()); m.position.set(x, y, z); m.rotation.x = 0.3; parent.add(m); return m; };
  const still = [at(root, 0, 0, 0), at(root, 1, 0, -1), at(root, -2, 0.5, 1)];
  const moving = [at(runner, 0.2, 0, 0), at(runner, -0.4, 0.1, 0.3)];
  root.updateMatrixWorld(true);
  const anchorOf = (o: Object3D) => { for (let p: Object3D | null = o; p && p !== root; p = p.parent) if (p === runner) return runner; return root; };
  return { root, runner, still, moving, anchorOf };
}

test("one overlay per moving group, with every triangle of its members", () => {
  const { root, runner, still, moving, anchorOf } = scene();
  const overlays = glowOverlays([...still, ...moving], anchorOf, glowMaterial(0xe69f00, 0.3));
  assert.equal(overlays.length, 2);
  const onRoot = overlays.find((o) => o.parent === root)!, onRunner = overlays.find((o) => o.parent === runner)!;
  const tris = (ms: Mesh[]) => ms.reduce((n, m) => n + m.geometry.index!.count, 0);
  assert.equal(onRoot.geometry.index!.count, tris(still));
  assert.equal(onRunner.geometry.index!.count, tris(moving));
});

test("an overlay's vertices lie on its members' vertices, and it moves with its group", () => {
  const { root, runner, moving, anchorOf } = scene();
  const [overlay] = glowOverlays(moving, anchorOf, glowMaterial(0xe69f00, 0.3));
  const check = () => {
    root.updateMatrixWorld(true);
    let k = 0;
    for (const m of moving) {
      const p = m.geometry.attributes.position;
      for (let i = 0; i < p.count; i++, k++) {
        const want = new Vector3().fromBufferAttribute(p, i).applyMatrix4(m.matrixWorld);
        const got = new Vector3().fromBufferAttribute(overlay.geometry.attributes.position, k).applyMatrix4(overlay.matrixWorld);
        assert.ok(got.distanceTo(want) < 1e-5, `vertex ${k}: ${got.toArray()} vs ${want.toArray()}`);
      }
    }
  };
  check();
  runner.rotation.y += 1.1; runner.position.x += 0.5; // the runner turns on: the glow goes with it
  check();
});

test("the glow is light: additive, in front, never picked, never in the reflection", () => {
  const { still, anchorOf } = scene();
  const [o] = glowOverlays(still, anchorOf, glowMaterial(0xe69f00, 0.3));
  const mat = o.material as MeshBasicMaterial;
  assert.equal(mat.depthWrite, false);
  assert.equal(mat.polygonOffset, true);
  assert.ok(mat.polygonOffsetFactor < 0);
  assert.equal(o.userData.noReflect, true);
  const hits: unknown[] = [];
  o.raycast({} as never, hits as never);
  assert.equal(hits.length, 0);
});
