import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { BoxGeometry, Mesh, MeshBasicMaterial } from '../../app/node_modules/three/build/three.module.js';
import { frameCameras } from './cameras.mjs';
import { contactObservation, inventories, loadPlacementLabels } from './plan.mjs';
import { comparison, floorContact, nearestModelPoints, outline, section } from './geometry.mjs';

test('known wall from two solved cameras lands within 1 cm; model wall is 30 cm south', () => {
  // Independent pinhole fixture: zero pitch/roll, first camera faces north, second faces east.
  const ends = [
    [-1, 3, 0],
    [1, 3, 0]
  ];
  const fixtures = [
    {
      pos: [0, -3, 1.5],
      yaw: 0,
      uv: [
        [500 - 500 / 6, 375],
        [500 + 500 / 6, 375]
      ]
    },
    {
      pos: [-5, 2, 1.5],
      yaw: 90,
      uv: [
        [500 - 500 / 4, 250 + 750 / 4],
        [500 - 500 / 6, 375]
      ]
    }
  ];
  const all = [];
  for (const [i, { pos, yaw, uv }] of fixtures.entries()) {
    const c = {
      id: 'c' + i,
      clip: 'IMG_2053',
      time_s: i,
      width: 1000,
      height: 500,
      pos,
      ypr: [yaw, 0, 0],
      f_mm: 18,
      quality: { status: 'checked' }
    };
    const obs = contactObservation(
      c,
      { pixels: uv.map((p) => p.map((n) => n / 2)), image_size: [500, 250] },
      'test',
      (p) => floorContact(c, p, 0)
    );
    obs.world_xyz_m.forEach((p, j) => assert.ok(Math.hypot(...p.map((v, k) => v - ends[j][k])) < 0.01));
    all.push(...obs.world_xyz_m);
    assert.equal(floorContact(c, [500, 200], 0), null);
  }
  const mesh = new Mesh(new BoxGeometry(2, 2, 0.1), new MeshBasicMaterial());
  mesh.position.set(0, 1, -2.65);
  mesh.updateMatrixWorld(true);
  const shape = outline(mesh);
  assert.ok(section(shape.faces, 1).length >= 4);
  const d = comparison(all, nearestModelPoints(shape, all), shape.center);
  assert.equal(d.direction, 'N');
  assert.ok(Math.abs(d.offset_cm - 30) < 0.01);
});

test('drafts retain independent ids and boundaries; a reconciled floor supersedes both', (t) => {
  const root = mkdtempSync(join(tmpdir(), 'plan-test-'));
  t.after(() => rmSync(root, { recursive: true }));
  const doc = { items: [{ id: 'W', kind: 'wall' }], boundary: [{ wall: 'W', beyond: 'shop doors only' }] };
  for (const pass of ['a', 'b']) {
    const dir = join(root, 'spec/inventory', pass);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'stage.json'), JSON.stringify(doc));
  }
  assert.equal(inventories(root, 'stage').items.length, 2);
  writeFileSync(join(root, 'spec/inventory/stage.json'), JSON.stringify(doc));
  assert.equal(inventories(root, 'stage').boundary.length, 1);
  assert.equal(frameCameras([{ clip: 'IMG_2053', time_s: 6 }], 'IMG_2053.mov', 6.01).length, 0);
  assert.equal(frameCameras([{ clip: 'IMG_2053', time_s: null }], 'IMG_2053.mov', 0).length, 0);
});

test('an ordinal takes precedence when two exposures carry the same nominal seek time', () => {
  const cameras = [
    { clip: 'IMG_2053', time_s: 54.5, frame: 934 },
    { clip: 'IMG_2053', time_s: 54.54, frame: 935 }
  ];
  assert.equal(frameCameras(cameras, 'IMG_2053', 54.5, 935)[0].frame, 935);
  assert.equal(frameCameras(cameras, 'IMG_2053', 54.5, 936).length, 0);
});

test('track RADIAL lens with displaced principal point recovers a known floor contact', () => {
  const c = {
    width: 1000,
    height: 600,
    f_mm: 18,
    pos: [0, 0, 2],
    ypr: [0, 0, 0],
    camera_model: 'RADIAL',
    params: [500, 497, 304, 0.09, -0.035]
  };
  const u = 0.3,
    v = 0.4,
    r2 = u * u + v * v,
    rd = 1 + 0.09 * r2 - 0.035 * r2 * r2;
  const out = floorContact(c, [497 + 500 * u * rd - 0.5, 304 + 500 * v * rd - 0.5], 0);
  assert.ok(Math.hypot(out[0] - 1.5, out[1] - 5) < 1e-7);
});

test('loadPlacementLabels skips excluded.json and known-*.json ratchet baselines', (t) => {
  const dir = mkdtempSync(join(tmpdir(), 'plan-labels-test-'));
  t.after(() => rmSync(dir, { recursive: true }));
  writeFileSync(join(dir, 'excluded.json'), JSON.stringify({ 'cam-x': 'blurry' }));
  writeFileSync(join(dir, 'known-r9-gd.json'), JSON.stringify({ baseline: 'r9', items: [] }));
  writeFileSync(join(dir, 'known-r9-se.json'), JSON.stringify({ baseline: 'r9-se', items: [] }));
  writeFileSync(join(dir, '2053-f689.json'), JSON.stringify({ camera: '2053-f689', contacts: [] }));
  const map = loadPlacementLabels(dir);
  assert.deepEqual([...map.keys()], ['2053-f689']);
});
