import test from 'node:test';
import assert from 'node:assert/strict';
import { matchInventories } from './reconcile.mjs';

const item = (id, kind, description, xy, frame) => ({
  id,
  kind,
  description,
  xy,
  evidence_frames: [{ clip: 'IMG_2053', time_s: 4, frame }],
  model: { status: 'present', node: null }
});

test('kind groups preserve a plaque when one pass calls it a sign and the other a board', () => {
  const a = [item('a1', 'sign', 'bilingual millstone weight plaque', [0, 2], 70)];
  const b = [
    item('b1', 'board', 'bilingual millstone weight plaque', [0.2, 2], 70),
    item('b2', 'board', 'other unrelated paint samples', [5, 2], 70)
  ];
  const r = matchInventories(a, b);
  assert.deepEqual(
    r.matched.map((p) => [p.a, p.b]),
    [['a1', 'b1']]
  );
  assert.equal(r.matched[0].distance_m, 0.2);
  assert.equal(r.b_only[0].id, 'b2');
});

test('a tie stays open; a reviewed assembly preserves both source members', () => {
  const a = ['left', 'right'].map((id) => item(id, 'window', 'twin casement window', null, 2));
  const b = [item('pair', 'window', 'twin casement window', null, 2)];
  assert.equal(matchInventories(a, b).matched.length, 0);
  const r = matchInventories(a, b, [['pair', 'left', 'right']]);
  assert.equal(r.matched.length, 2);
  assert.equal(r.a_only.length + r.b_only.length, 0);
});
