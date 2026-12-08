// Verify the constant UV translation on every actual walking-surface triangle,
// including the independent baked receiver. Save per-plank addresses for Cycles.
import assert from 'node:assert/strict';
import {writeFileSync} from 'node:fs';
import {NodeIO} from '@gltf-transform/core';
import {ALL_EXTENSIONS} from '@gltf-transform/extensions';
import {MeshoptDecoder} from 'meshoptimizer/decoder';
import {deckPlanks} from '../src/render/rain-coat.ts';

const [live, baked, output] = process.argv.slice(2);
assert(live && baked && output);
await MeshoptDecoder.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({'meshopt.decoder':MeshoptDecoder});
const records = new Map();
const counts = {};
for (const file of [live, baked]) {
  const root = (await io.read(file)).getRoot();
  const seen = new Set();
  let triangles = 0;
  for (const mesh of root.listMeshes()) {
    for (const prim of mesh.listPrimitives()) {
      const mat = prim.getMaterial();
      if (!mat?.getName().includes('stage-deck') && mat?.getExtras()?.library?.variant !== 'stage-deck') continue;
      const pos = prim.getAttribute('POSITION');
      const indices = prim.getIndices().getArray();
      for (let i=0; i<indices.length; i+=3) {
        const corners = [i,i+1,i+2].map(j => pos.getElement(indices[j], []));
        if (!corners.every(([,y]) => Math.abs(y-7.10) < .0005)) continue;
        const ids = corners.map(([x,,z]) => {
          const bay = (Math.floor((Math.atan2(-z,x)-deckPlanks.azimuth)/(Math.PI/4)+.5)+8)%8;
          const angle = deckPlanks.azimuth+bay*Math.PI/4;
          const r = x*Math.cos(angle)-z*Math.sin(angle);
          const plank = Math.max(0,Math.min(9,Math.floor((r-deckPlanks.innerFlat)/deckPlanks.pitch)));
          return 10*bay+plank;
        });
        assert(ids.every(id => id === ids[0]), 'UV translation changes inside a plank in '+file+' '+ids);
        const id = ids[0], p = (37*id+17)%83;
        const record = {bay:Math.floor(id/10), plank:id%10, offset_u:(((p*p)%83)*p%83)/83};
        if (records.has(id)) assert.deepEqual(records.get(id),record);
        records.set(id,record);
        seen.add(id);
        triangles++;
      }
    }
  }
  assert.equal(seen.size,80,'Expected all 80 top faces in '+file);
  counts[file] = triangles;
}
const planks = [...records.entries()].sort(([a],[b]) => a-b).map(([,r])=>r);
assert.equal(new Set(planks.map(r=>r.offset_u)).size,80);
writeFileSync(output,JSON.stringify({
  coordinates:'Blender XY about the tower centre; bay 0 faces azimuth, then counterclockwise. Planks count outwards from the weeg.',
  ...deckPlanks, scale_uv:[1,2], planks, top_triangles:counts,
},null,2)+'\n');
