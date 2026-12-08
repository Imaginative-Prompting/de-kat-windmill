import assert from "node:assert/strict";
import test from "node:test";
import { ChoppingTub, GrindBed, pairGeometry } from "./index.ts";
import { bedPackingFraction } from "./bed.ts";
import { materials, powderColour } from "./materials.ts";
import { diametersM } from "./distribution.ts";
import { contactLayout, ringCount, sectorCount, sectorRad } from "./geometry.ts";
import { bedMaps, chipSpray, coarseChunks, runnerDust } from "./visual.ts";

test("polar texels integrate back to the physical bed mass before and after grinding and sifting", () => {
  for (const geometry of Object.values(pairGeometry)) {
    const b = new GrindBed("malachite", 91);
    for (let i = 0; i < 8; i++) b.feed(i + 1);
    for (let t = 0; t < 3; t++) {
      const before = b.snapshot(), { width, height, heightM, rgba } = bedMaps(b, geometry);
      assert.equal(width, 120); assert.equal(height, 30);
      assert.equal(heightM.byteLength + rgba.byteLength, 28800);
      let volume = 0;
      const dr = (geometry.bedRadiusM - geometry.innerRadiusM) / height;
      for (let y = 0; y < height; y++) {
        const lo = geometry.innerRadiusM + y * dr, hi = lo + dr;
        const area = Math.PI * (hi ** 2 - lo ** 2) / width;
        for (let x = 0; x < width; x++) {
          const k: number = x + y * width;
          volume += area * heightM[k];
          assert.equal(rgba[4*k + 3], heightM[k] > 0 ? 255 : 0);
        }
      }
      assert.ok(Math.abs(volume * b.material.densityKgM3 * bedPackingFraction - before.bedKg) < 2e-6);
      assert.deepEqual(b.snapshot(), before);
      b.step(120, .4, geometry); b.clear(75e-6);
    }
  }
});

test("coarse and over-ground lapis map to their actual size colours, empty stone stays transparent", () => {
  const m = materials["lapis-lazuli"];
  for (const [diameter, rgb] of [[.01, m.colour[0]], [2e-6, m.colour[2]]] as const) {
    const b = new GrindBed("lapis-lazuli"); b.feed(1, diameter);
    const map = bedMaps(b, pairGeometry.s);
    let coloured = 0;
    for (let i = 0; i < map.rgba.length; i += 4) if (map.rgba[i + 3]) {
      assert.deepEqual([...map.rgba.slice(i, i + 3)], rgb); coloured++;
    }
    assert.ok(coloured > 0 && coloured < map.width * map.height);
    assert.deepEqual(bedMaps(b, pairGeometry.s), map);
  }
});

test("coarse classes get deterministic, bounded proxies located inside cells that actually contain them", () => {
  const bed = new GrindBed("tile-red", 88), g = pairGeometry.s;
  for (const diameter of [.003, .008, .02]) bed.feed(6, diameter);
  const chunks = coarseChunks(bed, g, 41, 48);
  assert.equal(chunks.length, 48);
  assert.equal(new Set(chunks.map(c => c.sizeClass)).size, 3);
  assert.equal(new Set(chunks.map(c => c.id)).size, chunks.length);
  assert.deepEqual(chunks, coarseChunks(bed, g, 41, 48));
  assert.notDeepEqual(chunks, coarseChunks(bed, g, 42, 48));
  for (const c of chunks) {
    const ring = Math.floor((c.radiusM - g.innerRadiusM) / (g.bedRadiusM - g.innerRadiusM) * ringCount);
    assert.ok(bed.cellDistribution(Math.floor(c.angleRad / sectorRad), ring)[c.sizeClass] > 0);
    assert.equal(c.diameterM, diametersM[c.sizeClass]);
  }
  assert.deepEqual(coarseChunks(bed, g, 41, 0), []);
  bed.clear(.03); bed.feed(3, 2e-6);
  assert.deepEqual(coarseChunks(bed, g), []);
});

test("each runner lifts only fines in its footprint, at a rate proportional to actual travel", () => {
  const b = new GrindBed("lapis-lazuli", 5), g = pairGeometry.s, layout = contactLayout(g);
  b.feed(1, .02);
  assert.ok(runnerDust(b, g, 1).every(d => d.kgPerSecond === 0 && d.colour === null));
  b.feed(1, 2e-6);
  // Advance the sweep one turn so both tracks contain material, then check every contact.
  b.step(1, 2 * Math.PI, g);
  let emitting = 0;
  for (let i = 0; i < sectorCount; i++) {
    const before = b.snapshot(), slow = runnerDust(b, g, .5), fast = runnerDust(b, g, 1);
    assert.deepEqual(slow, runnerDust(b, g, .5));
    assert.deepEqual(b.snapshot(), before);
    for (const [r, dust] of slow.entries()) {
      assert.equal(dust.sector, (i + r * sectorCount / 2) % sectorCount);
      const expected = layout.contacts[r].reduce((kg, { ring, covered }) => {
        const bins = b.cellDistribution(dust.sector, ring);
        return kg + bins.reduce((sum, m, j) => sum + (diametersM[j] <= 20e-6 ? m * covered : 0), 0);
      }, 0);
      assert.ok(Math.abs(dust.kgPerPass - .001 * expected) < 1e-12);
      assert.equal(dust.radiusM, g.trackRadiiM[r]);
      assert.equal(fast[r].kgPerSecond, 2 * dust.kgPerSecond);
      if (dust.kgPerPass) {
        emitting++;
        assert.ok(dust.colour);
      }
    }
    assert.ok(runnerDust(b, g, 0).every(d => d.kgPerSecond === 0 && d.colour === null));
    b.step(1, sectorRad, g);
  }
  assert.ok(emitting > 0);
});

test("dust colour follows the over-ground lapis curve and reverse travel starts in the preceding sector", () => {
  const b = new GrindBed("lapis-lazuli"), g = pairGeometry.n;
  b.feed(2, 2e-6);
  assert.deepEqual(runnerDust(b, g, -1).map(d => d.sector), [23, 11]);
  for (let i = 0; i < sectorCount; i++) {
    const dust = runnerDust(b, g, -1).find(d => d.kgPerSecond > 0);
    if (dust) { assert.deepEqual(dust.colour, b.material.colour[2]); return; }
    b.step(1, -sectorRad, g);
  }
  assert.fail("expected the outer runner to pass the fine feed");
});

const sprayCam = { id: "chisel-1", camsPerRev: 2, liftM: .4, phase: 0, liftShare: .25 };

test("spray uses only newly cut grades and respects the mass, energy and instance budget", () => {
  for (const wood of ["logwood", "brazilwood"] as const) {
    const tub = new ChoppingTub(wood, [sprayCam]);
    tub.feed(8, .125); tub.feed(2, 2e-6);
    const [cut] = tub.observe([{ id: sprayCam.id, strikes: 1 }], true).cuts;
    const before = tub.snapshot(), originalYield = cut.chipsKg.slice();
    const burst = chipSpray(cut);
    assert.equal(burst.chiselId, sprayCam.id); assert.equal(burst.strike, 1);
    assert.equal(burst.chips.length, 8);
    assert.equal(new Set(burst.chips.map(c => c.sizeClass)).size, 2);
    const used = new Float64Array(diametersM.length);
    let launchJ = 0;
    for (const chip of burst.chips) {
      const kg = chip.lengthM * chip.widthM * chip.thicknessM * materials[wood].densityKgM3;
      used[chip.sizeClass] += kg;
      assert.equal(chip.widthM, diametersM[chip.sizeClass]);
      assert.deepEqual(chip.colour, powderColour(materials[wood].colour, chip.widthM));
      assert.ok(chip.velocityMS[1] > 0 && Math.hypot(...chip.velocityMS) <= 2.5);
      launchJ += .5 * kg * Math.hypot(...chip.velocityMS) ** 2;
    }
    used.forEach((kg, i) => assert.ok(kg <= cut.chipsKg[i]));
    assert.ok(launchJ > 0 && launchJ <= .0001 * cut.cutJ);
    assert.deepEqual(chipSpray(cut), burst);
    assert.notDeepEqual(chipSpray(cut, 2), burst);
    assert.equal(chipSpray(cut, 1, 16).chips.length, 16);
    assert.deepEqual(chipSpray(cut, 1, 0).chips, []);
    assert.throws(() => chipSpray(cut, 1, 17), RangeError);
    assert.deepEqual(cut.chipsKg, originalYield); assert.deepEqual(tub.snapshot(), before);
  }
});

test("strike IDs replay across grouped readings, repeated counters and an exhausted charge", () => {
  const replay = (readings: number[]) => {
    const tub = new ChoppingTub("logwood", [sprayCam], [{ id: sprayCam.id, strikes: 20 }]);
    tub.feed(1, .05);
    return readings.flatMap(strikes => tub.observe([{ id: sprayCam.id, strikes }], true).cuts.map(c => chipSpray(c, 27)));
  };
  const bursts = replay([20, 21, 22, 1000, 1000]);
  assert.deepEqual(bursts, replay([1000]));
  assert.ok(bursts.length > 1 && bursts.length < 980);
  assert.equal(bursts[0].strike, 21);
  assert.notDeepEqual(bursts[0].chips, bursts[1].chips);
  const tub = new ChoppingTub("logwood", [sprayCam]);
  tub.feed(1, .003);
  assert.deepEqual(tub.observe([{ id: sprayCam.id, strikes: 2 }], true).cuts, []);
  tub.feed(1e-9, .032);
  const [traceCut] = tub.observe([{ id: sprayCam.id, strikes: 3 }], true).cuts;
  assert.ok(traceCut.cutJ > 0);
  assert.deepEqual(chipSpray(traceCut).chips, []);
});
