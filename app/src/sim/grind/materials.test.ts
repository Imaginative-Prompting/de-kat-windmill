import assert from "node:assert/strict";
import test from "node:test";
import { azuriteColour, colourDiametersM, materials, powderColour } from "./materials.ts";

test("eleven dry feeds have documented properties and usable response curves", () => {
  assert.equal(Object.keys(materials).length, 11);
  assert.deepEqual(Object.values(materials).filter(m => m.origin === "display").map(m => m.label), ["Lapis lazuli", "Malachite"]);
  for (const m of Object.values(materials)) {
    assert.ok(m.densityKgM3 > 0 && m.feedSizeM <= .020 && m.feedSizeM > .000002);
    assert.ok(m.fMat > 0 && m.xWmin >= 0);
    assert.ok(Object.values(m.basis).every(note => note.length > 20));
    for (const [i, size] of colourDiametersM.entries()) assert.deepEqual(powderColour(m.colour, size), m.colour[i]);
    assert.deepEqual(powderColour(m.colour, m.feedSizeM), m.colour[0]);
  }
});

test("over-ground lapis and azurite have lighter, much weaker blue than their pigment grades", () => {
  for (const stops of [materials["lapis-lazuli"].colour, azuriteColour]) {
    const blue = (rgb: readonly number[]) => rgb[2] - (rgb[0] + rgb[1]) / 2;
    const medium = powderColour(stops, 75e-6), fine = powderColour(stops, 2e-6);
    assert.ok(blue(fine) < blue(medium) / 2);
    assert.ok(fine[0] + fine[1] > medium[0] + medium[1]);
    assert.ok(blue(powderColour(stops, 15e-6)) < blue(medium));
  }
});
