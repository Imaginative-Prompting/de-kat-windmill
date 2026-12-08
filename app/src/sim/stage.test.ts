import assert from "node:assert/strict";
import test from "node:test";
import { MillSimulation, tickHz } from "./sim.ts";
import { createWind } from "./wind.ts";
import { bottomSail } from "./stage.ts";
import type { Cloth } from "./sails.ts";

const wind = (speed10: number, fromDeg = 90) => createWind({ speed10, fromDeg, turbulence: 0, meanderDeg: 0, gusts: [] });
test("only the stopped, fully braked bottom sail accepts cloth, including through control patches", () => {
  const setup: [Cloth, Cloth, Cloth, Cloth] = ["vol", "vol", "vol", "vol"];
  const m = new MillSimulation({ wind: wind(7), cloth: setup });
  setup[1] = "bare";
  assert.equal(m.snapshot().stage.bottomSail, 3);
  assert.ok(!m.setCloth(2, "bare"));
  assert.ok(m.setCloth(3, "halve"));
  assert.ok(!m.setControls({ cloth: ["bare", "bare", "bare", "bare"] }));
  assert.deepEqual(m.snapshot().cloth, ["vol", "vol", "halve", "vol"]);
  assert.ok(m.setControls({ cloth: ["vol", "vol", "bare", "vol"] }));
  m.setControls({ brakeRope: .1 });
  assert.ok(!m.setCloth(3, "vol"));
  assert.ok(!m.bringNextSailDown());
  m.setControls({ brakeRope: 1 });
  m.advance(1);
  m.setControls({ brakeRope: 0 });
  assert.ok(m.snapshot().rpm > 0 && !m.setCloth(3, "vol"));
  assert.equal(bottomSail(-Math.PI / 2), 4);
  assert.equal(bottomSail(.2), null);
});

test("indexing releases the brake, advances under wind and catches all four sails in GLB order", () => {
  const m = new MillSimulation({ wind: wind(7) });
  for (const sail of [2, 1, 4, 3] as const) {
    const before = m.snapshot();
    assert.ok(m.bringNextSailDown());
    assert.ok(!m.bringNextSailDown() && !m.setCloth(before.stage.bottomSail!, "bare"));
    assert.equal(m.snapshot().stage.targetSail, sail);
    m.advance(1/tickHz);
    assert.ok(m.snapshot().angles.windshaft - before.angles.windshaft < .001);
    assert.ok(m.snapshot().angles["brake-lever"] > 0);
    m.advance(1);
    m.setControls({ brakeRope: 0 }); // virtual miller's held command
    assert.ok(m.snapshot().stage.indexing);
    m.advance(30);
    const end = m.snapshot();
    assert.equal(end.stage.move, "arrived");
    assert.equal(end.stage.bottomSail, sail);
    assert.ok(Math.abs(end.angles.windshaft - before.angles.windshaft - Math.PI/2) < .04);
    assert.ok(end.work.brakeJ > before.work.brakeJ);
    assert.equal(end.rpm, 0);
    assert.equal(end.angles["brake-lever"], 0);
    assert.ok(m.setCloth(sail, "lange halve"));
  }
  assert.deepEqual(m.snapshot().cloth, Array(4).fill("lange halve"));
});

test("a stopped or backwards wind cannot index the rotor, and the operator can abort in motion", () => {
  for (const source of [wind(0), wind(7, 270)]) {
    const m = new MillSimulation({ wind: source });
    assert.ok(m.bringNextSailDown());
    m.advance(5);
    assert.equal(m.snapshot().stage.move, "stalled");
    assert.equal(m.snapshot().angles.windshaft, 0);
    assert.equal(m.snapshot().angles["brake-lever"], 0);
  }
  const m = new MillSimulation({ wind: wind(7) });
  m.bringNextSailDown(); m.advance(1);
  assert.ok(m.snapshot().rpm > 0);
  m.cancelSailMove(); m.advance(8);
  assert.equal(m.snapshot().stage.move, "cancelled");
  assert.equal(m.snapshot().rpm, 0);
  assert.ok(m.snapshot().angles.windshaft < Math.PI / 2 - .1);
});

test("Bft 6 creep meters a partial lift from the first tick and catches every sail under a slipping brake", () => {
  for (const cloth of ["vol", "halve", "stormeindje"] as const) {
    for (const [speed10, loaded] of [[12.9, false], [12.9, true]] as const) {
      const m = new MillSimulation({ wind: wind(speed10), cloth: [cloth, cloth, cloth, cloth], engaged: { n: loaded, s: loaded } });
      for (const sail of [2, 1, 4, 3]) {
        assert.ok(m.bringNextSailDown(), cloth);
        m.advance(1/tickHz);
        const lift = m.snapshot().angles["brake-lever"];
        assert.ok(lift > 0 && lift < Math.asin(.35/5.85), String(lift));
        let peak = 0;
        const heat = m.snapshot().work.brakeJ;
        for (let i = 0; i < 90 && m.snapshot().stage.indexing; i++) {
          m.advance(.5);
          peak = Math.max(peak, m.snapshot().rpm);
        }
        const s = m.snapshot();
        assert.equal(s.stage.mode, "creep");
        assert.equal(s.stage.move, "arrived", cloth);
        assert.equal(s.stage.bottomSail, sail);
        assert.equal(s.rpm, 0);
        assert.ok(peak < .73, String(peak));
        assert.ok(s.work.brakeJ > heat && s.brakeHeatJ > 0);
      }
    }
  }
});

test("an overloaded loose mill can reef the accessible sail before indexing at 14 m/s", () => {
  const m = new MillSimulation({ wind: wind(14) });
  assert.equal(m.bringNextSailDown(), false);
  assert.equal(m.snapshot().stage.reason, "too-strong");
  assert.equal(m.snapshot().angles.windshaft, 0);
  for (const sail of [3, 2, 1, 4] as const) {
    assert.ok(m.setCloth(sail, "stormeindje"));
    assert.ok(m.bringNextSailDown());
    m.advance(45);
    assert.equal(m.snapshot().stage.move, "arrived");
  }
  assert.equal(m.snapshot().stage.bottomSail, 3);
});
