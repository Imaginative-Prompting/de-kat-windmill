// Audio follows unwrapped shaft coordinates. A missed frame cannot shift the pitch of a gear.
import spec from "../../../spec/drive.json" with { type: "json" };
import type { MillSimulation } from "../sim/sim.ts";

export type Telemetry = ReturnType<MillSimulation["snapshot"]>;
export type Machine = "sail" | "cap" | "gearN" | "gearS" | "cam" | "chisel";
export interface Contact { machine: Machine; fraction: number; index: number }
const tau = 2 * Math.PI;
const wheels = spec.wheels;
const limit = (v: number) => Math.min(1, Math.max(0, v));

export function millParameters(previous: Telemetry, t: Telemetry) {
  const elapsed = t.timeS - previous.timeS;
  // Work is accumulated by the 240 Hz contact solver. ΔJ/Δs is the mean of brake torque × speed.
  const brakeW = elapsed > 0 ? Math.max(0, (t.work.brakeJ - previous.work.brakeJ) / elapsed) : 0;
  const wind = limit(t.hubWind.speed / 16);
  const runner = (side: "n" | "s") => {
    const s = t.shafts[`spindle-${side}`];
    const movement = limit(Math.abs(s.omega) / .32);
    const load = Math.sqrt(limit(Math.abs(s.torqueNm) / 9000));
    return { gain: Math.sqrt(movement) * (.095 + .32 * load), rate: .81 + .20 * movement };
  };
  const rotor = Math.abs(t.shafts.windshaft.omega);
  return {
    windGain: .24 * wind ** 1.35, windCutoff: 720 + 4700 * wind,
    sailGain: .40 * Math.sqrt(limit(rotor / .9)) * (.55 + .45 * wind),
    sailRate: .83 + .40 * limit(rotor / 1.3),
    capGain: .16 + .19 * Math.sqrt(limit(Math.abs(t.shafts["upright-shaft"].torqueNm) / 9000)),
    camGain: .12 + .20 * Math.sqrt(limit(Math.abs(t.shafts.camshaft.torqueNm) / 3500)),
    n: runner("n"), s: runner("s"),
    brakeGain: .66 * Math.sqrt(limit(brakeW / 12000)), brakeW,
    brakeRate: .52 + .45 * limit(rotor / 1.2),
  };
}

/** Interpolate contacts within one rendered frame. Intervals are open at the old phase in both directions. */
export function contacts(previous: Telemetry, t: Telemetry): Contact[] {
  const out: Contact[] = [];
  const elapsed = t.timeS - previous.timeS;
  if (elapsed <= 0 || elapsed > .30) return out; // reset / tab returned: consume the new counters silently
  function teeth(machine: Machine, before: number, after: number, count: number, offset = 0) {
    const a = before * count / tau + offset, b = after * count / tau + offset;
    const direction = Math.sign(b - a);
    if (!direction) return;
    let i = direction > 0 ? Math.floor(a) + 1 : Math.ceil(a) - 1;
    while (direction * (i - b) <= 0) {
      out.push({ machine, fraction: (i - a) / (b - a), index: i });
      i += direction;
    }
  }
  const a = previous.angles, b = t.angles;
  teeth("sail", a.windshaft, b.windshaft, 4);
  teeth("cap", a.windshaft, b.windshaft, wheels["brake-wheel"].teeth);
  teeth("cam", a["upright-shaft"], b["upright-shaft"], wheels["lower-wallower"].teeth);
  for (const side of ["n", "s"] as const) {
    if (t.shafts[`spindle-${side}`].torqueNm !== 0) {
      // Fixed mesh location around the lantern sets phase. Bearings are opposite and it has 15 staves.
      teeth(side === "n" ? "gearN" : "gearS", a[`spindle-${side}`], b[`spindle-${side}`],
        wheels[`stone-wheel-${side}`].teeth, side === "n" ? 0 : .5);
    }
  }
  for (let i = 0; i < t.chisel.length; i++) {
    const c = t.chisel[i];
    const old = previous.chisel[i]?.id === c.id ? previous.chisel[i] : previous.chisel.find(v => v.id === c.id);
    const n = c.strikes - (old?.strikes ?? c.strikes);
    for (let j = 1; j <= n; j++) out.push({ machine: "chisel", fraction: j / n, index: i });
  }
  return out.sort((one, two) => one.fraction - two.fraction);
}
