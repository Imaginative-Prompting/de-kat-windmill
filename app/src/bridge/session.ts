import { MillSimulation, tickHz } from "../sim/sim.ts";
import { chalkPair } from "../sim/drive.ts";
import type { Pair, Shaft } from "../sim/drive.ts";
import { TourMiller } from "../sim/miller/index.ts";
import type { MaterialId } from "../sim/grind/index.ts";
import { sessionBed } from "../sim/grind/worked-bed.ts";
import { type GrindBed, ChoppingTub } from "../sim/grind/index.ts";
import { filmedHeadingDeg } from "../sim/weather.ts";
import { headingToYaw } from "../sim/kinematics.ts";
import { clothForWind, turn } from "../sim/miller/rules.ts";
import type { WeatherSelection } from "../sim/weather.ts";
import type { SailNumber } from "../sim/stage.ts";
import { ScenePublisher } from "../simview/worker-visuals.ts";
import { FeedController, aimedCell } from "../sim/grind/feed.ts";
import { sectorCount } from "../sim/grind/geometry.ts";
import type { BridgeOptions, Command, CommandResult, Frame, MillReading, Mode, SimEvent, SpeedFactor } from "./protocol.ts";

const pitch = Math.PI / 2;
function recordEvents(a: MillReading, b: MillReading, events: SimEvent[]) {
  const start = a.angles.windshaft, end = b.angles.windshaft;
  const direction = end >= start ? 1 : -1;
  const first = direction > 0 ? Math.floor(start / pitch) + 1 : Math.ceil(start / pitch) - 1;
  for (let k = first; direction * (k * pitch - end) <= 0; k += direction) {
    const timeS = a.timeS + (b.timeS - a.timeS) * (k * pitch - start) / (end - start);
    const sail = (1 + ((2 - k) % 4 + 4) % 4) as SailNumber;
    events.push({ type: "sail-pass", timeS, sail, direction });
  }
  b.chisel.forEach((chisel, i) => {
    const count = chisel.strikes - a.chisel[i].strikes;
    if (count) events.push({ type: "chisel-strike", timeS: b.timeS, id: chisel.id, count });
  });
}

export class WorkerMill {
  readonly mill: MillSimulation;
  readonly beds: Record<Pair, GrindBed>;
  readonly tub: ChoppingTub;
  private readonly material: Record<Pair, MaterialId>;
  private weather: WeatherSelection;
  private tour: TourMiller | null = null;
  private engaged: Record<Pair, boolean>;
  private chopping: boolean;
  private reading: MillReading;
  private events: SimEvent[] = [];
  private readonly scene?: ScenePublisher;
  /** The visitor's feeding, on these beds and this tub. */
  readonly feed: FeedController;

  constructor(options: BridgeOptions, weather: WeatherSelection) {
    this.weather = weather;
    this.material = { n: chalkPair === "n" ? "chalk" : "red-ochre", s: chalkPair === "s" ? "chalk" : "red-ochre", ...options.materials };
    const seed = options.seed ?? 1;
    if (options.scene) this.scene = new ScenePublisher(seed);
    this.beds = { n: sessionBed("n", this.material.n, seed), s: sessionBed("s", this.material.s, seed + 1) };
    // The morning Tour opens on the working mill seen in the footage: turning at 6 rpm with the open pair in gear, as the
    // calibration's replay (release 13: opened out of gear, the miller would wait for working speed). Preserve explicit rig
    // setups and cold Miller starts.
    const workingReplay = weather.mode === "replay-2026-11-30" && options.mode !== "miller" &&
      options.mill?.brakeRope === undefined && !options.mill?.pawl;
    this.engaged = options.mill?.engaged ?? (workingReplay ? { n: chalkPair === "n", s: chalkPair === "s" } : { n: false, s: false });
    this.chopping = options.mill?.chopping ?? false;
    this.mill = new MillSimulation({ headingDeg: weather.mode === "replay-2026-11-30" ? filmedHeadingDeg : weather.referenceAt(0).fromDeg,
      initialRpm: workingReplay ? 6 : 0, engaged: { ...this.engaged }, ...options.mill, beds: this.beds, wind: weather.wind });
    this.reading = this.mill.snapshot();
    this.tub = new ChoppingTub(options.wood ?? "logwood", options.mill?.camSpecs, this.reading.chisel);
    this.feed = new FeedController({ beds: this.beds, tub: this.tub });
    this.setMode(options.mode ?? "tour");
  }

  setMode(mode: Mode) {
    if (mode === "tour" && !this.tour) this.tour = new TourMiller(this.mill, this.weather);
    if (mode === "miller" && this.tour) {
      const { engaged, chopping } = this.tour.decision;
      this.engaged = engaged; this.chopping = chopping;
      this.tour = null;
    }
  }

  /** The opening view's mill goes on as the live one: the same sails at the same speed (carried on for the time the
   * message took), the chalk stones in gear and the cloth already set for this wind. The cap stays where it is shown
   * unless the wind is far off it (the miller would stop to wind it round from 50°): then it stands in the wind. */
  private takeOver(c: Extract<Command, { type: "takeover" }>) {
    const wind = this.weather.referenceAt(this.mill.timeS);
    const late = Math.min(1, Math.max(0, (Date.now() - c.atMs) / 1000));
    this.engaged = { n: chalkPair === "n", s: chalkPair === "s" };
    this.mill.takeOver({
      angle: c.angle + c.rpm * Math.PI / 30 * late, rpm: c.rpm, engaged: this.engaged,
      capYaw: Math.abs(turn(c.headingDeg, wind.fromDeg)) < 45 ? headingToYaw(c.headingDeg) : this.mill.capYaw,
      cloth: clothForWind(Math.max(wind.speed10, 0.8 * wind.gust10)),
    });
    // A miller who finds it so: turning, in gear (miller/index.ts takes the stones over as he finds them).
    if (this.tour) this.tour = new TourMiller(this.mill, this.weather);
    this.reading = this.mill.snapshot(); // the jump in angle is no sail passing and no chisel falling
  }

  setWeather(weather: WeatherSelection) {
    // Newly selected sources start at their requested date/offset on the existing mill clock.
    const start = this.mill.timeS;
    this.weather = { ...weather, wind: { sample: (t, x, y, z) => weather.wind.sample(t - start, x, y, z) },
      originUnix: weather.originUnix === null ? null : weather.originUnix - start,
      referenceAt: t => weather.referenceAt(t - start) };
    if (this.tour) this.tour.setWeather(this.weather);
    else this.mill.setControls({ wind: this.weather.wind });
  }

  control(c: Exclude<Command, { type: "init" | "weather" | "resume" | "pause" | "step" }>): CommandResult {
    switch (c.type) {
      case "mode": this.setMode(c.mode); return { accepted: true };
      case "takeover": this.takeOver(c); return { accepted: true };
      case "feed":
        (c.target === "tub" ? this.tub : this.beds[c.target]).feed(c.kg, c.sizeM);
        if (c.target !== "tub") this.scene?.bedsChanged();
        return { accepted: true };
      case "clear":
        this.scene?.bedsChanged();
        return { accepted: true, product: this.beds[c.pair].clear(c.meshM) };
      case "transfer-chips":
        this.scene?.bedsChanged();
        return { accepted: true, transfer: this.tub.transferTo(this.beds[c.pair]) };
      // The visitor's feeding works in Tour too (the virtual miller keeps running the mill), on whatever is in gear.
      case "shovel": {
        const chosen = this.feed.select(c.material, c.station);
        if (!chosen.accepted) return chosen;
        // Aimed (where the visitor looks, in the bed's angle frame) when that's on the bed; otherwise where the miller would.
        const cell = c.aim && c.station !== "tub" ? aimedCell(c.station, c.aim.angleRad, c.aim.radiusM) ?? undefined : undefined;
        const r = this.feed.shovel(this.machinery(), cell);
        if (r.accepted) this.scene?.bedsChanged();
        return r;
      }
      case "sweep": {
        let kg = 0;
        for (let sector = 0; sector < sectorCount; sector++) { const r = this.feed.sweep(c.pair, sector); if (r.accepted) kg += r.movedKg; }
        this.scene?.bedsChanged();
        return { accepted: true, kg };
      }
      case "collect": {
        const r = this.feed.collect(c.pair, c.meshM);
        if (!r.accepted) return r;
        this.scene?.bedsChanged();
        const { bins: _p, ...product } = r.product, { bins: _b, ...bag } = r.bag;
        return { accepted: true, collected: { material: r.material, retainedKg: r.retainedKg, message: r.message, product, bag } };
      }
      case "move-chips": {
        const r = this.feed.transferChips(this.machinery());
        if (r.accepted) this.scene?.bedsChanged();
        return r;
      }
    }
    if (this.tour) return { accepted: false, reason: "tour-controls-the-mill" };
    let accepted = true;
    switch (c.type) {
      case "controls":
        accepted = this.mill.setControls(c.controls);
        this.engaged = c.controls.engaged ?? this.engaged;
        this.chopping = c.controls.chopping ?? this.chopping;
        break;
      case "cloth": accepted = this.mill.setCloth(c.sail, c.setting); break;
      case "next-sail":
        accepted = this.mill.bringNextSailDown();
        if (!accepted) return { accepted, reason: this.mill.snapshot().stage.reason ?? "already-indexing" };
        break;
      case "cancel-sail": this.mill.cancelSailMove(); break;
      case "wind-cap": this.mill.startWinding(c.direction, c.effort); break;
      case "winding-effort": this.mill.setWindingEffort(c.effort); break;
      case "rehook": accepted = this.mill.rehookWinding(); break;
      case "secure-cap": this.mill.secureCap(); break;
      case "lift-rope": this.mill.liftBrakeRope(c.lift); break;
      case "hook-rope": accepted = this.mill.hookBrakeRope(); break;
      case "unhook-rope": accepted = this.mill.unhookBrakeRope(); break;
      case "release-rope": this.mill.releaseBrakeRope(); break;
      case "pawl": accepted = this.mill.setPawl(c.engaged); break;
    }
    return { accepted };
  }

  advance(ticks: number) {
    // Even a long replay seek reports the same crossings and wood cuts as a display-rate advance.
    while (ticks > 0) {
      const chunk = Math.min(ticks, tickHz / 60);
      (this.tour ?? this.mill).advance(chunk / tickHz);
      const next = this.mill.snapshot();
      recordEvents(this.reading, next, this.events);
      const observed = this.tub.observe(next.chisel, this.scene !== undefined);
      this.scene?.recordCuts(observed.cuts, next.timeS);
      this.reading = next;
      ticks -= chunk;
    }
  }

  /** What's in gear now: the virtual miller's choice in Tour, the visitor's in Miller mode. */
  private machinery() {
    return { engaged: { ...(this.tour?.decision.engaged ?? this.engaged) }, chopping: this.tour?.decision.chopping ?? this.chopping };
  }

  frame(sequence: number, paused: boolean, timing: Frame["timing"], speed: SpeedFactor = 1): Frame {
    const mill = this.mill.snapshot();
    const tour = this.tour?.decision ?? null;
    const { mode, source, provisional, originUnix } = this.weather;
    const events = this.events; this.events = [];
    const bed = (p: Pair) => ({ ...this.beds[p].snapshot(), material: this.material[p] });
    const engaged = { ...(tour?.engaged ?? this.engaged) };
    return { sequence, paused, mode: tour ? "tour" : "miller", mill, tour, timing, events, speed, bags: this.feed.bags(),
      ...(this.scene && { scene: this.scene.sample(this.beds, mill, engaged, paused, speed) }),
      machinery: { engaged, chopping: tour?.chopping ?? this.chopping },
      shaftAngles: Object.fromEntries(Object.keys(mill.shafts).map(k => [k, mill.angles[k]])) as Record<Shaft, number>,
      weather: { mode, source, provisional, originUnix, reference: this.weather.referenceAt(mill.timeS) },
      beds: { n: bed("n"), s: bed("s") }, tub: { ...this.tub.snapshot(), wood: this.tub.wood } };
  }
}
