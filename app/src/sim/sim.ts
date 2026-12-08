// Public entry point for the app and the headless lab. No wall clock, network or rendering.
import { headingToYaw, yawToHeading } from "./kinematics.ts";
import type { ChiselSpec } from "./kinematics.ts";
import { chisels, initialDrive, pairs, kineticJ, partAngles, stepDrive, TAU } from "./drive.ts";
import type { DriveControls, DriveState, Pair, Shaft, ShaftReading, StepWork } from "./drive.ts";
import { createSails, fullCloth, hubHeightM, radiusM } from "./sails.ts";
import type { AeroLoads, Cloth, SailCloth } from "./sails.ts";
import type { WindSource } from "./wind.ts";
import { pairGeometry } from "./grind/index.ts";
import type { GrindBed } from "./grind/index.ts";
import { bottomSail, creepRate, nextStageAngle, StageMove } from "./stage.ts";
import type { SailNumber } from "./stage.ts";
import { BrakeRope } from "./brake.ts";
import { CapWinding } from "./winding.ts";
import model from "../../../blender/dimensions.json" with { type: "json" };

export const tickHz = 240;
const dt = 1 / tickHz;
const aeroStride = 8;
const hubX = model.dims["windshaft.hub_x"].value;
export interface SimControls extends Omit<DriveControls, "grindingNm"> {
  /** Separate physical batches. The caller may feed or sieve its bed between advances. */
  beds?: Partial<Record<Pair, GrindBed>>;
  headingDeg: number;
  cloth: SailCloth;
  wind: WindSource;
  /** Nm at each stone spindle. A callback can feed material resistance back at each mechanical tick. */
  grindingNm?: Record<Pair, number> | ((drive: Readonly<DriveState>) => Record<Pair, number>);
}
export interface SimOptions extends Partial<Omit<SimControls, "wind">> { 
  wind: WindSource; initialRpm?: number;
  /** Cams from the loaded GLB (phase, lift share, count and stroke). Defaults to the dimension sheet. */
  camSpecs?: readonly ChiselSpec[];
}

export class MillSimulation {
  private controls: SimControls;
  private drive: DriveState;
  private readonly camSpecs: readonly ChiselSpec[];
  private readonly rotor = createSails();
  private readonly stage = new StageMove();
  private readonly rope = new BrakeRope();
  private pawlNm = 0;
  private readonly winding = new CapWinding();
  private aero: AeroLoads;
  private ticks = 0;
  private pendingTicks = 0;
  private lastAeroTick = 0;
  private aeroDirty = false;
  private shafts: Record<Shaft, ShaftReading>;
  private initialK: number;
  private readonly bedWorkJ = { n: 0, s: 0 };
  private readonly bedEvents = { n: 0, s: 0 };
  private readonly work: StepWork = { windJ: 0, windingJ: 0, bearingsJ: 0, meshJ: 0, rollingJ: 0,
    grindingJ: 0, choppingJ: 0, brakeJ: 0, clutchJ: 0, pawlJ: 0 };

  constructor(options: SimOptions) {
    this.controls = { headingDeg: 90, cloth: fullCloth, brakeRope: 0, engaged: { n: false, s: false },
      chopping: false, ...options };
    this.controls.cloth = [...this.controls.cloth];
    this.rope.setLift(this.controls.brakeRope);
    if (options.pawl && options.initialRpm) throw new RangeError("seat the pawl at standstill");
    this.checkBeds(options.beds);
    this.camSpecs = options.camSpecs ?? chisels;
    this.drive = initialDrive((options.initialRpm ?? 0) * TAU / 60, headingToYaw(this.controls.headingDeg), this.controls.engaged, this.camSpecs);
    if (!this.controls.chopping) this.drive.chisel.forEach((state, i) => { state.height = this.camSpecs[i].liftM; });
    this.initialK = kineticJ(this.drive);
    this.aero = this.rotor.evaluate(this.controls.wind, 0, this.drive, this.controls.cloth);
    const initialLoads = this.loads();
    this.shafts = stepDrive(this.drive, this.withBedTorques(initialLoads, this.drive.spindleRate),
      this.aero.torqueNm, dt, 0, this.camSpecs).shafts;
    const speeds = partAngles(this.drive.omega, 0, this.drive.spindleRate);
    for (const id of Object.keys(this.shafts) as Shaft[]) {
      const shaft = this.shafts[id];
      shaft.omega = speeds[id]; shaft.powerW = shaft.torqueNm * shaft.omega;
    }
  }

  get timeS() { return this.ticks / tickHz; }
  /** Which runner pairs are in gear now. */
  get engaged() { return { ...this.controls.engaged }; }

  /** Go on from a motion already on screen (the app's opening view): the sails' angle and speed, the cap where it is shown,
   * the brake off, these stones in gear and one cloth setting on all four, as a mill that has been working all along.
   * The energy ledger starts again from the new speed. */
  takeOver(motion: { angle: number; rpm: number; capYaw: number; engaged: Record<Pair, boolean>; cloth: Cloth }) {
    if (![motion.angle, motion.rpm, motion.capYaw].every(Number.isFinite)) throw new RangeError("a taken-over motion must be finite");
    if (this.controls.pawl && motion.rpm) this.setPawl(false);
    const before = kineticJ(this.drive);
    const next = initialDrive(motion.rpm * TAU / 60, motion.capYaw, motion.engaged, this.camSpecs);
    this.drive = { ...next, angle: motion.angle, brakeHeatJ: this.drive.brakeHeatJ, chisel: this.drive.chisel };
    this.initialK += kineticJ(this.drive) - before;
    this.stage.cancel();
    this.winding.secure();
    this.rope.setLift(1);
    const cloth: [Cloth, Cloth, Cloth, Cloth] = [motion.cloth, motion.cloth, motion.cloth, motion.cloth];
    this.controls = { ...this.controls, engaged: { ...motion.engaged }, cloth, brakeRope: 1, headingDeg: yawToHeading(motion.capYaw) };
    this.aeroDirty = true;
  }

  get capYaw() { return this.drive.capYaw; }

  /** A rejected cloth request leaves all four sails as rigged. Other controls in the patch still apply. */
  setControls(patch: Partial<SimControls>) {
    this.checkBeds(patch.beds);
    if (patch.headingDeg !== undefined) this.winding.aim(this.drive.capYaw, headingToYaw(patch.headingDeg));
    const { cloth, pawl, ...other } = patch;
    const pawlAllowed = pawl === undefined || this.setPawl(pawl);
    const allowed = !cloth || cloth.every((setting, i) => setting === this.controls.cloth[i] ||
      ((patch.brakeRope ?? this.rope.lift) === 0 && this.canReach((i + 1) as SailNumber)));
    if (allowed && cloth) this.controls.cloth = [...cloth];
    this.controls = { ...this.controls, ...other };
    if (patch.brakeRope !== undefined) {
      if (patch.brakeRope !== 0) this.stage.cancel();
      if (!this.stage.indexing) this.rope.setLift(patch.brakeRope);
    }
    if (patch.wind || (allowed && cloth)) this.aeroDirty = true;
    return allowed && pawlAllowed;
  }

  private canReach(sail: SailNumber) {
    return !this.stage.indexing && this.rope.lift === 0 && this.drive.omega === 0 && bottomSail(this.drive.angle) === sail;
  }

  setCloth(sail: SailNumber, setting: Cloth) {
    if (!this.canReach(sail)) return false;
    const cloth: [Cloth, Cloth, Cloth, Cloth] = [...this.controls.cloth];
    cloth[sail - 1] = setting;
    this.controls.cloth = cloth;
    this.aeroDirty = true;
    return true;
  }

  private stageWind10() {
    const yaw = this.drive.capYaw;
    return this.controls.wind.sample(this.timeS, hubX * Math.cos(yaw), hubX * Math.sin(yaw), 10).speed;
  }

  bringNextSailDown() {
    if (this.stage.indexing) return false;
    if (this.drive.omega !== 0) return this.stage.reject("moving");
    if (this.rope.lift !== 0) return this.stage.reject("brake-released");
    const wind10 = this.stageWind10();
    if (wind10 >= 9) {
      // Test brake authority around the prospective stroke in the present field. A parked
      // sail can be held by static friction even though the sliding brake would lose it.
      const c = this.controls, angle = this.drive.angle, arc = nextStageAngle(angle) - angle;
      const probe = initialDrive(creepRate, this.drive.capYaw, c.engaged, this.camSpecs);
      const loads = this.withBedTorques(this.loads(), probe.spindleRate);
      const reserve = creepRate ** 2 / (Math.PI / 2); // stop from creep within half a quadrant
      for (let i = 0; i <= 8; i++) {
        probe.angle = angle + arc * i / 8;
        const aero = this.rotor.evaluate(c.wind, this.timeS, probe, c.cloth);
        if (stepDrive(probe, loads, aero.torqueNm, dt, 0, this.camSpecs).state.omega > creepRate - reserve * dt)
          return this.stage.reject("too-strong");
      }
    }
    return this.stage.begin(this.drive.angle, wind10);
  }

  cancelSailMove() {
    if (this.stage.indexing) { this.stage.cancel(); this.rope.setLift(0); }
  }

  liftBrakeRope(lift = 1) { this.stage.cancel(); this.rope.pull(lift); }
  hookBrakeRope() { return !this.stage.indexing && this.rope.hook(); }
  unhookBrakeRope() { return this.rope.unhook(); }
  releaseBrakeRope() { this.stage.cancel(); this.rope.release(); }

  setPawl(engaged: boolean) {
    if (engaged === Boolean(this.controls.pawl)) return true;
    if (engaged && this.drive.omega !== 0) return false;
    this.controls.pawl = engaged;
    this.pawlNm = 0;
    return true;
  }

  startWinding(direction: 1 | -1, effort = 1) { this.winding.start(this.drive.capYaw, direction, effort); }
  setWindingEffort(effort: number) { this.winding.setEffort(effort); }
  rehookWinding() { return this.winding.rehook(this.drive.capYaw); }
  secureCap() { this.winding.secure(); }

  private loads(): DriveControls {
    const c = this.controls;
    return { brakeRope: this.rope.lift, pawl: c.pawl, engaged: c.engaged, chopping: c.chopping,
      grindingNm: typeof c.grindingNm === "function" ? c.grindingNm(this.drive) : c.grindingNm };
  }

  private checkBeds(beds: SimControls["beds"]) {
    if (beds?.n && beds.n === beds.s) throw new RangeError("each runner pair needs its own GrindBed");
  }

  private withBedTorques(base: DriveControls, direction: Record<Pair, number>): DriveControls {
    const grindingNm = { n: base.grindingNm?.n ?? 0, s: base.grindingNm?.s ?? 0 };
    for (const p of pairs) {
      const bed = this.controls.beds?.[p];
      if (bed && base.engaged[p]) grindingNm[p] += bed.resistingTorqueNm(direction[p], pairGeometry[p]);
    }
    return { ...base, grindingNm };
  }

  private accept(result: ReturnType<typeof stepDrive>) {
    this.drive = result.state;
    this.shafts = result.shafts;
    this.pawlNm = result.pawlNm;
    for (const key of Object.keys(this.work) as (keyof StepWork)[]) this.work[key] += result.work[key];
  }

  private advanceBeds(base: DriveControls, capRate: number, active: Pair[]) {
    let remaining = dt;
    while (remaining > 1e-14) {
      const solve = (seconds: number, loads: DriveControls) =>
        stepDrive(this.drive, loads, this.aero.torqueNm, seconds, capRate, this.camSpecs);
      // At pickup, reversal, or a winding cap, the new direction may differ from the previous spindle rate.
      const free = solve(remaining, base);
      const loads = this.withBedTorques(base, free.spindleTravel);
      let span = remaining, result = solve(span, loads);
      // With constant loads both engaged spindles turn through the same arc. At a sector entry
      // the sweep and the material under each runner can change, so resolve the earliest crossing.
      const first = active[0];
      const direction = Math.sign(result.spindleTravel[first]);
      const limit = Math.min(...active.map(p => this.controls.beds![p]!.remainingAngleRad(direction)));
      const startRate = 2 * result.spindleTravel[first] / span - result.state.spindleRate[first];
      const stops = (r: typeof result) => Math.abs(startRate) > 1e-10 && startRate * r.state.spindleRate[first] <= 0;
      const crosses = (r: typeof result) => Math.abs(r.spindleTravel[first]) >= limit || stops(r);
      if (crosses(result)) {
        // Amount of travel from the solver includes acceleration, clutch pickup and cap motion.
        // Find the first time reaching the boundary, then charge and mutate each real bed exactly once.
        let lo = 0, hi = span;
        for (let i = 0; i < 38; i++) {
          const middle = (lo + hi) / 2;
          if (crosses(solve(middle, loads))) hi = middle;
          else lo = middle;
        }
        span = hi;
        result = solve(span, loads);
      }
      for (const p of active) {
        const event = this.controls.beds![p]!.step(span, result.spindleTravel[p] / span, pairGeometry[p]);
        this.bedWorkJ[p] += event.workJ;
        this.bedEvents[p] += event.stressEvents;
      }
      this.accept(result);
      remaining -= span;
    }
  }

  private step() {
    const c = this.controls;
    if (this.aeroDirty || this.ticks - this.lastAeroTick >= aeroStride) {
      this.aero = this.rotor.evaluate(c.wind, this.timeS, this.drive, c.cloth, this.aero.wake,
        (this.ticks - this.lastAeroTick) * dt);
      this.lastAeroTick = this.ticks;
      this.aeroDirty = false;
    }
    const loads = this.loads();
    const capRate = this.winding.step(this.drive.capYaw, this.aero.yawMomentNm, dt, rate => {
      const coupled = c.beds ? this.withBedTorques(loads, this.drive.spindleRate) : loads;
      return stepDrive(this.drive, coupled, this.aero.torqueNm, dt, rate, this.camSpecs).capReactionNm;
    });
    if (this.stage.indexing) {
      const coupled = c.beds ? this.withBedTorques(loads, this.drive.spindleRate) : loads;
      this.rope.pull(this.stage.brakeLift(this.drive.angle, this.drive.omega, dt, this.stageWind10(), lift =>
        stepDrive(this.drive, { ...coupled, brakeRope: lift }, this.aero.torqueNm, dt, capRate, this.camSpecs).state.omega));
    }
    loads.brakeRope = this.rope.lift;
    const active = c.beds ? pairs.filter(p => c.engaged[p] && c.beds?.[p]) : [];
    if (active.length) this.advanceBeds(loads, capRate, active);
    else this.accept(stepDrive(this.drive, loads, this.aero.torqueNm, dt, capRate, this.camSpecs));
    this.ticks++;
  }

  /** Advance by elapsed seconds. Fractional ticks are retained across calls. */
  advance(seconds: number) {
    if (!Number.isFinite(seconds) || seconds < 0) throw new RangeError("sim seconds must be finite and nonnegative");
    this.pendingTicks += seconds * tickHz;
    const n = Math.floor(this.pendingTicks + 1e-10);
    this.pendingTicks -= n;
    for (let i = 0; i < n; i++) this.step();
  }

  snapshot() {
    const s = this.drive, cx = Math.cos(s.capYaw), cy = Math.sin(s.capYaw);
    const hub = this.controls.wind.sample(this.timeS, hubX * cx, hubX * cy, hubHeightM);
    const rpm = s.omega * 60 / TAU;
    const shafts = Object.fromEntries(Object.entries(this.shafts).map(([id, reading]) => [id, { ...reading }])) as Record<Shaft, ShaftReading>;
    const winding = this.winding.snapshot(s.capYaw, this.aero.yawMomentNm);
    const brake = { ...this.rope.snapshot(), pawl: Boolean(this.controls.pawl), pawlReactionNm: this.pawlNm };
    return { winding, brake, stage: this.stage.snapshot(s.angle), cloth: [...this.controls.cloth] as SailCloth, timeS: this.timeS, rpm, sailPassesPerMinute: 4 * Math.abs(rpm),
      tipSpeedRatio: hub.speed > 0 ? s.omega * radiusM / hub.speed : 0, hubWind: hub,
      windFromBehind: hub.east * cx + hub.north * cy > 1e-9, thrustN: this.aero.thrustN,
      sailTorqueNm: [...this.aero.sailTorqueNm], shafts, brakeHeatJ: s.brakeHeatJ,
      angles: { ...partAngles(s.angle, s.capYaw, s.spindleAngle, this.rope.lift), "winding-wheel": winding.wheelAngleRad } as Record<string, number>,
      chisel: s.chisel.map((c, i) => ({ id: this.camSpecs[i].id, ...c })),
      bedWorkJ: { ...this.bedWorkJ }, bedStressEvents: { ...this.bedEvents },
      work: { ...this.work }, kineticJ: kineticJ(s), initialKineticJ: this.initialK };
  }
}
