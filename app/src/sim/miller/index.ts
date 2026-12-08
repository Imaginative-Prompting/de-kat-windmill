import { yawToHeading } from "../kinematics.ts";
import { chalkPair } from "../drive.ts";
import { hubHeightM } from "../sails.ts";
import type { Cloth } from "../sails.ts";
import { MillSimulation, tickHz } from "../sim.ts";
import type { WeatherSelection } from "../weather.ts";
import { logProfile } from "../wind.ts";
import { clothForWind, clothSteps, desiredLoad, reefIndex, turn, windTarget } from "./rules.ts";

export type MillerWeather = Pick<WeatherSelection, "wind" | "referenceAt"> & { thunderstormAt?: (timeS: number) => boolean };
/** Sail rpm at which the miller puts the stones in gear: the top of the filmed working speed (IMG_2066, 5–6.5 rpm). */
export const engageRpm = 6.5;
/** Below it the sails are up to speed once they gain under plateauGainRpm in plateauS seconds. */
const plateauS = 15, plateauGainRpm = 0.1;
export type MillerAction = "winding" | "storm" | "reefing" | "sheltered" | "starting" | "loose" | "chalk" | "all-in";
type Snapshot = ReturnType<MillSimulation["snapshot"]>;
export interface MillerDecision {
  action: MillerAction;
  headingDeg: number;
  targetCloth: Cloth;
  brakeRope: number;
  engaged: { n: boolean; s: boolean };
  chopping: boolean;
}

function readWind(s: Snapshot, weather: MillerWeather) {
  const now = s.timeS, ref = weather.referenceAt(now);
  const from = s.hubWind.speed > .1 ? s.hubWind.fromDeg : ref.fromDeg;
  const future = [30, 60, 120, 180].map(ahead => weather.referenceAt(now + ahead));
  const { headingDeg, bigTurn } = windTarget(from, future);
  const error = Math.abs(turn(yawToHeading(s.angles.cap), from));
  const observed10 = s.hubWind.speed / logProfile(hubHeightM);
  const dangerNow = ref.speed10 >= 13.9 || observed10 >= 14.5 || Boolean(weather.thunderstormAt?.(now));
  const storm = dangerNow || [ref, ...future].some(w => w.speed10 >= 13.9 || w.gust10 >= 17.2) ||
    [30, 60, 120, 180].some(ahead => weather.thunderstormAt?.(now + ahead));
  return { headingDeg, bigTurn, error, dangerNow, storm, observed10, mean: ref.speed10,
    trimSpeed: Math.max(ref.speed10, .8 * ref.gust10, .9 * observed10) };
}

const reviewTicks = tickHz / 2;
/** Tour owns this mill's clock while active. The normal animation loop calls advance(elapsedSeconds). */
export class TourMiller {
  readonly mill: MillSimulation;
  private weather: MillerWeather;
  private requestedCloth: Cloth | null = null;
  private requestedSince = 0;
  private powerLimit?: { maximumReef: number; speed10: number };
  private stormUntil = -Infinity;
  private lastWind?: { time: number; speed: number };
  private nextStageAction = 0;
  private stageMovePending = false;
  private failedStage?: { target: Cloth; wind: number; bearing: number; attempts: number };
  private ticksToReview = 0;
  private fraction = 0;
  private last?: MillerDecision;
  private spinUp?: { time: number; rpm: number };

  constructor(mill: MillSimulation, weather: MillerWeather) {
    this.mill = mill; this.weather = weather;
    mill.setControls({ wind: weather.wind });
    this.review();
  }

  /** Up to speed: past the filmed working speed, or no longer gaining above 2 rpm (the cloth is short for the wind: the
   *  stones then stall the train and the miller adds cloth, as before). */
  private upToSpeed(rpm: number, now: number) {
    if (rpm >= engageRpm) return true;
    if (rpm < 2) { this.spinUp = undefined; return false; }
    if (!this.spinUp) { this.spinUp = { time: now, rpm }; return false; }
    if (now - this.spinUp.time < plateauS) return false;
    const gained = rpm - this.spinUp.rpm;
    this.spinUp = { time: now, rpm };
    return gained < plateauGainRpm;
  }

  get decision(): MillerDecision { return { ...this.last!, engaged: { ...this.last!.engaged } }; }

  setWeather(weather: MillerWeather) {
    this.weather = weather;
    this.mill.setControls({ wind: weather.wind });
    this.review();
  }

  private stage(s: Snapshot, target: Cloth, mayIndex: boolean) {
    const speed = s.hubWind.speed, bearing = s.hubWind.fromDeg;
    const failure = this.failedStage;
    if (failure && (failure.target !== target || Math.abs(failure.wind - speed) > 1 ||
        Math.abs(turn(failure.bearing, bearing)) > 12)) this.failedStage = undefined;
    if (s.stage.indexing) {
      if (!mayIndex) this.mill.cancelSailMove();
      return;
    }
    if (this.stageMovePending) {
      this.stageMovePending = false;
      if (s.stage.move === "missed" || s.stage.move === "stalled") {
        this.failedStage = { target, wind: speed, bearing, attempts: (this.failedStage?.attempts ?? 0) + 1 };
        this.nextStageAction = s.timeS + 4;
      } else this.failedStage = undefined;
    }
    if (s.rpm !== 0 || s.timeS < this.nextStageAction) return;
    const bottom = s.stage.bottomSail;
    if (bottom && s.cloth[bottom - 1] !== target && this.mill.setCloth(bottom, target)) {
      this.nextStageAction = s.timeS + 2; // estimated handling time for a stopped sail
      return;
    }
    if (mayIndex && (this.failedStage?.attempts ?? 0) < 2 && s.cloth.some(setting => setting !== target)) {
      this.stageMovePending = this.mill.bringNextSailDown();
      if (!this.stageMovePending && this.mill.snapshot().stage.reason === "too-strong") {
        this.failedStage = { target, wind: speed, bearing, attempts: 2 };
      }
      this.nextStageAction = s.timeS + 4;
    }
  }

  private review() {
    const s = this.mill.snapshot(), now = s.timeS;
    const wind = readWind(s, this.weather);
    const elapsed = this.lastWind ? now - this.lastWind.time : 0;
    const rise = elapsed > 0 ? (wind.observed10 - this.lastWind!.speed) / elapsed : 0;
    this.lastWind = { time: now, speed: wind.observed10 };
    // A rapidly rising local gust gives warning even when the hourly forecast misses it.
    if (wind.storm || (wind.observed10 >= 9 && wind.observed10 + 16 * rise >= 17.2)) this.stormUntil = now + 30;
    const storm = now < this.stormUntil || (this.last?.action === "storm" && Math.abs(s.rpm) > .01 && !s.stage.indexing);
    const winding = s.windFromBehind || wind.error >= 50 || wind.bigTurn ||
      (this.last?.action === "winding" && wind.error > 15);
    // Before its first decision the miller takes over the stones as he finds them (the replay opens working, in gear).
    const loaded = this.last ? this.last.action === "all-in" || this.last.action === "chalk" : this.mill.engaged.n || this.mill.engaged.s;
    const uniform = s.cloth.every(setting => setting === s.cloth[0]) ? s.cloth[0] : null;
    const stalled = loaded && s.rpm <= .01 && !storm && !winding;
    if (this.powerLimit && (storm || Math.abs(wind.mean - this.powerLimit.speed10) >= 1)) this.powerLimit = undefined;
    if (stalled && uniform) {
      this.powerLimit = { maximumReef: Math.max(0, reefIndex(uniform) - 1), speed10: wind.mean };
    }
    const nominal = clothForWind(wind.trimSpeed);
    const target: Cloth = storm ? "bare" : clothSteps[Math.min(reefIndex(nominal), this.powerLimit?.maximumReef ?? 5)];
    if (target !== this.requestedCloth) {
      this.requestedCloth = target; this.requestedSince = now;
    }
    const reducing = uniform !== null && reefIndex(target) > reefIndex(uniform);
    const trim = target !== uniform && (storm || stalled || !this.last || !uniform || uniform === "bare" ||
      this.last.action === "reefing" || now - this.requestedSince >= (reducing ? 4 : 45));

    const load = desiredLoad(wind.mean);
    let action: MillerAction;
    if (storm) action = "storm";
    else if (winding) action = "winding";
    else if (trim || s.stage.indexing || now < this.nextStageAction) action = "reefing";
    else if (load === "sheltered" || load === "loose") action = load;
    // The stones go in once the loose sails are up to speed, as a miller lets them come up first (release 13): put in at
    // 2 rpm, the train dragged them below the working branch (at the filmed 4.1 m/s it only exists above ~5 rpm with the
    // worked charge) and they stalled, again and again. A loaded train comes out on a stall.
    else if (loaded ? stalled : !this.upToSpeed(s.rpm, now)) action = "starting";
    else action = load;
    if (action !== "starting") this.spinUp = undefined;

    const braked = action === "storm" || action === "winding" || action === "reefing" || action === "sheltered";
    const grinding = action === "chalk" || action === "all-in";
    let engaged = { n: grinding && chalkPair === "n", s: grinding && chalkPair === "s" };
    // Keep the already engaged stones on a moving train during braking. Dropping a large
    // resisting load during a squall can make even a braked rotor accelerate.
    if (braked && Math.abs(s.rpm) > .01 && !s.stage.indexing && this.last) engaged = { ...this.last.engaged };
    const brakeRope = braked ? 0 : 1, chopping = action === "all-in";
    // The winch holds its last target inside a 2° deadband instead of chasing every wind twitch.
    const lastHeading = this.last?.headingDeg;
    const headingDeg = lastHeading !== undefined && Math.abs(turn(lastHeading, wind.headingDeg)) < 2 ?
      lastHeading : wind.headingDeg;
    this.mill.setControls({ headingDeg, brakeRope, engaged, chopping });
    if (braked && (trim || s.stage.indexing)) this.stage(s, target, !winding && !wind.dangerNow && wind.mean >= 2);
    this.last = { action, headingDeg, targetCloth: target, brakeRope, engaged, chopping };
    this.ticksToReview = reviewTicks;
  }

  advance(seconds: number) {
    if (!Number.isFinite(seconds) || seconds < 0) throw new RangeError("invalid Tour time step");
    this.fraction += seconds * tickHz;
    let ticks = Math.floor(this.fraction + 1e-10);
    this.fraction -= ticks;
    while (ticks > 0) {
      if (!this.ticksToReview) this.review();
      const chunk = Math.min(ticks, this.ticksToReview);
      this.mill.advance(chunk / tickHz);
      this.ticksToReview -= chunk; ticks -= chunk;
    }
  }
}
