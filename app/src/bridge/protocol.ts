// Only structured-cloneable data crosses the worker boundary. Angles are unwrapped radians.
import type { MillSimulation, SimOptions } from "../sim/sim.ts";
import type { Pair, Shaft } from "../sim/drive.ts";
import type { Cloth } from "../sim/sails.ts";
import type { SailNumber } from "../sim/stage.ts";
import type { ChoppingTub, Dyewood, GrindBed, MaterialId } from "../sim/grind/index.ts";
import type { MillerDecision } from "../sim/miller/index.ts";
import type { ReferenceWind, WeatherOptions, WeatherSelection } from "../sim/weather.ts";
import type { ScenePublication } from "../simview/worker-visuals.ts";
import type { FeedController, FeedStation } from "../sim/grind/feed.ts";

export type Mode = "tour" | "miller";
export type WeatherInput = Omit<WeatherOptions, "fetch">;
export type Machinery = Pick<SimOptions, "engaged" | "chopping" | "brakeRope" | "headingDeg" | "pawl">;
export interface BridgeOptions {
  mode?: Mode;
  weather?: WeatherInput;
  mill?: Machinery & Pick<SimOptions, "initialRpm" | "cloth" | "camSpecs">;
  materials?: Partial<Record<Pair, MaterialId>>;
  wood?: Dyewood;
  seed?: number;
  paused?: boolean;
  displayHz?: 30 | 60;
  /** Publish spatial bed maps, runner contact dust and chip bursts for the 3D scene. */
  scene?: boolean;
}

export type Command =
  | { type: "init"; options: BridgeOptions }
  | { type: "mode"; mode: Mode }
  | { type: "weather"; weather: WeatherInput }
  | { type: "controls"; controls: Machinery }
  | { type: "cloth"; sail: SailNumber; setting: Cloth }
  | { type: "next-sail" | "cancel-sail" | "secure-cap" | "rehook" }
  | { type: "wind-cap"; direction: -1 | 1; effort: number }
  | { type: "winding-effort"; effort: number }
  | { type: "lift-rope"; lift?: number }
  | { type: "hook-rope" | "unhook-rope" | "release-rope" }
  | { type: "pawl"; engaged: boolean }
  | { type: "feed"; target: Pair | "tub"; kg: number; sizeM?: number }
  | { type: "clear"; pair: Pair; meshM: number }
  | { type: "transfer-chips"; pair: Pair }
  // The visitor's feeding (sim/grind/feed.ts on the worker's own beds and tub), refused in the miller's terms:
  // a shovelful of a material at a station, a sweep round a bed, sieving a bed into its material's bag, chips to the
  // Red Room bed.
  | { type: "shovel"; material: MaterialId; station: FeedStation; aim?: { angleRad: number; radiusM: number } }
  | { type: "sweep"; pair: Pair }
  | { type: "collect"; pair: Pair; meshM?: number }
  | { type: "move-chips" }
  // The app's opening view hands its moving mill to the live one: the sails' angle (rad) and speed as shown at atMs
  // (Date.now()), and the compass heading its cap is shown at.
  | { type: "takeover"; angle: number; rpm: number; headingDeg: number; atMs: number }
  // How fast simulated time runs against the wall clock: only by the visitor's choice, and shown as such.
  | { type: "speed"; factor: SpeedFactor }
  | { type: "pause" | "resume" }
  | { type: "step"; ticks: number }; // exact ticks while paused, for replay and measurement
export interface Request { id: number; command: Command }
export type SpeedFactor = 1 | 10 | 30;
export const speedFactors: readonly SpeedFactor[] = [1, 10, 30];
type Collected = Extract<ReturnType<FeedController["collect"]>, { accepted: true }>;
export type CommandResult = { accepted: boolean; reason?: string;
  product?: ReturnType<GrindBed["clear"]>; transfer?: ReturnType<ChoppingTub["transferTo"]>;
  /** A shovelful's mass, a sweep's moved mass. */
  kg?: number;
  /** A sieving: this sieving's product and the material's whole bag so far. */
  collected?: Pick<Collected, "material" | "retainedKg" | "message"> & { product: Omit<Collected["product"], "bins">; bag: Omit<Collected["bag"], "bins"> } };

export type MillReading = ReturnType<MillSimulation["snapshot"]>;
export type SimEvent =
  | { type: "sail-pass"; timeS: number; sail: SailNumber; direction: 1 | -1 }
  | { type: "chisel-strike"; timeS: number; id: string; count: number };

export interface Frame {
  sequence: number;
  mode: Mode;
  paused: boolean;
  mill: MillReading;
  shaftAngles: Record<Shaft, number>;
  machinery: { engaged: Record<Pair, boolean>; chopping: boolean };
  tour: MillerDecision | null;
  weather: Pick<WeatherSelection, "mode" | "source" | "provisional" | "originUnix"> & { reference: ReferenceWind };
  beds: Record<Pair, ReturnType<GrindBed["snapshot"]> & { material: MaterialId }>;
  tub: ReturnType<ChoppingTub["snapshot"]> & { wood: Dyewood };
  events: SimEvent[];
  /** The visitor's bags (feed.ts): fed and bagged per material touched so far. */
  bags: ReturnType<FeedController["bags"]>;
  /** Simulated seconds per wall second, as chosen (1 unless the visitor sped it up). */
  speed: SpeedFactor;
  scene?: ScenePublication;
  /** Simulation time advanced and total worker compute time for this publication. */
  timing: { simulatedS: number; computeMs: number; droppedWallS: number };
}
export type Reply =
  | { type: "frame"; frame: Frame }
  | { type: "ack"; id: number; result: CommandResult }
  | { type: "error"; id: number; message: string };
