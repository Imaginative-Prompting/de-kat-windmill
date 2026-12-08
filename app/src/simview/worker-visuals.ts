// Called only in a scene-enabled worker, on the beds and cuts that did the work.
import { pairGeometry } from "../sim/grind/geometry.ts";
import { bedMaps, chipSpray, coarseChunks, runnerDust } from "../sim/grind/visual.ts";
import type { ChipCut, GrindBed } from "../sim/grind/index.ts";
import type { Pair } from "../sim/drive.ts";
import type { MillReading } from "../bridge/protocol.ts";

export type BedMaps = Record<Pair, ReturnType<typeof bedMaps>>;
/** The coarse pieces on each bed (visual.ts coarseChunks: stable ids, the bed's own angle frame). */
export type BedChunks = Record<Pair, ReturnType<typeof coarseChunks>>;
export type ChipBurst = ReturnType<typeof chipSpray> & { type: "chip-spray"; timeS: number };
export interface ScenePublication {
  maps?: BedMaps;
  /** With every maps publication. */
  chunks?: BedChunks;
  dust: Record<Pair, ReturnType<typeof runnerDust>>;
  bursts: ChipBurst[];
}

export class ScenePublisher {
  private seed: number;
  private bursts: ChipBurst[] = [];
  private nextMapTime = 0;

  constructor(seed: number) { this.seed = seed; }

  recordCuts(cuts: readonly ChipCut[], timeS: number) {
    for (const cut of cuts) {
      const burst = chipSpray(cut, this.seed);
      if (burst.chips.length) this.bursts.push({ type: "chip-spray", timeS, ...burst });
    }
  }

  bedsChanged() { this.nextMapTime = 0; }

  /** `speed`: simulated seconds per wall second (the visitor's choice): the maps stay at 4 Hz of the wall clock. */
  sample(beds: Record<Pair, GrindBed>, mill: MillReading, engaged: Record<Pair, boolean>, paused: boolean, speed = 1): ScenePublication {
    const dust = (p: Pair) => runnerDust(beds[p], pairGeometry[p], engaged[p] && mill.brake.lift === 1 ? mill.shafts[`spindle-${p}`].omega : 0);
    const scene: ScenePublication = { dust: { n: dust("n"), s: dust("s") }, bursts: this.bursts };
    this.bursts = [];
    // Pigment textures change slowly. Publish at 4 Hz, on a shovel/sieve, and when parked
    // so a renderer attaching to a paused client can recover the complete current surface.
    if (paused || mill.timeS >= this.nextMapTime) {
      scene.maps = { n: bedMaps(beds.n, pairGeometry.n), s: bedMaps(beds.s, pairGeometry.s) };
      scene.chunks = { n: coarseChunks(beds.n, pairGeometry.n, this.seed), s: coarseChunks(beds.s, pairGeometry.s, this.seed + 1) };
      // At x30 a quarter of a simulated second is every display frame: the renderer rebuilt both beds 60 times a second
      // (p95 21 ms on the phone, 30 Nov). A quarter of a wall second at any speed.
      this.nextMapTime = mill.timeS + .25 * speed;
    }
    return scene;
  }
}
