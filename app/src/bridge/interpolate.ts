// Display-only poses. Deliver events and read discrete controls from the original worker frames.
import type { Frame, MillReading } from "./protocol.ts";

export interface MillPose {
  timeS: number;
  rpm: number;
  /** Unwrapped radians keyed by GLB part, including each shaft. */
  angles: Record<string, number>;
  chiselHeightM: Record<string, number>;
}

type PoseReading = Pick<MillReading, "timeS" | "rpm" | "angles"> & {
  chisel: readonly { id: string; height: number }[];
};

export function interpolatePose(a: PoseReading, b: PoseReading, timeS: number): MillPose {
  const span = b.timeS - a.timeS;
  const fraction = span > 0 ? Math.max(0, Math.min(1, (timeS - a.timeS) / span)) : 1;
  const mix = (x: number, y: number) => fraction === 1 ? y : x + (y - x) * fraction;
  const angles: Record<string, number> = {};
  for (const id in b.angles) angles[id] = mix(a.angles[id] ?? b.angles[id], b.angles[id]);
  const chiselHeightM: Record<string, number> = {};
  for (const c of b.chisel) chiselHeightM[c.id] = mix(a.chisel.find(p => p.id === c.id)?.height ?? c.height, c.height);
  return { timeS: mix(a.timeS, b.timeS), rpm: mix(a.rpm, b.rpm), angles, chiselHeightM };
}

/** Buffer two publications. Render one interval behind the simulation using the main thread's monotonic clock. */
export class PoseBuffer {
  private previous?: Frame;
  private current?: Frame;
  private receivedMs = 0;

  get latest() { return this.current; }

  push(frame: Frame, receivedMs = performance.now()): boolean {
    if (this.current && frame.sequence <= this.current.sequence) return false;
    const old = this.current;
    const continuous = old && !old.paused && !frame.paused && frame.sequence === old.sequence + 1 &&
      frame.timing.droppedWallS === 0 && old.mill.timeS < frame.mill.timeS;
    this.previous = continuous ? old : frame;
    this.current = frame;
    this.receivedMs = receivedMs;
    return true;
  }

  sample(nowMs = performance.now()): MillPose | null {
    if (!this.current || !this.previous) return null;
    const start = this.previous.mill;
    return interpolatePose(start, this.current.mill, start.timeS + (nowMs - this.receivedMs) / 1000);
  }
}
