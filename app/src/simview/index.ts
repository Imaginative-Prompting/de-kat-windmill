import { MillClient } from "../bridge/client.ts";
import type { MillPose } from "../bridge/interpolate.ts";
import type { BridgeOptions, Command, Frame, SimEvent } from "../bridge/protocol.ts";
import type { Rig } from "../model/rig.ts";
import type { BedChunks, BedMaps, ChipBurst, ScenePublication } from "./worker-visuals.ts";

export type SceneEvent = SimEvent | ChipBurst;
export type TourControl = Exclude<Command, { type: "init" } | { type: "step" }>;

export interface SceneFrame {
  pose: MillPose;
  frame: Frame;
  /** Surface references stay stable between texture publications. */
  maps?: BedMaps;
  /** The coarse pieces published with the maps, and a count that changes when either does. */
  chunks?: BedChunks;
  mapsVersion: number;
  dust?: ScenePublication["dust"];
  /** One-shot events due at or before pose.timeS, including any frames between draws. */
  events: SceneEvent[];
}

/** Keep Rig.apply's rest transforms, world-up chisel travel and cap carry. The slider
 * drive couples both stone wheels permanently; a real spindle can stop or coast. */
export function applyMillPose(rig: Rig, pose: MillPose) {
  const d = rig.drive;
  d.time = pose.timeS;
  d.sailAngle = pose.angles.windshaft;
  d.sailRate = pose.rpm * Math.PI / 30;
  d.capYaw = pose.angles.cap;
  for (const [id, state] of d.chiselState) state.height = pose.chiselHeightM[id] ?? 0;
  rig.apply();

  const uprightRatio = d.ratios.get("upright-shaft")!;
  for (const pair of ["n", "s"] as const) {
    const spindle = `spindle-${pair}`;
    const meshedAngle = pose.angles["upright-shaft"] * d.ratios.get(spindle)! / uprightRatio;
    rig.mill.parts.get(spindle)?.rotateY(pose.angles[spindle] - meshedAngle);
  }
  for (const runner of d.runners) {
    const spin = pose.angles[runner.id];
    if (spin === undefined) continue;
    const meshedAngle = pose.angles["upright-shaft"] * d.ratios.get(runner.spindle)! / uprightRatio;
    // Remove only the roll just applied by the rigid train. The GLB rest-yaw offset remains.
    const meshedRoll = meshedAngle * runner.trackRadiusM / runner.runnerRadiusM;
    rig.mill.parts.get(runner.id)?.rotateY(spin - meshedRoll);
  }
}

export class SimView {
  readonly client: MillClient;
  private rig: Rig;
  private unsubscribe: () => void;
  private maps?: BedMaps;
  private chunks?: BedChunks;
  private mapsVersion = 0;
  private pending: SceneEvent[] = [];

  /** Bind immediately to an existing scene-enabled client, or use open() to start one. */
  constructor(rig: Rig, client: MillClient) {
    this.rig = rig;
    this.client = client;
    const receive = (frame: Frame) => {
      if (frame.scene?.maps) { this.maps = frame.scene.maps; this.chunks = frame.scene.chunks; this.mapsVersion++; }
      const events: SceneEvent[] = [...frame.events, ...(frame.scene?.bursts ?? [])];
      if (events.length) this.pending.push(...events.sort((a, b) => a.timeS - b.timeS));
    };
    if (client.poses.latest) receive(client.poses.latest);
    this.unsubscribe = client.onFrame(receive);
  }

  static open(rig: Rig, options: BridgeOptions = {}) {
    return new SimView(rig, new MillClient({ ...options, scene: true,
      mill: { camSpecs: rig.drive.chisels, ...options.mill } }));
  }

  control(command: TourControl) { return this.client.send(command); }

  /** Call once per animation frame, before the camera and renderer read the mill. */
  render(nowMs = performance.now()): SceneFrame | null {
    const pose = this.client.poses.sample(nowMs), frame = this.client.poses.latest;
    if (!pose || !frame) return null;
    applyMillPose(this.rig, pose);
    let due = 0;
    while (due < this.pending.length && this.pending[due].timeS <= pose.timeS) due++;
    return { pose, frame, maps: this.maps, chunks: this.chunks, mapsVersion: this.mapsVersion, dust: frame.scene?.dust, events: this.pending.splice(0, due) };
  }

  /** The view owns the client passed to it. */
  close() {
    this.unsubscribe();
    this.pending = [];
    this.maps = undefined;
    this.chunks = undefined;
    this.client.close();
  }
}
