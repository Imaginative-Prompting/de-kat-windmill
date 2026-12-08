// The tour camera: rides one designated track at a time (design note, 30 Nov: on a track
// you stay on that track). Along the track it travels with momentum; independently it looks freely 360° in yaw and ±84° in
// pitch (design note, 2 Dec) and STAYS where you looked, with a one-tap smooth re-center back to the track's designed aim.
// Idle, it drifts gently along the track without fighting your look direction. Changing track is deliberate and smooth:
// a ~1 s flight, or a quick fade when a wall is in the way.
//
// No DOM here: input arrives as plain calls (look, travel, zoom, recenter, …) from input.ts, and tests can drive it in node.

import { CatmullRomCurve3, Euler, Matrix4, PerspectiveCamera, Quaternion, Vector3, MathUtils } from "three";
import { SoftAxis } from "./soft.ts";
import type { Track, V3 } from "./types.ts";

const DEG = Math.PI / 180;
const PITCH_MAX = 84 * DEG;

export interface Frames {
  /** The cap node's current world matrix (for tracks in the cap's frame). */
  cap(): Matrix4;
}

/**
 * Something fixed in the world that a path may not pass: the stage's safety gate across the cap-framed stage walk
 * (release 7). The camera keeps `clearM` from it (by `distance`, the app's horizontal distance to its footprint: it is
 * waist-high and the eye would otherwise pass over it) and turns back there as at a path end, on whichever side it is.
 */
export interface Fence {
  track: string;
  distance: (p: Vector3) => number;
  clearM: number;
  /** Changes whenever the fence's shape does (a gate swinging): the stretches are recomputed. */
  version?: () => number;
  /** Its distance once its current change completes (a gate about to swing: the whole sector it will sweep). A fence
   * that would drag the camera past its band hops the camera, faded, to where it is safe from this, instead of dragging
   * it along (1 Dec: a gate's clearing sector grew at ~4.6 m/s along the path and pulled the camera 7.7 cm a frame). */
  settled?: (p: Vector3) => number;
}
/** How far a drag may push past a fence's limit (the rest of `clearM` is never entered), metres. */
export const FENCE_BAND = 0.15;
/** A stretch between a fence and a path's end shorter than this is left for the other side (a fade). */
export const MIN_STRETCH = 2.0;

/** Is the straight line between two points blocked by the model? (decides fly or fade between tracks) */
export type Blocked = (a: Vector3, b: Vector3) => boolean;

export interface Pose {
  position: Vector3;
  quaternion: Quaternion;
  fov: number;
}

interface Runtime {
  track: Track;
  curve: CatmullRomCurve3;
  length: number;
}

interface Transition {
  kind: "fly" | "fade";
  from: Pose;
  /** Forward direction at the start (fly: the path leaves along it). */
  fromFwd: Vector3;
  t: number;
  duration: number;
  cut: boolean;
}

export interface TourCameraOptions {
  idleSeconds?: number;
}

export class TourCamera {
  readonly tracks: Track[];
  readonly runtimes = new Map<string, Runtime>();
  current: Runtime;
  /** Distance along the current track, metres. */
  readonly s = new SoftAxis({ decay: 0.55, stiffness: 60 });
  /** Look offsets from the designed framing, radians. */
  readonly yaw = new SoftAxis({ decay: 0.22, stiffness: 120 });
  readonly pitch = new SoftAxis({ decay: 0.22, stiffness: 120 });
  /** Vertical fov, degrees (at 16:9). */
  readonly fov = new SoftAxis({ decay: 0.15, stiffness: 120 });
  aspect = 16 / 9;
  /** Seconds since the last input. */
  idle = 0;
  attract = false;
  idleSeconds: number;
  /** True while smoothly easing look offsets back to the track's designed framing (or a framing nudge). */
  recentering = false;
  private pitchEasing = false;
  transition: Transition | null = null;
  /** 0 = clear, 1 = black (the fade between tracks). */
  fade = 0;
  private frames: Frames;
  private blocked: Blocked;
  private fences: Fence[] = [];
  /** The allowed stretches of the current track (arc length) for the cap as it was when computed, and that cap. */
  private stretches: [number, number][] | null = null;
  private stretchKey = "";
  /** The stretch the camera is on (sticky: the next is the one overlapping it most), or null (no fence on the path). */
  private stretch: [number, number] | null = null;
  private lastYaw0 = 0;
  // Scratch.
  private v1 = new Vector3();
  private v2 = new Vector3();
  private m3 = new Matrix4();

  constructor(tracks: Track[], frames: Frames, blocked: Blocked, opts: TourCameraOptions = {}) {
    if (!tracks.length) throw new Error("no tracks");
    this.tracks = tracks;
    this.frames = frames;
    this.blocked = blocked;
    this.idleSeconds = opts.idleSeconds ?? 7;
    for (const t of tracks) this.runtimes.set(t.id, buildRuntime(t));
    this.current = this.runtimes.get(tracks[0].id)!;
    this.enter(this.current, true);
  }

  get track(): Track {
    return this.current.track;
  }

  get length(): number {
    return this.current.length;
  }

  /** 0..1 along the current track (clamped; loops wrap). */
  get progress(): number {
    return MathUtils.clamp(this.s.value / this.current.length, 0, 1);
  }

  index(): number {
    return this.tracks.findIndex((t) => t.id === this.current.track.id);
  }

  // ── Changing tracks ──────────────────────────────────────────────────────────────────────────────

  setTrack(id: string, opts: { instant?: boolean; from?: Pose; startU?: number } = {}): void {
    const rt = this.runtimes.get(id);
    if (!rt) throw new Error(`no track ${id}`);
    const from = opts.from ?? this.pose();
    const fromFwd = new Vector3(0, 0, -1).applyQuaternion(from.quaternion);
    this.enter(rt, true, opts.startU);
    if (opts.instant) {
      this.transition = null;
      this.fade = 0;
      return;
    }
    const to = this.pose();
    const dist = from.position.distanceTo(to.position);
    const fly = dist < 30 && !this.blocked(from.position, to.position);
    this.transition = {
      kind: fly ? "fly" : "fade",
      from,
      fromFwd,
      t: 0,
      duration: fly ? MathUtils.clamp(0.7 + dist / 14, 0.8, 1.6) : 0.7,
      cut: false,
    };
    this.activity();
  }

  /**
   * Nearest clear point on any track to `pos` (design note, 2 Dec: "Back to track" goes to the nearest track).
   * Respects each path's active fence stretches and prefers an unblocked line of sight when two tracks are close.
   */
  nearestTrack(pos: Vector3): { id: string; u: number; distance: number } {
    const p = new Vector3();
    let best = { id: this.current.track.id, u: this.startU(this.current.track.id), distance: Infinity, score: Infinity };
    for (const t of this.tracks) {
      const rt = this.runtimes.get(t.id)!;
      const L = rt.length;
      const stretches = this.allowedStretches(rt);
      if (!stretches.length) continue;
      let trackBestS = stretches[0][0];
      let trackBestD = Infinity;
      const samples = Math.max(24, Math.ceil(L * 4));
      for (const [lo, hi] of stretches) {
        const span = hi - lo;
        const n = Math.max(2, Math.ceil((span / Math.max(1e-6, L)) * samples));
        for (let i = 0; i <= n; i++) {
          const s = lo + (span * i) / n;
          const d = this.pointAt(rt, s, p).distanceTo(pos);
          if (d < trackBestD) {
            trackBestD = d;
            trackBestS = s;
          }
        }
      }
      const pt = this.pointAt(rt, trackBestS, p);
      // Small tie-breaker bias against tracks on the other side of a solid wall or floor.
      const score = trackBestD + (this.blocked(pos, pt) ? 1.2 : 0);
      if (score < best.score) {
        best = { id: t.id, u: MathUtils.clamp(trackBestS / Math.max(1e-6, L), 0, 1), distance: trackBestD, score };
      }
    }
    return { id: best.id, u: best.u, distance: best.distance };
  }

  next(step = 1): void {
    const i = this.index();
    const n = this.tracks.length;
    this.setTrack(this.tracks[(((i + step) % n) + n) % n].id);
  }

  private enter(rt: Runtime, resetView: boolean, startU?: number): void {
    this.current = rt;
    const t = rt.track;
    const L = rt.length;
    const loop = t.kind === "loop";
    this.s.period = loop ? L : null;
    this.s.min = loop ? -Infinity : 0;
    this.s.max = loop ? Infinity : L;
    this.s.band = loop ? 1 : Math.min(0.8, L * 0.08);
    this.s.bandMin = this.s.bandMax = null;
    this.s.set(MathUtils.clamp(startU ?? t.start, 0, 1) * L);
    this.stretch = null;
    this.stretchKey = "";
    this.applyFences(true);
    // Free 360° look-around on every track (design note, 2 Dec): unrestricted yaw; pitch spans full ±84° in world space.
    this.yaw.period = null;
    this.yaw.min = -Infinity;
    this.yaw.max = Infinity;
    this.yaw.band = 1;
    this.pitch.min = -PITCH_MAX;
    this.pitch.max = PITCH_MAX;
    this.pitch.band = 5 * DEG;
    this.fov.min = t.fov[0];
    this.fov.max = t.fov[1];
    this.fov.band = (t.fov[1] - t.fov[0]) * 0.1 + 1;
    if (resetView) {
      this.yaw.set(0);
      this.pitch.set(0);
      this.fov.set(defaultFov(t));
    }
    this.cancelRecenter();
    this.lastYaw0 = 0;
    this.setAttract(false);
    this.syncPitchBounds();
  }

  // ── Input (called by input.ts) ───────────────────────────────────────────────────────────────────

  /** A pointer gesture or key touched the camera: ends attract mode. */
  activity(): void {
    this.idle = 0;
    if (this.attract) this.setAttract(false);
  }

  get busy(): boolean {
    return this.transition !== null;
  }

  look(dyaw: number, dpitch: number): void {
    if (this.busy) return;
    this.activity();
    this.cancelRecenter();
    this.syncPitchBounds();
    this.yaw.dragBy(dyaw);
    this.pitch.dragBy(dpitch);
  }

  lookRelease(vyaw: number, vpitch: number): void {
    this.yaw.release(vyaw);
    this.pitch.release(vpitch);
  }

  /** Signed yaw offset from the track's designed framing, wrapped to (−π, π] radians. */
  lookYawOffsetRad(): number {
    return wrapSignedPi(this.yaw.value);
  }

  /** Total angular deviation from the track's designed framing (radians). */
  lookOffsetRad(): number {
    return Math.hypot(this.lookYawOffsetRad(), this.pitch.value);
  }

  /** True when the visitor has looked away far enough to offer the one-tap Re-center pill. */
  needsRecenter(thresholdDeg = 20): boolean {
    return !this.busy && !this.recentering && this.lookOffsetRad() > thresholdDeg * DEG;
  }

  /** Smoothly ease yaw & pitch back to the track's designed framing along the shortest arc (yields immediately on drag). */
  recenter(): void {
    if (this.busy) return;
    this.activity();
    this.yaw.value = wrapSignedPi(this.yaw.value);
    this.yaw.held = false;
    this.pitch.held = false;
    this.recentering = true;
    this.yaw.home = 0;
    this.pitch.home = 0;
    this.yaw.homeStiffness = 42;
    this.pitch.homeStiffness = 42;
  }

  /** Smoothly ease pitch by `dpitch` radians (e.g. framing a tapped part above a bottom sheet); yields immediately on drag. */
  nudgePitch(dpitch: number): void {
    if (this.busy || !Number.isFinite(dpitch) || Math.abs(dpitch) < 1e-4) return;
    this.activity();
    this.syncPitchBounds();
    this.pitch.held = false;
    this.pitchEasing = true;
    this.pitch.home = MathUtils.clamp(this.pitch.value + dpitch, this.pitch.min, this.pitch.max);
    this.pitch.homeStiffness = 32;
  }

  private cancelRecenter(): void {
    if (!this.recentering && !this.pitchEasing) return;
    this.recentering = false;
    this.pitchEasing = false;
    this.yaw.home = null;
    this.pitch.home = null;
  }

  /** Keep pitch offset limits aligned with the track's current base pitch so full ±84° look works without dead zones. */
  private syncPitchBounds(): void {
    const rt = this.current;
    const p = this.pointAt(rt, this.s.value, this.v1);
    const dir = this.baseDirection(rt, p, this.v2);
    const horiz = Math.hypot(dir.x, dir.z);
    const pitch0 = Math.atan2(dir.y, Math.max(horiz, 1e-9)) + ((rt.track.look.mode !== "target" ? rt.track.look.pitch ?? 0 : 0) * DEG);
    this.pitch.min = -PITCH_MAX - pitch0;
    this.pitch.max = PITCH_MAX - pitch0;
  }

  /** Travel by a drag: metres along the track. */
  travel(ds: number): void {
    if (this.busy) return;
    this.activity();
    this.s.dragBy(ds);
  }

  travelRelease(v: number): void {
    this.s.release(v);
  }

  /** Travel by a trackpad scroll (no hold; the scroll's own inertia carries it). */
  travelNudge(ds: number): void {
    if (this.busy) return;
    this.activity();
    this.s.vel = 0;
    this.s.moveBy(ds);
  }

  /** A mouse-wheel notch or a tap of a key: a push that coasts. */
  travelImpulse(dv: number): void {
    if (this.busy) return;
    this.activity();
    this.s.vel += dv;
  }

  /** Held keys: cruise at `v` m/s (null to let go). */
  travelCruise(v: number | null): void {
    if (v !== null) this.activity();
    if (!this.attract) this.s.cruise = v;
    if (v !== null) this.s.cruiseTau = 0.25;
  }

  /** Scrub rail: head for a point (0..1) along the track; the camera eases there, and coasts on when let go. */
  railTo(u: number): void {
    if (this.busy) return;
    this.activity();
    this.railTarget = MathUtils.clamp(u, 0, 1) * this.current.length;
    this.s.held = true;
    this.s.vel = 0;
  }

  railRelease(): void {
    if (this.railTarget === null) return;
    this.railTarget = null;
    this.s.release(this.railVel);
  }

  get railing(): boolean {
    return this.railTarget !== null;
  }

  private railTarget: number | null = null;
  private railVel = 0;

  /** Zoom by a factor (<1 zooms in). */
  zoom(factor: number): void {
    if (this.busy) return;
    this.activity();
    this.fov.dragBy(this.fov.value * factor - this.fov.value);
    this.fov.held = false;
  }

  /** Look/travel radians per pixel and metres per pixel for drags: so the scene under the finger stays under it. */
  radPerPixel(viewHeightPx: number): number {
    return (this.effectiveFov() * DEG) / Math.max(1, viewHeightPx);
  }

  /**
   * Metres along the track for a drag of (dx, dy) pixels. The scene follows the finger: on an orbit, dragging right
   * swings the camera left round its subject. When the track runs into the screen, dragging down (pulling the world
   * towards you) or left goes forward. `horizontalOnly` for scheme B's one-finger travel.
   */
  travelForDrag(dx: number, dy: number, viewHeightPx: number, horizontalOnly = false): number {
    const p = this.pose();
    const t = this.tangentWorld(this.v1);
    // Tangent in camera space.
    const inv = p.quaternion.clone().invert();
    const tc = t.applyQuaternion(inv);
    const radPx = this.radPerPixel(viewHeightPx);
    const depth = MathUtils.clamp(this.subjectDistance(), 1.5, 25);
    const lateral = horizontalOnly ? Math.abs(tc.x) : Math.hypot(tc.x, tc.y);
    if (lateral > 0.3) {
      // Finger motion along the tangent's screen direction (screen y is down; camera y is up).
      const along = horizontalOnly ? dx * Math.sign(tc.x) : (dx * tc.x - dy * tc.y) / lateral;
      return (-along * radPx * depth) / lateral;
    }
    // Mostly into or out of the screen: forward is −z in camera space.
    const fwd = -tc.z >= 0 ? 1 : -1;
    const push = horizontalOnly ? -dx : dy - dx;
    const metresPerPx = Math.min(this.current.length, 8) / Math.max(1, viewHeightPx);
    return fwd * push * metresPerPx;
  }

  // ── Per frame ────────────────────────────────────────────────────────────────────────────────────

  update(dt: number): void {
    dt = Math.min(dt, 0.1);
    this.idle += dt;
    if (!this.attract && !this.transition && this.idle > this.idleSeconds && !this.s.held && !this.yaw.held) this.setAttract(true);

    if (this.railTarget !== null && dt > 0) {
      // Exponential approach to the rail's point (the short way round a loop).
      let gap = this.railTarget - this.s.value;
      if (this.s.period !== null) gap -= Math.round(gap / this.s.period) * this.s.period;
      const move = gap * (1 - Math.exp(-dt / 0.12));
      this.s.held = true;
      this.s.moveBy(move);
      this.railVel = move / dt;
    }

    this.applyFences(false);
    if (this.attract && this.current.track.kind === "path") {
      // Turn round before the ends of the stretch it may walk (the track's, or a fence's).
      const lo = this.s.min, hi = this.s.max;
      const drift = Math.abs(this.current.track.driftSpeed);
      const margin = Math.min((hi - lo) / 3, drift * this.s.cruiseTau + 0.4);
      if (this.s.cruise !== null) {
        if (this.s.cruise > 0 && this.s.value > hi - margin) this.s.cruise = -drift;
        else if (this.s.cruise < 0 && this.s.value < lo + margin) this.s.cruise = drift;
      }
    }
    this.s.update(dt);
    this.clampToFence();
    this.syncPitchBounds();
    this.yaw.update(dt);
    this.pitch.update(dt);
    this.fov.update(dt);
    if (this.recentering && Math.abs(this.yaw.value) < 1e-3 && Math.abs(this.pitch.value) < 1e-3 && Math.abs(this.yaw.vel) < 1e-3 && Math.abs(this.pitch.vel) < 1e-3) {
      this.yaw.set(0);
      this.pitch.set(0);
      this.cancelRecenter();
    } else if (this.pitchEasing && this.pitch.home !== null && Math.abs(this.pitch.value - this.pitch.home) < 1e-3 && Math.abs(this.pitch.vel) < 1e-3) {
      this.pitch.set(this.pitch.home);
      this.pitchEasing = false;
      this.pitch.home = null;
    }

    const tr = this.transition;
    if (tr) {
      tr.t += dt;
      if (tr.kind === "fade") {
        const half = tr.duration * 0.4;
        this.fade = tr.t < half ? tr.t / half : Math.max(0, 1 - (tr.t - half) / (tr.duration - half));
        if (tr.t >= half) tr.cut = true;
      }
      if (tr.t >= tr.duration) {
        this.transition = null;
        this.fade = 0;
        this.idle = 0;
      }
    }
  }

  private setAttract(on: boolean): void {
    this.attract = on;
    const t = this.current.track;
    if (on) {
      // Drift gently along the track while STAYING where the visitor looked (design note, 2 Dec): never yank yaw/pitch back.
      this.s.cruise = t.driftSpeed;
      this.s.cruiseTau = 2.0;
    } else {
      this.s.cruise = null;
      if (!this.recentering && !this.pitchEasing) {
        this.yaw.home = this.pitch.home = this.fov.home = null;
      }
    }
  }

  // ── Fences (release 7) ───────────────────────────────────────────────────────────────────────────

  /** What the paths may not pass (the app's, from the model). */
  setFences(fences: Fence[]): void {
    this.fences = fences;
    this.stretch = null;
    this.stretchKey = "";
    this.applyFences(true);
  }

  /** The stretches of a path (arc length) the camera may be on with the cap as it is now: [[0, L]] with no fence on it. */
  allowedStretches(rt: Runtime = this.current, settled = false): [number, number][] {
    const fs = this.fences.filter((f) => f.track === rt.track.id).map((f) => (settled && f.settled ? { ...f, distance: f.settled } : f));
    const L = rt.length;
    if (!fs.length || rt.track.kind !== "path") return [[0, L]];
    const n = Math.max(200, Math.ceil(L / 0.04));
    const p = new Vector3();
    const out: [number, number][] = [];
    let from: number | null = null;
    for (let i = 0; i <= n; i++) {
      const s = (L * i) / n;
      const ok = !fs.some((f) => f.distance(this.pointAt(rt, s, p)) < f.clearM);
      if (ok && from === null) from = s;
      if ((!ok || i === n) && from !== null) { out.push([from, ok ? s : (L * (i - 1)) / n]); from = null; }
    }
    return out.filter(([a, b]) => b > a);
  }

  /** Where a track starts (0..1) with its fences as the cap is now: its designed start, or the nearest point of the
   * stretch nearest it (as entering the track does). */
  startU(id: string): number {
    const rt = this.runtimes.get(id);
    if (!rt) return 0;
    const s = rt.track.start * rt.length, all = this.allowedStretches(rt);
    if (!all.length) return rt.track.start;
    const near = (x: [number, number]) => (s < x[0] ? x[0] - s : s > x[1] ? s - x[1] : 0);
    const x = all.reduce((a, b) => (near(b) < near(a) ? b : a));
    return MathUtils.clamp(s, x[0], x[1]) / rt.length;
  }

  /** Is a point along a track (0..1) inside a fence's clearance, with the cap as it is now (the checks skip it)? */
  blockedAt(id: string, u: number): boolean {
    const rt = this.runtimes.get(id);
    if (!rt) return false;
    const fs = this.fences.filter((f) => f.track === id);
    if (!fs.length || rt.track.kind !== "path") return false;
    const p = this.pointAt(rt, u * rt.length, new Vector3());
    return fs.some((f) => f.distance(p) < f.clearM);
  }

  /** The current path's limits from its fences: recomputed when the cap moves; the camera keeps its stretch (the one
   * overlapping its last most), and one squeezed below MIN_STRETCH hands it to the longest other by a fade. `entering`:
   * a new track (or new fences): the stretch holding the camera, or the nearest, without motion. */
  private applyFences(entering: boolean): void {
    const rt = this.current, L = rt.length;
    if (rt.track.kind !== "path" || !this.fences.some((f) => f.track === rt.track.id)) {
      if (this.stretch) { this.s.min = 0; this.s.max = L; this.s.bandMin = this.s.bandMax = null; this.stretch = null; }
      return;
    }
    const key = (rt.track.frame === "cap" ? Array.from(this.frames.cap().elements, (e) => e.toFixed(6)).join(",") : "world")
      + "|" + this.fences.map((f) => f.version?.() ?? 0).join(",");
    if (key !== this.stretchKey || !this.stretches) { this.stretches = this.allowedStretches(rt); this.stretchKey = key; }
    const all = this.stretches;
    if (!all.length) return; // nowhere to stand: leave the limits (a fence over the whole path is a model fault)
    const s = this.s.value, len = (x: [number, number]) => x[1] - x[0];
    let next: [number, number] | null = null;
    if (!entering && this.stretch) {
      // Sticky: the stretch overlapping the last one most (a fence moves continuously with the cap).
      let best = 0;
      for (const x of all) { const o = Math.min(x[1], this.stretch[1]) - Math.max(x[0], this.stretch[0]); if (o > best) { best = o; next = x; } }
    }
    if (!next) {
      // The one holding the camera, else the nearest.
      next = all.find((x) => s >= x[0] && s <= x[1]) ?? all.reduce((a, b) => (Math.min(Math.abs(s - a[0]), Math.abs(s - a[1])) <= Math.min(Math.abs(s - b[0]), Math.abs(s - b[1])) ? a : b));
    }
    const longest = all.reduce((a, b) => (len(b) > len(a) ? b : a));
    if (len(next) < MIN_STRETCH && len(longest) >= MIN_STRETCH && longest !== next && !this.transition) {
      // Squeezed between the fence and the path's end: over to the other side, faded (never walked through the fence),
      // as far beyond the fence as it was before it.
      const from = this.pose();
      const fence = next[0] > longest[1] ? next[0] : next[1]; // the fence lies between them
      const target = MathUtils.clamp(next[0] > longest[1] ? longest[1] - (s - fence) : longest[0] + (fence - s), longest[0], longest[1]);
      this.stretch = longest;
      this.setLimits(longest, L);
      this.s.set(target);
      this.transition = { kind: "fade", from, fromFwd: new Vector3(0, 0, -1).applyQuaternion(from.quaternion), t: 0, duration: 0.7, cut: false };
      return;
    }
    this.stretch = next;
    this.setLimits(next, L);
    if (entering) { this.s.set(MathUtils.clamp(s, next[0], next[1])); return; }
    // A fence closing on the camera faster than the band can hold it (it would be dragged by the hard stop): over, faded,
    // to the nearest point that stays clear once the fences' current changes complete, so it hops once, never walks.
    const over = s < next[0] - FENCE_BAND ? next[0] - FENCE_BAND - s : s > next[1] + FENCE_BAND ? s - next[1] - FENCE_BAND : 0;
    if (over > 0 && !this.transition) {
      const safe = this.allowedStretches(rt, true).filter((x) => len(x) > 2 * FENCE_BAND);
      if (!safe.length) return;
      const near = (x: [number, number]) => (s < x[0] ? x[0] - s : s > x[1] ? s - x[1] : 0);
      const to = safe.reduce((a, b) => (near(b) < near(a) ? b : a));
      const target = MathUtils.clamp(s, to[0] + FENCE_BAND, to[1] - FENCE_BAND);
      const from = this.pose();
      const hold = all.find((x) => target >= x[0] && target <= x[1]) ?? next;
      this.stretch = hold;
      this.setLimits(hold, L);
      this.s.set(target);
      this.transition = { kind: "fade", from, fromFwd: new Vector3(0, 0, -1).applyQuaternion(from.quaternion), t: 0, duration: 0.7, cut: false };
    }
  }

  private setLimits(x: [number, number], L: number): void {
    this.s.min = x[0];
    this.s.max = x[1];
    // A fence's side keeps a short band; the path's own ends keep theirs.
    this.s.bandMin = x[0] > 1e-6 ? FENCE_BAND : null;
    this.s.bandMax = x[1] < L - 1e-6 ? FENCE_BAND : null;
  }

  /** Never past a fence's band, whatever the motion (a fling, a fast wind of the cap): the hard stop. */
  private clampToFence(): void {
    if (!this.stretch) return;
    if (this.s.bandMin !== null && this.s.value < this.s.min - FENCE_BAND) { this.s.value = this.s.min - FENCE_BAND; this.s.vel = Math.max(0, this.s.vel); }
    if (this.s.bandMax !== null && this.s.value > this.s.max + FENCE_BAND) { this.s.value = this.s.max + FENCE_BAND; this.s.vel = Math.min(0, this.s.vel); }
  }

  // ── Where the camera is ──────────────────────────────────────────────────────────────────────────

  /** The camera's pose now (during a transition, the blend). */
  pose(out?: Pose): Pose {
    const pose = out ?? { position: new Vector3(), quaternion: new Quaternion(), fov: 60 };
    this.trackPose(pose);
    const tr = this.transition;
    if (!tr) return pose;
    if (tr.kind === "fade") {
      if (!tr.cut) {
        pose.position.copy(tr.from.position);
        pose.quaternion.copy(tr.from.quaternion);
        pose.fov = tr.from.fov;
      }
      return pose;
    }
    // Fly: a cubic Bézier leaving along the old view and arriving along the new one; orientation slerps.
    const u = smootherstep(MathUtils.clamp(tr.t / tr.duration, 0, 1));
    const p0 = tr.from.position, p3 = pose.position.clone();
    const d = p0.distanceTo(p3);
    const toFwd = new Vector3(0, 0, -1).applyQuaternion(pose.quaternion);
    const p1 = p0.clone().addScaledVector(tr.fromFwd, d * 0.25);
    const p2 = p3.clone().addScaledVector(toFwd, -d * 0.25);
    pose.position.copy(bezier(p0, p1, p2, p3, u));
    pose.quaternion.copy(tr.from.quaternion).slerp(pose.quaternion, u);
    pose.fov = MathUtils.lerp(tr.from.fov, pose.fov, u);
    return pose;
  }

  /** The pose on the current track, ignoring any transition. */
  trackPose(pose: Pose): Pose {
    const rt = this.current;
    const p = this.pointAt(rt, this.s.value, pose.position);
    const dir = this.baseDirection(rt, p, this.v2);
    let yaw0: number;
    const horiz = Math.hypot(dir.x, dir.z);
    if (horiz > 1e-4) {
      yaw0 = Math.atan2(-dir.x, -dir.z);
      this.lastYaw0 = yaw0;
    } else yaw0 = this.lastYaw0;
    if (rt.track.look.mode !== "target") yaw0 += (rt.track.look.yaw ?? 0) * DEG;
    const pitch0 = Math.atan2(dir.y, Math.max(horiz, 1e-9)) + ((rt.track.look.mode !== "target" ? rt.track.look.pitch ?? 0 : 0) * DEG);
    const e = new Euler(MathUtils.clamp(pitch0 + this.pitch.value, -PITCH_MAX, PITCH_MAX), yaw0 + this.yaw.value, 0, "YXZ");
    pose.quaternion.setFromEuler(e);
    pose.fov = this.fov.value;
    return pose;
  }

  /** The designed pose at a point along a track (for stills and hotspots). */
  designedPose(id: string, u: number): Pose {
    const rt = this.runtimes.get(id)!;
    const saved = { cur: this.current, s: this.s.value, y: this.yaw.value, p: this.pitch.value, f: this.fov.value, ly: this.lastYaw0 };
    this.current = rt;
    this.s.value = u * rt.length;
    this.yaw.value = this.pitch.value = 0;
    this.fov.value = defaultFov(rt.track);
    const pose = this.trackPose({ position: new Vector3(), quaternion: new Quaternion(), fov: 60 });
    this.current = saved.cur;
    this.s.value = saved.s;
    this.yaw.value = saved.y;
    this.pitch.value = saved.p;
    this.fov.value = saved.f;
    this.lastYaw0 = saved.ly;
    return pose;
  }

  /** Applies the pose to a three.js camera, widening the vertical fov on narrow (portrait) screens. */
  apply(camera: PerspectiveCamera): void {
    const pose = this.pose();
    camera.position.copy(pose.position);
    camera.quaternion.copy(pose.quaternion);
    camera.fov = effectiveFov(pose.fov, this.aspect, this.transition ? "width" : this.current.track.portrait, this.transition ? 100 : this.current.track.portraitFovMax);
    camera.near = this.transition ? Math.min(this.current.track.near ?? 0.05, 0.05) : this.current.track.near ?? 0.05;
    camera.updateProjectionMatrix();
  }

  effectiveFov(fov = this.fov.value): number {
    return effectiveFov(fov, this.aspect, this.current.track.portrait, this.current.track.portraitFovMax);
  }

  /** Where the camera sits on a track at distance s (world), extrapolating along the end tangent in the overscroll. */
  pointAt(rt: Runtime, s: number, out: Vector3): Vector3 {
    const L = rt.length;
    if (rt.track.kind === "loop") {
      rt.curve.getPointAt(wrap01(s / L), out);
    } else if (s < 0 || s > L) {
      const end = s < 0 ? 0 : 1;
      rt.curve.getPointAt(end, out);
      const tan = rt.curve.getTangentAt(end, this.v1);
      out.addScaledVector(tan, s < 0 ? s : s - L);
    } else rt.curve.getPointAt(s / L, out);
    return this.toWorld(rt, out);
  }

  /** The track's direction of travel (+s) at the camera, world. */
  tangentWorld(out: Vector3): Vector3 {
    const rt = this.current;
    const u = rt.track.kind === "loop" ? wrap01(this.s.value / rt.length) : MathUtils.clamp(this.s.value / rt.length, 0, 1);
    rt.curve.getTangentAt(u, out);
    if (rt.track.frame === "cap") out.transformDirection(this.frames.cap());
    return out.normalize();
  }

  /** Distance from the camera to what it's looking at (for drag scaling). */
  subjectDistance(): number {
    const rt = this.current;
    const p = this.pointAt(rt, this.s.value, new Vector3());
    const look = rt.track.look;
    if (look.mode === "target") return p.distanceTo(this.targetAt(rt, this.s.value / rt.length, new Vector3()));
    if (look.mode === "orbit-centre" && look.centre) {
      const c = this.toWorld(rt, vec(look.centre));
      return Math.hypot(c.x - p.x, c.z - p.z);
    }
    return 4;
  }

  /** What a target-mode track looks at, at u (world); null for the other look modes. */
  subjectWorld(id: string, u: number, out = new Vector3()): Vector3 | null {
    const rt = this.runtimes.get(id)!;
    return rt.track.look.mode === "target" ? this.targetAt(rt, u, out) : null;
  }

  /** The point a track's hotspot marks (world). */
  hotspotWorld(id: string, out = new Vector3()): Vector3 {
    const rt = this.runtimes.get(id)!;
    const t = rt.track;
    if (t.hotspot) return this.toWorld(rt, out.set(...t.hotspot));
    if (t.look.mode === "target") return this.targetAt(rt, t.start, out);
    if (t.look.mode === "orbit-centre" && t.look.centre) return this.toWorld(rt, out.set(...t.look.centre));
    return this.pointAt(rt, t.start * rt.length, out);
  }

  private baseDirection(rt: Runtime, p: Vector3, out: Vector3): Vector3 {
    const look = rt.track.look;
    const L = rt.length;
    if (look.mode === "target") {
      return this.targetAt(rt, this.s.value / L, out).sub(p);
    }
    if (look.mode === "orbit-centre") {
      const c = this.toWorld(rt, out.set(...(look.centre ?? centroid(rt.track.points))));
      return out.set(c.x - p.x, 0, c.z - p.z);
    }
    // along
    const ahead = look.ahead ?? 2;
    const s = this.s.value;
    const q = this.pointAt(rt, s + ahead, new Vector3());
    if (rt.track.kind === "path" && s + ahead > L) {
      // Near the end, aim along the end tangent so the view doesn't swing.
      const tan = rt.curve.getTangentAt(1, this.v1);
      if (rt.track.frame === "cap") tan.transformDirection(this.frames.cap());
      return out.copy(tan);
    }
    return out.copy(q).sub(p);
  }

  private targetAt(rt: Runtime, u: number, out: Vector3): Vector3 {
    const look = rt.track.look;
    if (look.targets?.length) {
      const ts = look.targets;
      const uu = rt.track.kind === "loop" ? wrap01(u) : MathUtils.clamp(u, 0, 1);
      if (uu <= ts[0].u) out.set(...ts[0].p);
      else if (uu >= ts[ts.length - 1].u) out.set(...ts[ts.length - 1].p);
      else {
        let i = 0;
        while (i < ts.length - 2 && uu > ts[i + 1].u) i++;
        const a = ts[i], b = ts[i + 1];
        const k = smootherstep((uu - a.u) / (b.u - a.u));
        out.set(...a.p).lerp(this.v1.set(...b.p), k);
      }
    } else out.set(...(look.target ?? centroid(rt.track.points)));
    return this.toWorld(rt, out);
  }

  private toWorld(rt: Runtime, v: Vector3): Vector3 {
    if (rt.track.frame === "cap") v.applyMatrix4(this.m3.copy(this.frames.cap()));
    return v;
  }
}

function buildRuntime(track: Track): Runtime {
  if (track.points.length < 2) throw new Error(`track ${track.id}: needs 2+ points`);
  const curve = new CatmullRomCurve3(track.points.map((p) => vec(p)), track.kind === "loop", "centripetal");
  curve.arcLengthDivisions = 400;
  let length = curve.getLength();
  curve.arcLengthDivisions = Math.max(400, Math.ceil(length * 40));
  curve.updateArcLengths();
  length = curve.getLength();
  return { track, curve, length };
}

export function defaultFov(t: Track): number {
  return t.fovDefault ?? t.fov[1];
}

/**
 * Vertical fov for the screen: at 16:9 the track's own. Narrower screens widen it so the sides aren't lost ("width"),
 * or, for a tall subject ("height"), only a little, so it still fills the height of a portrait phone.
 */
export function effectiveFov(fov: number, aspect: number, fit: "width" | "height" = "width", maxPortraitFov = 100): number {
  const cap = Math.max(fov, Math.min(100, maxPortraitFov));
  const keepH = 2 * Math.atan(Math.tan((fov * 0.92 * DEG) / 2) / Math.max(aspect, 0.2)) / DEG;
  if (fit === "height") return Math.min(cap, Math.max(fov, Math.min(keepH, fov * 1.3)));
  return Math.min(cap, Math.max(fov, keepH));
}

/**
 * How far the near-plane box reaches from the camera, at the track's widest view on a phone or a wide desktop. The clash
 * gate needs this much room round every point of a track, so a fitter that places a track keeps at least this much
 * (2 Dec: shaft-up was fitted with 12 cm of room while the gate needed 12.85; the model's sealed floor-1 gaps left 12.27).
 */
export function nearReach(t: Pick<Track, "fov" | "near" | "portrait" | "portraitFovMax">, near = t.near ?? 0.05): number {
  let worst = 0;
  for (const aspect of [390 / 844, 16 / 9, 21 / 9]) {
    const v = (effectiveFov(t.fov[1], aspect, t.portrait, t.portraitFovMax) * DEG) / 2;
    const h = Math.atan(Math.tan(v) * aspect);
    worst = Math.max(worst, near * Math.hypot(1, Math.tan(v), Math.tan(h)));
  }
  return worst;
}

function vec(p: V3): Vector3 {
  return new Vector3(p[0], p[1], p[2]);
}

function centroid(points: V3[]): V3 {
  const c: V3 = [0, 0, 0];
  for (const p of points) { c[0] += p[0]; c[1] += p[1]; c[2] += p[2]; }
  return [c[0] / points.length, c[1] / points.length, c[2] / points.length];
}

function wrap01(u: number): number {
  return ((u % 1) + 1) % 1;
}

function wrapSignedPi(a: number): number {
  const x = ((((a + Math.PI) % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI)) - Math.PI;
  return x === -Math.PI ? Math.PI : x;
}

export function smootherstep(x: number): number {
  x = MathUtils.clamp(x, 0, 1);
  return x * x * x * (x * (x * 6 - 15) + 10);
}

function bezier(p0: Vector3, p1: Vector3, p2: Vector3, p3: Vector3, t: number): Vector3 {
  const u = 1 - t;
  return new Vector3()
    .addScaledVector(p0, u * u * u)
    .addScaledVector(p1, 3 * u * u * t)
    .addScaledVector(p2, 3 * u * t * t)
    .addScaledVector(p3, t * t * t);
}
