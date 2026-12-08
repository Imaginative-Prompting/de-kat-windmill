// One axis of camera motion with momentum and soft (rubber-band) limits, or wrapping for loops. Plain math, no DOM.
//
// - While held (a finger or mouse on it), the value follows the input directly; pushing past a limit gets
//   progressively harder (iOS-style overscroll).
// - When let go, it coasts with the release velocity and slows exponentially; past a limit it springs back,
//   critically damped, so it never bounces.
// - It can be steered: towards a cruising velocity (attract-mode drift, held arrow keys), or home to a value
//   (easing back to the designed framing).

export interface SoftAxisOptions {
  min?: number;
  max?: number;
  /** Wrap period (for a loop). If set, min/max are ignored. */
  period?: number;
  /** Seconds for the coasting velocity to fall to 1/e. */
  decay?: number;
  /** Spring stiffness (1/s²) pulling back inside the limits. */
  stiffness?: number;
  /** Overscroll band: how far past a limit a drag can reach, roughly (same units as the value). */
  band?: number;
}

export class SoftAxis {
  value = 0;
  vel = 0;
  held = false;
  min: number;
  max: number;
  period: number | null;
  decay: number;
  stiffness: number;
  band: number;
  /** A band for one side only (null: `band`): a path's fence keeps a short one, so no drag reaches what it fences. */
  bandMin: number | null = null;
  bandMax: number | null = null;
  /** Cruise velocity to approach when not held (null = coast and decay). */
  cruise: number | null = null;
  /** Seconds to reach the cruise velocity (1/e). */
  cruiseTau = 1.5;
  /** Home value to ease to when not held (null = none). */
  home: number | null = null;
  /** Home spring stiffness (1/s²). */
  homeStiffness = 1;

  constructor(o: SoftAxisOptions = {}) {
    this.period = o.period ?? null;
    this.min = o.min ?? -Infinity;
    this.max = o.max ?? Infinity;
    this.decay = o.decay ?? 0.35;
    this.stiffness = o.stiffness ?? 90;
    this.band = o.band ?? (Number.isFinite(this.max - this.min) ? (this.max - this.min) * 0.12 : 1);
  }

  /** How far past the nearest limit the value is (signed: + above max, − below min, 0 inside). */
  excess(v = this.value): number {
    if (this.period !== null) return 0;
    if (v > this.max) return v - this.max;
    if (v < this.min) return v - this.min;
    return 0;
  }

  /** Move by a drag delta. Pushing outward past a limit is resisted, and can never reach beyond about 1 band. */
  dragBy(d: number): void {
    this.held = true;
    this.vel = 0;
    this.moveBy(d);
  }

  /** Move by `d` without holding (a wheel tick on a trackpad); the same resistance past the limits. */
  moveBy(d: number): void {
    if (this.period !== null) {
      this.value = wrap(this.value + d, this.period);
      return;
    }
    // Past a limit the drag works in a "raw" overscroll coordinate that the shown value approaches but never passes
    // one band beyond the limit: shown = b·raw / (b + raw). Moving back in undoes the overscroll first.
    this.value = this.fromRaw(this.toRaw(this.value) + d);
  }

  private toRaw(v: number): number {
    if (v > this.max) { const b = this.bandMax ?? this.band, e = Math.min(v - this.max, b * 0.999); return this.max + (b * e) / (b - e); }
    if (v < this.min) { const b = this.bandMin ?? this.band, e = Math.min(this.min - v, b * 0.999); return this.min - (b * e) / (b - e); }
    return v;
  }

  private fromRaw(r: number): number {
    if (r > this.max) { const b = this.bandMax ?? this.band, x = r - this.max; return this.max + (b * x) / (b + x); }
    if (r < this.min) { const b = this.bandMin ?? this.band, x = this.min - r; return this.min - (b * x) / (b + x); }
    return r;
  }

  /** Let go with a velocity (units/s). */
  release(vel: number): void {
    this.held = false;
    this.vel = this.excess() !== 0 ? vel * 0.3 : vel;
  }

  /** Jump without motion. */
  set(v: number): void {
    this.value = this.period !== null ? wrap(v, this.period) : v;
    this.vel = 0;
  }

  update(dt: number): void {
    if (this.held || !(dt > 0)) return;
    // Substeps keep the spring stable whatever the frame time.
    const n = Math.max(1, Math.ceil(dt / (1 / 120)));
    const h = dt / n;
    for (let i = 0; i < n; i++) {
      const ex = this.excess();
      let acc: number;
      if (ex !== 0) {
        const k = this.stiffness;
        acc = -k * ex - 2 * Math.sqrt(k) * this.vel;
      } else if (this.home !== null) {
        const k = this.homeStiffness;
        acc = -k * (this.value - this.home) - 2 * Math.sqrt(k) * this.vel;
      } else if (this.cruise !== null) {
        acc = (this.cruise - this.vel) / this.cruiseTau;
      } else {
        acc = -this.vel / this.decay;
      }
      this.vel += acc * h;
      this.value += this.vel * h;
      if (this.period !== null) this.value = wrap(this.value, this.period);
      // Snap tiny residuals so a settled axis is exactly still.
      if (ex !== 0 && Math.abs(this.excess()) < 1e-6 && Math.abs(this.vel) < 1e-4) {
        this.value = Math.min(this.max, Math.max(this.min, this.value));
        this.vel = 0;
      }
    }
  }
}

export function wrap(v: number, p: number): number {
  return ((v % p) + p) % p;
}

/**
 * Release velocity from recent samples (time ms, value): a least-squares slope over the last `windowMs`, so one jittery
 * last sample can't fling the camera.
 */
export class VelocityTracker {
  private samples: { t: number; v: number }[] = [];
  private windowMs: number;
  constructor(windowMs = 90) {
    this.windowMs = windowMs;
  }
  reset(): void {
    this.samples.length = 0;
  }
  add(t: number, cumulative: number): void {
    this.samples.push({ t, v: cumulative });
    while (this.samples.length > 2 && t - this.samples[0].t > this.windowMs) this.samples.shift();
  }
  /** Units per second at time `now` (0 if the pointer has been still for longer than the window). */
  velocity(now: number): number {
    const s = this.samples;
    if (s.length < 2 || now - s[s.length - 1].t > this.windowMs * 0.7) return 0;
    let mt = 0, mv = 0;
    for (const p of s) { mt += p.t; mv += p.v; }
    mt /= s.length; mv /= s.length;
    let num = 0, den = 0;
    for (const p of s) { num += (p.t - mt) * (p.v - mv); den += (p.t - mt) ** 2; }
    return den > 0 ? (num / den) * 1000 : 0;
  }
}
