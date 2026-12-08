// Pointer, wheel and key input → tour or free camera. Pointer Events only (iPhone Safari 13+, every desktop browser).
//
// Touch, scheme A: one finger looks; two fingers drag along the track; pinch zooms. (The rail at the bottom also travels.)
// Touch, scheme B: one finger: horizontal travels, vertical tilts; two fingers look; pinch zooms.
// Mouse, both: drag looks; wheel, ←/→ or A/D travel; Ctrl-wheel (trackpad pinch) or +/− zoom; [ ] or PgUp/PgDn change
// track; Esc opens the track list. Plus: ↑/↓ or W/S tilt, F free camera, H hides the interface.

import { VelocityTracker } from "./soft.ts";
import type { CameraController, CameraMode } from "./camera-controller.ts";
import type { TourCamera } from "./tour-camera.ts";
import type { FreeCamera } from "./free-camera.ts";

export type Scheme = "A" | "B";

export interface InputHost {
  tour: TourCamera;
  free: FreeCamera;
  /** Optional multi-mode camera controller (allows future modes like overview/air-orbit to receive look/zoom/push). */
  controller?: CameraController;
  mode(): CameraMode;
  scheme(): Scheme;
  viewHeight(): number;
  toggleList(): void;
  toggleFree(): void;
  /** Optional Overview mode toggle (O key). */
  toggleOverview?(): void;
  toggleExplode?(): void;
  toggleUi(): void;
  /** Smoothly re-center look direction (R key). */
  recenter?(): void;
  /** Called on any input (hides the first-run hint). */
  touched(): void;
  /** A tap (no drag) on `target` (a hotspot, or the view) at (x, y) CSS px. */
  tap(target: Element | null, x: number, y: number): void;
}

interface Ptr { id: number; x: number; y: number; type: string }

export class Input {
  private host: InputHost;
  private el: HTMLElement;
  private ptrs = new Map<number, Ptr>();
  private lookX = new VelocityTracker();
  private lookY = new VelocityTracker();
  private travelV = new VelocityTracker();
  private acc = { yaw: 0, pitch: 0, s: 0 };
  private lock: "none" | "x" | "y" = "none";
  private lockStart = { x: 0, y: 0 };
  private pinch = { d: 0, mx: 0, my: 0 };
  private keys = new Set<string>();
  private button = 0;
  private tapStart: { x: number; y: number; t: number; target: Element | null; moved: number } | null = null;

  constructor(el: HTMLElement, host: InputHost) {
    this.el = el;
    this.host = host;
    el.style.touchAction = "none";
    el.addEventListener("pointerdown", (e) => this.down(e));
    el.addEventListener("pointermove", (e) => this.movePtr(e));
    el.addEventListener("pointerup", (e) => this.up(e));
    el.addEventListener("pointercancel", (e) => this.up(e));
    el.addEventListener("lostpointercapture", (e) => this.up(e));
    el.addEventListener("wheel", (e) => this.wheel(e), { passive: false });
    el.addEventListener("contextmenu", (e) => e.preventDefault());
    // iOS Safari's own pinch-zoom of the page.
    for (const t of ["gesturestart", "gesturechange", "gestureend"]) document.addEventListener(t, (e) => e.preventDefault(), { passive: false } as AddEventListenerOptions);
    window.addEventListener("keydown", (e) => this.keyDown(e));
    window.addEventListener("keyup", (e) => this.keyUp(e));
    window.addEventListener("blur", () => { this.keys.clear(); this.applyKeys(); });
  }

  // ── Pointers ─────────────────────────────────────────────────────────────────────────────────────

  private down(e: PointerEvent): void {
    this.host.touched();
    try { this.el.setPointerCapture?.(e.pointerId); } catch { /* synthetic pointers in checks */ }
    this.ptrs.set(e.pointerId, { id: e.pointerId, x: e.clientX, y: e.clientY, type: e.pointerType });
    if (e.pointerType === "mouse") this.button = e.button;
    this.tapStart = this.ptrs.size === 1 ? { x: e.clientX, y: e.clientY, t: performance.now(), target: e.target as Element | null, moved: 0 } : null;
    this.restart();
  }

  private up(e: PointerEvent): void {
    if (!this.ptrs.has(e.pointerId)) return;
    this.release();
    this.ptrs.delete(e.pointerId);
    const tap = this.tapStart;
    if (tap && this.ptrs.size === 0 && e.type === "pointerup" && tap.moved < 8 && performance.now() - tap.t < 400) this.host.tap(tap.target, tap.x, tap.y);
    if (this.ptrs.size === 0) this.tapStart = null;
    this.restart();
  }

  /** The gesture changed (a finger added or lifted): start fresh trackers from the current fingers. */
  private restart(): void {
    const now = performance.now();
    this.acc = { yaw: 0, pitch: 0, s: 0 };
    for (const t of [this.lookX, this.lookY, this.travelV]) { t.reset(); t.add(now, 0); }
    this.lock = "none";
    const ps = [...this.ptrs.values()];
    if (ps.length === 1) this.lockStart = { x: ps[0].x, y: ps[0].y };
    if (ps.length >= 2) {
      this.pinch.d = Math.hypot(ps[0].x - ps[1].x, ps[0].y - ps[1].y);
      this.pinch.mx = (ps[0].x + ps[1].x) / 2;
      this.pinch.my = (ps[0].y + ps[1].y) / 2;
    }
  }

  /** Fingers lifted: hand the release velocities to the camera so it coasts. */
  private release(): void {
    const now = performance.now();
    const vy = this.lookX.velocity(now), vp = this.lookY.velocity(now), vs = this.travelV.velocity(now);
    const m = this.host.mode();
    if (m === "free") {
      this.host.free.lookRelease(vy, vp);
      return;
    }
    if (m !== "tour") {
      this.host.controller?.handler.lookRelease?.(vy, vp);
      return;
    }
    const t = this.host.tour;
    t.lookRelease(vy, vp);
    t.travelRelease(vs);
  }

  private movePtr(e: PointerEvent): void {
    const p = this.ptrs.get(e.pointerId);
    if (!p) return;
    const ps = [...this.ptrs.values()];
    const now = performance.now();
    if (this.tapStart) this.tapStart.moved = Math.max(this.tapStart.moved, Math.hypot(e.clientX - this.tapStart.x, e.clientY - this.tapStart.y));
    if (ps.length > 1) this.tapStart = null;
    if (ps.length === 1) {
      const dx = e.clientX - p.x, dy = e.clientY - p.y;
      p.x = e.clientX;
      p.y = e.clientY;
      this.one(dx, dy, p.type, now);
    } else if (ps.length >= 2) {
      p.x = e.clientX;
      p.y = e.clientY;
      const [a, b] = ps;
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
      const dx = mx - this.pinch.mx, dy = my - this.pinch.my;
      const zoom = this.pinch.d > 0 ? this.pinch.d / Math.max(1, d) : 1;
      this.pinch = { d, mx, my };
      this.two(dx, dy, zoom, now);
    }
  }

  private one(dx: number, dy: number, type: string, now: number): void {
    const h = this.host.viewHeight();
    const m = this.host.mode();
    if (m === "free") {
      const k = this.host.free.fov.value * (Math.PI / 180) / Math.max(1, h);
      this.lookBy(dx * k, dy * k, now, m);
      return;
    }
    if (m !== "tour") {
      const fov = this.host.controller?.pose().fov ?? 60;
      const k = (fov * (Math.PI / 180)) / Math.max(1, h);
      this.lookBy(dx * k, dy * k, now, m);
      return;
    }
    const t = this.host.tour;
    const k = t.radPerPixel(h);
    const mouse = type === "mouse" || type === "pen";
    if (mouse) {
      // Right or middle button travels; left looks.
      if (this.button === 1 || this.button === 2) this.travelBy(t.travelForDrag(dx, dy, h), now);
      else this.lookBy(dx * k, dy * k, now, "tour");
      return;
    }
    if (this.host.scheme() === "A") {
      this.lookBy(dx * k, dy * k, now, "tour");
      return;
    }
    // Scheme B: lock to the first clear direction, horizontal travels, vertical tilts.
    if (this.lock === "none") {
      const ps = [...this.ptrs.values()][0];
      const ox = ps.x - this.lockStart.x, oy = ps.y - this.lockStart.y;
      if (Math.hypot(ox, oy) < 8) return;
      this.lock = Math.abs(ox) > Math.abs(oy) ? "x" : "y";
      dx = ox;
      dy = oy;
    }
    if (this.lock === "x") this.travelBy(t.travelForDrag(dx, 0, h, true), now);
    else this.lookBy(0, dy * k, now, "tour");
  }

  private two(dx: number, dy: number, zoom: number, now: number): void {
    const h = this.host.viewHeight();
    const m = this.host.mode();
    if (m === "free") {
      // Two fingers: up and down (clash-safe); pinch zooms.
      this.host.free.move.z = 0;
      this.host.free.nudgeVertical(-dy * 0.01);
      if (zoom !== 1) this.host.free.zoom(zoom);
      return;
    }
    if (m !== "tour") {
      if (zoom !== 1 && Math.abs(zoom - 1) > 0.002) this.host.controller?.handler.zoom?.(zoom);
      return;
    }
    const t = this.host.tour;
    if (zoom !== 1 && Math.abs(zoom - 1) > 0.002) t.zoom(zoom);
    if (this.host.scheme() === "A") this.travelBy(t.travelForDrag(dx, dy, h), now);
    else {
      const k = t.radPerPixel(h);
      this.lookBy(dx * k, dy * k, now, "tour");
    }
  }

  private lookBy(dyaw: number, dpitch: number, now: number, mode: CameraMode): void {
    if (mode === "free") this.host.free.look(dyaw, dpitch);
    else if (mode === "tour") this.host.tour.look(dyaw, dpitch);
    else this.host.controller?.handler.look?.(dyaw, dpitch);
    this.acc.yaw += dyaw;
    this.acc.pitch += dpitch;
    this.lookX.add(now, this.acc.yaw);
    this.lookY.add(now, this.acc.pitch);
  }

  private travelBy(ds: number, now: number): void {
    this.host.tour.travel(ds);
    this.acc.s += ds;
    this.travelV.add(now, this.acc.s);
  }

  // ── Wheel ────────────────────────────────────────────────────────────────────────────────────────

  private wheel(e: WheelEvent): void {
    e.preventDefault();
    this.host.touched();
    const lines = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1;
    const dy = e.deltaY * lines, dx = e.deltaX * lines;
    if (e.ctrlKey) {
      // Trackpad pinch (and Ctrl-wheel): zoom.
      const f = Math.exp(dy * 0.01);
      const m = this.host.mode();
      if (m === "free") this.host.free.zoom(f);
      else if (m === "tour") this.host.tour.zoom(f);
      else this.host.controller?.handler.zoom?.(f);
      return;
    }
    const d = Math.abs(dy) >= Math.abs(dx) ? dy : dx;
    const m = this.host.mode();
    if (m === "free") {
      this.host.free.push(-d * 0.01);
      return;
    }
    if (m !== "tour") {
      this.host.controller?.handler.push?.(-d * 0.01);
      return;
    }
    const t = this.host.tour;
    // A notched mouse wheel (big round steps) gets a push that coasts; a trackpad's fine deltas move directly.
    const notched = e.deltaMode !== 0 || (Math.abs(d) >= 50 && Number.isInteger(d));
    const metresPerPx = Math.min(t.length, 12) / 900;
    if (notched) t.travelImpulse(Math.sign(d) * Math.min(3, Math.abs(d) / 100) * 1.1);
    else t.travelNudge(d * metresPerPx);
  }

  // ── Keys ─────────────────────────────────────────────────────────────────────────────────────────

  private keyDown(e: KeyboardEvent): void {
    if ((e.target as HTMLElement)?.closest?.("input, textarea, select")) return;
    const k = e.key;
    const t = this.host.tour;
    if (k === "Escape") { this.host.toggleList(); return; }
    if (k === "[" || k === "PageUp") { t.next(-1); e.preventDefault(); return; }
    if (k === "]" || k === "PageDown") { t.next(1); e.preventDefault(); return; }
    if (k === "+" || k === "=") {
      const m = this.host.mode();
      if (m === "free") this.host.free.zoom(0.9);
      else if (m === "tour") t.zoom(0.9);
      else this.host.controller?.handler.zoom?.(0.9);
      return;
    }
    if (k === "-" || k === "_") {
      const m = this.host.mode();
      if (m === "free") this.host.free.zoom(1.11);
      else if (m === "tour") t.zoom(1.11);
      else this.host.controller?.handler.zoom?.(1.11);
      return;
    }
    if (k === "f" || k === "F") { this.host.toggleFree(); return; }
    if (k === "o" || k === "O") { this.host.toggleOverview?.(); return; }
    if (k === "x" || k === "X") { this.host.toggleExplode?.(); return; }
    if (k === "r" || k === "R") { this.host.recenter ? this.host.recenter() : this.host.tour.recenter(); return; }
    if (k === "h" || k === "H") { this.host.toggleUi(); return; }
    const held = ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "a", "d", "w", "s", "A", "D", "W", "S", "q", "e", "Q", "E", " ", "Shift"];
    if (held.includes(k)) {
      this.host.touched();
      this.keys.add(k.length === 1 ? k.toLowerCase() : k);
      this.applyKeys();
      if (k.startsWith("Arrow") || k === " ") e.preventDefault();
    }
  }

  private keyUp(e: KeyboardEvent): void {
    this.keys.delete(e.key.length === 1 ? e.key.toLowerCase() : e.key);
    this.applyKeys();
  }

  /** Held keys → cruise along the track (tour) or movement (free). Tilt keys turn at a steady rate each frame. */
  private applyKeys(): void {
    const K = this.keys;
    const right = (K.has("ArrowRight") || K.has("d") ? 1 : 0) - (K.has("ArrowLeft") || K.has("a") ? 1 : 0);
    const upDown = (K.has("ArrowUp") || K.has("w") ? 1 : 0) - (K.has("ArrowDown") || K.has("s") ? 1 : 0);
    const fast = K.has("Shift") ? 2.2 : 1;
    if (this.host.mode() === "free") {
      const f = this.host.free;
      f.move.set(upDown, right, (K.has("e") || K.has(" ") ? 1 : 0) - (K.has("q") ? 1 : 0));
      f.speed = 2.2 * fast;
      this.tilt = 0;
      return;
    }
    if (this.host.mode() !== "tour") {
      this.orbitRight = right * fast;
      this.tilt = upDown * fast;
      return;
    }
    const t = this.host.tour;
    if (right === 0) t.travelCruise(null);
    else {
      // → moves the camera rightwards on screen (as dragging the world left would).
      const dir = Math.sign(t.travelForDrag(-100, 0, this.host.viewHeight(), true)) || 1;
      t.travelCruise(right * dir * 1.3 * fast);
    }
    this.orbitRight = 0;
    this.tilt = upDown;
  }

  /** Held ↑/↓ in the tour, or arrows/WASD in registered modes (overview). */
  private tilt = 0;
  private orbitRight = 0;

  update(dt: number): void {
    const m = this.host.mode();
    if (this.tilt && m === "tour") {
      const t = this.host.tour;
      t.look(0, this.tilt * 0.9 * dt);
      t.lookRelease(0, 0);
    } else if ((this.tilt || this.orbitRight) && m !== "tour" && m !== "free") {
      this.host.controller?.handler.look?.(-this.orbitRight * 1.1 * dt, this.tilt * 0.85 * dt);
      this.host.controller?.handler.lookRelease?.(0, 0);
    }
  }
}
