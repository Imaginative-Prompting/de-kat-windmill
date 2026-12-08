// Parts explain themselves: tap one for its Dutch and English name, what it does, where it is, its numbers (each with
// how sure we are) and what it's doing right now. Track captions say what each view shows and light up its parts.
// The words are the content lane's (src/content/); this file only shows them.

import { BufferGeometry, Color, Float32BufferAttribute, Mesh, Raycaster, Vector2 } from "three";
import type { Camera, Material, MeshBasicMaterial, MeshStandardMaterial, Object3D } from "three";
import { glossary, parts, sections } from "../content/parts.ts";
import type { Fact } from "../content/facts.ts";
import { trackCaptions } from "../content/tracks.ts";
import type { Mill } from "../model/mill.ts";
import { nodeName } from "../model/mill.ts";
import { glowMaterial, glowOverlays } from "../render/glow.ts";
import type { Rig } from "../model/rig.ts";
import type { Section, Track } from "../tour/types.ts";
import { resolveSheetSnap, sheetHeights } from "./selection.ts";
import type { SheetDetent } from "./selection.ts";

export type Lang = "en" | "nl";

const UI = {
  en: { now: "Now", record: "record", measured: "measured", estimated: "estimated", terms: "Words", close: "Close", about: "About this view" },
  nl: { now: "Nu", record: "vastgelegd", measured: "gemeten", estimated: "geschat", terms: "Woorden", close: "Sluiten", about: "Over dit beeld" },
};

/** A section's name in the chosen language (the content's names). */
export function sectionName(s: Section, lang: Lang): string {
  return sections[s]?.[lang] ?? s;
}

/** A track's title in the chosen language: its caption's, else the engine's own label. */
export function trackTitle(t: Track, lang: Lang): string {
  return trackCaptions[t.id]?.[lang].title ?? t.label;
}

// ── Highlight ────────────────────────────────────────────────────────────────────────────────────

const GLOW = new Color(0xe69f00); // Okabe–Ito orange

/**
 * Lights parts up by giving their meshes an emissive copy of their material; puts the originals back after. `set` holds
 * the glow (a part the visitor picked); `pulse` fades it out over a moment (a caption pointing at what a view shows), so
 * the true colours come back on their own: a held glow on a caption's parts tinted whole views orange (30 Nov).
 */
export class Highlighter {
  private saved = new Map<Mesh, Material | Material[]>();
  private glow: Color;
  private copies: MeshStandardMaterial[] = [];
  /** Every material this put on a mesh (its glow copies): the only ones it puts back over, and the only ones it disposes. */
  private made = new Set<Material>();
  /** The glow over lit parts that something else draws (a batch, a baked copy): one overlay per moving group. */
  private overlays: Mesh[] = [];
  /**
   * One overlay material for every pulse, never disposed (release 8: a fresh one per pulse compiled its shader on every
   * track's arrival, a hitch each time). `warm` carries it, hidden, so the loading screen's warm pass compiles it once.
   */
  private overlayMaterial: MeshBasicMaterial;
  readonly warm: Mesh;
  private fading: { from: number; t: number; seconds: number } | null = null;
  private anchorOf: (o: Object3D) => Object3D;
  /** `anchorOf`: a mesh's nearest moving node (batch.ts), so a glow over a turning part turns with it. */
  constructor(color: Color | number = GLOW, anchorOf: (o: Object3D) => Object3D = (o) => o.parent ?? o) {
    this.glow = new Color(color);
    this.anchorOf = anchorOf;
    this.overlayMaterial = glowMaterial(this.glow, 0);
    this.warm = new Mesh(new BufferGeometry().setAttribute("position", new Float32BufferAttribute([0, 0, 0, 0, 0, 0, 0, 0, 0], 3)), this.overlayMaterial);
    this.warm.visible = false;
    this.warm.name = "glow-warm";
    this.warm.frustumCulled = false;
  }

  set(nodes: Object3D[], strength = 0.35): void {
    this.clear();
    const stoodIn = new Set<Mesh>();
    for (const n of nodes) {
      n.traverse((o) => {
        const m = o as Mesh;
        // Batches (batch.ts) aren't the part: its own meshes are lit instead. A mesh drawn itself glows by its material's
        // emissive (no extra draw); one something else draws (a batch, a baked area's lit copy) gets the glow overlay.
        if (!m.isMesh || m.userData.batch || m.name === "glow" || this.saved.has(m)) return;
        if (!m.layers.isEnabled(0)) { stoodIn.add(m); return; }
        this.saved.set(m, m.material);
        const glow = (mat: Material) => {
          const c = mat.clone() as MeshStandardMaterial;
          this.made.add(c);
          if ("emissive" in c) { c.emissive = this.glow.clone(); c.emissiveIntensity = strength; this.copies.push(c); }
          return c;
        };
        m.material = Array.isArray(m.material) ? m.material.map(glow) : glow(m.material);
      });
    }
    if (stoodIn.size) {
      // Its opacity is the emissive's strength: measured on the shed and the stage at the dyke, the overlay at the same
      // number adds about what the emissive did: +30, +26, +0 on 8-bit RGB against its +34, +24, +4 (30 Nov).
      this.overlayMaterial.opacity = strength;
      this.overlays = glowOverlays(stoodIn, this.anchorOf, this.overlayMaterial);
    }
  }

  /** A glow that fades to nothing over `seconds` (ease-out), then puts the originals back. Needs `update` each frame. */
  pulse(nodes: Object3D[], strength = 0.28, seconds = 1.4): void {
    this.set(nodes, strength);
    this.fading = this.saved.size || this.overlays.length ? { from: strength, t: 0, seconds } : null;
  }

  update(dt: number): void {
    const f = this.fading;
    if (!f) return;
    f.t += dt;
    const u = Math.min(1, f.t / f.seconds);
    if (u >= 1) { this.clear(); return; }
    const k = f.from * (1 - u) * (1 - u);
    for (const c of this.copies) c.emissiveIntensity = k;
    this.overlayMaterial.opacity = k;
  }

  /** True while a pulse is fading. */
  get pulsing(): boolean {
    return this.fading !== null;
  }

  /** True while any part is lit. */
  get active(): boolean {
    return this.saved.size > 0 || this.overlays.length > 0;
  }

  clear(): void {
    // The original goes back only over the glow this put on. A part whose material something else swapped meanwhile
    // (the grey model's toggle; any later swap) keeps the newer one, which this never disposes: it disposed whatever the
    // part wore and put the saved material back, so a pulse ending after the toggle (or a part's card closing) left that
    // part in colour on the grey model, its grey material disposed (2 Dec, the review's check; highlighter.test.ts).
    for (const [m, original] of this.saved) {
      const now = Array.isArray(m.material) ? m.material : [m.material];
      if (now.every((c) => this.made.has(c))) m.material = original;
    }
    for (const c of this.made) c.dispose();
    this.made.clear();
    for (const o of this.overlays) { o.removeFromParent(); o.geometry.dispose(); }
    this.overlays = [];
    this.overlayMaterial.opacity = 0;
    this.saved.clear();
    this.copies = [];
    this.fading = null;
  }
}

// ── Picking ──────────────────────────────────────────────────────────────────────────────────────

/** The labelled part under a screen point (CSS px in the canvas), or null. */
export function pickPart(mill: Mill, camera: Camera, canvas: HTMLCanvasElement, x: number, y: number): string | null {
  const r = canvas.getBoundingClientRect();
  const ray = new Raycaster();
  ray.setFromCamera(new Vector2(((x - r.left) / r.width) * 2 - 1, -((y - r.top) / r.height) * 2 + 1), camera);
  ray.near = 0.05;
  ray.far = 200;
  ray.layers.enableAll(); // batched originals sit on a hidden layer (batch.ts); they're the parts
  const hits = ray.intersectObject(mill.root, true);
  for (const h of hits) {
    // A batch (batch.ts) stands for several parts: the part comes from its hidden originals, which the ray meets too.
    if (h.object.userData.batch) continue;
    const mat = (h.object as Mesh).material as Material | undefined;
    if (mat && !Array.isArray(mat) && mat.transparent && mat.opacity < 0.3) continue; // see through glass
    for (let o: Object3D | null = h.object; o; o = o.parent) {
      const n = nodeName(o);
      if (n.startsWith("part:") && parts[n.slice(5)]) return n.slice(5);
    }
  }
  return null;
}

// ── The card ─────────────────────────────────────────────────────────────────────────────────────

const SHAFTS = ["windshaft", "upright-shaft", "spindle-n", "spindle-s", "camshaft"];

/** What a part is doing now: its shaft's speed (or the runner's own, the chisels' strokes, the cap's heading). */
function liveLine(id: string, mill: Mill, rig: Rig, lang: Lang): string | null {
  const d = rig.drive;
  const rpm = (shaft: string) => Math.abs(d.rpm * (d.ratios.get(shaft) ?? 0));
  const fmt = (x: number, unit: string) => `${x.toFixed(x < 10 ? 1 : 0)} ${unit}`;
  if (id === "cap") return `${lang === "nl" ? "Kap naar" : "Facing"} ${Math.round(rig.heading)}°`;
  const runner = d.runners.find((r) => r.id === id);
  if (runner) return `${fmt((rpm(runner.spindle) * runner.trackRadiusM) / runner.runnerRadiusM, "rpm")} ${lang === "nl" ? "om de eigen as" : "about its axle"}`;
  const chisel = d.chisels.find((c) => c.id === id);
  if (chisel) return `${fmt(rpm("camshaft") * chisel.camsPerRev, lang === "nl" ? "slagen/min" : "strokes/min")}`;
  for (let o: Object3D | null = mill.parts.get(id) ?? null; o; o = o.parent) {
    const n = nodeName(o);
    if (n.startsWith("part:") && SHAFTS.includes(n.slice(5))) return fmt(rpm(n.slice(5)), "rpm");
  }
  return null;
}

function number(f: Fact, lang: Lang): string {
  const v = f.value;
  const unit = f.unit === "count" ? "" : f.unit === "rev/rev" ? "×" : ` ${f.unit}`;
  const text = f.unit === "count" ? String(Math.round(v)) : f.unit === "rev/rev" ? v.toFixed(3) : Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2);
  return `${text.replace(".", lang === "nl" ? "," : ".")}${unit}`;
}

export class PartCard {
  private el: HTMLElement;
  private dragEl: HTMLElement;
  private scrollEl: HTMLElement;
  private titleEl: HTMLElement;
  private subEl: HTMLElement;
  private liveRow: HTMLElement;
  private body: HTMLElement;
  private live: HTMLElement;
  private hideTimer = 0;
  private currentHeight = 0;
  detent: SheetDetent = "closed";
  id: string | null = null;
  private mill: Mill;
  private rig: Rig;
  lang: Lang = "en";
  onClose: () => void = () => {};
  /** Called with the active mobile sheet height in CSS px (0 on desktop or when closed) for camera view-offset sync. */
  onHeightChange: (heightPx: number) => void = () => {};

  constructor(el: HTMLElement, mill: Mill, rig: Rig) {
    this.el = el;
    this.mill = mill;
    this.rig = rig;
    this.dragEl = el.querySelector<HTMLElement>("[data-card-drag]")!;
    this.scrollEl = el.querySelector<HTMLElement>(".card-scroll")!;
    this.titleEl = el.querySelector<HTMLElement>(".card-title")!;
    this.subEl = el.querySelector<HTMLElement>(".card-sub")!;
    this.liveRow = el.querySelector<HTMLElement>(".card-live-row")!;
    this.body = el.querySelector<HTMLElement>(".card-body")!;
    this.live = el.querySelector<HTMLElement>(".card-live")!;
    el.querySelector("[data-close]")!.addEventListener("click", () => this.hide());
    this.scrollEl.addEventListener("scroll", () => this.updateScrollFade(), { passive: true });
    window.addEventListener("resize", () => this.syncLayout());
    this.bindDrag();
  }

  isMobileSheet(): boolean {
    return window.matchMedia("(max-width: 600px)").matches;
  }

  get heightPx(): number {
    return this.isMobileSheet() ? this.currentHeight : 0;
  }

  show(id: string): void {
    const p = parts[id];
    if (!p) return;
    const wasClosed = !this.id;
    this.id = id;
    window.clearTimeout(this.hideTimer);
    const L = this.lang, T = UI[L];
    const title = L === "nl" ? p.nl : p.en, sub = L === "nl" ? p.en : p.nl;
    const terms = glossary.filter((g) => g.partId === id).slice(0, 3);
    const esc = (s: string) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
    this.titleEl.lang = L;
    this.titleEl.textContent = title;
    this.subEl.lang = L === "nl" ? "en" : "nl";
    this.subEl.textContent = `${sub} · ${sectionName(p.section, L)}`;
    this.body.innerHTML = `
      <p class="what" lang="en">${esc(p.what)}</p>
      <p class="where" lang="en">${esc(p.location)}</p>
      ${p.numbers.length ? `<dl class="facts">${p.numbers.map((f) => `<div><dt lang="en">${esc(f.label)}</dt><dd>${esc(number(f, L))}<span class="conf conf-${f.confidence}" title="${T[f.confidence]}">${T[f.confidence]}</span></dd></div>`).join("")}</dl>` : ""}
      ${terms.length ? `<p class="terms-h">${T.terms}</p><dl class="terms">${terms.map((g) => `<div><dt lang="nl">${esc(g.nl)}</dt><dd lang="en">${esc(g.en)}: ${esc(g.meaning)}</dd></div>`).join("")}</dl>` : ""}
      ${p.note ? `<p class="note" lang="en">${esc(p.note)}</p>` : ""}`;
    this.scrollEl.scrollTop = 0;
    this.el.hidden = false;
    document.body.classList.add("part-open");
    const targetDetent: SheetDetent = wasClosed || this.detent === "closed" ? "peek" : this.detent;
    this.applyDetent(targetDetent);
    this.tick();
    requestAnimationFrame(() => {
      if (!this.id) return;
      this.el.classList.add("open");
      this.updateScrollFade();
    });
  }

  /** Set the mobile sheet detent ("peek" ~34%, "expanded" ~58%, or "closed"). */
  setDetent(detent: SheetDetent): void {
    if (detent === "closed") {
      this.hide();
      return;
    }
    if (!this.id) return;
    this.applyDetent(detent);
    requestAnimationFrame(() => this.updateScrollFade());
  }

  hide(instant = false): void {
    if (!this.id && this.el.hidden) return;
    window.clearTimeout(this.hideTimer);
    this.id = null;
    this.detent = "closed";
    this.currentHeight = 0;
    this.el.classList.remove("open", "dragging", "has-more");
    this.el.style.transform = "";
    document.body.classList.remove("part-open");
    this.onHeightChange(0);
    this.onClose();
    if (instant) {
      this.el.hidden = true;
      return;
    }
    this.hideTimer = window.setTimeout(() => {
      if (!this.id) this.el.hidden = true;
    }, 230);
  }

  /** Refresh the live line (called a few times a second). */
  tick(): void {
    if (!this.id) return;
    const line = liveLine(this.id, this.mill, this.rig, this.lang);
    this.liveRow.hidden = !line;
    if (line) this.live.textContent = `${UI[this.lang].now}: ${line}`;
  }

  private applyDetent(detent: Exclude<SheetDetent, "closed">): void {
    this.detent = detent;
    this.el.dataset.detent = detent;
    this.el.style.transform = "";
    if (this.isMobileSheet()) {
      const h = sheetHeights(window.innerHeight);
      const px = detent === "expanded" ? h.expandedPx : h.peekPx;
      this.currentHeight = px;
      this.el.style.height = `${px}px`;
      this.onHeightChange(px);
    } else {
      this.currentHeight = 0;
      this.el.style.height = "";
      this.onHeightChange(0);
    }
  }

  private syncLayout(): void {
    if (!this.id || this.detent === "closed") return;
    this.applyDetent(this.detent);
    this.updateScrollFade();
  }

  private updateScrollFade(): void {
    const more = this.scrollEl.scrollHeight - this.scrollEl.clientHeight - this.scrollEl.scrollTop > 8;
    this.el.classList.toggle("has-more", more);
  }

  private bindDrag(): void {
    let active: { id: number; startY: number; startH: number; lastY: number; lastT: number; vel: number; moved: number } | null = null;
    this.dragEl.addEventListener("pointerdown", (e) => {
      if (!this.id || !this.isMobileSheet()) return;
      if ((e.target as Element | null)?.closest("[data-close]")) return;
      e.preventDefault();
      try { this.dragEl.setPointerCapture(e.pointerId); } catch { /* synthetic pointers */ }
      const now = performance.now();
      active = { id: e.pointerId, startY: e.clientY, startH: this.currentHeight || sheetHeights(window.innerHeight).peekPx, lastY: e.clientY, lastT: now, vel: 0, moved: 0 };
      this.el.classList.add("dragging");
    });
    this.dragEl.addEventListener("pointermove", (e) => {
      if (!active || e.pointerId !== active.id) return;
      const now = performance.now();
      const dt = Math.max(1, now - active.lastT);
      active.vel = (e.clientY - active.lastY) / dt;
      active.lastY = e.clientY;
      active.lastT = now;
      const dy = e.clientY - active.startY;
      active.moved = Math.max(active.moved, Math.abs(dy));
      const h = sheetHeights(window.innerHeight);
      let nextH = active.startH - dy;
      // Soft rubber-band above expanded detent.
      if (nextH > h.expandedPx) {
        const extra = nextH - h.expandedPx;
        nextH = h.expandedPx + (extra * 48) / (extra + 48);
      }
      if (nextH < h.peekPx) {
        // Below peek: slide the sheet smoothly downward so swipe-down feels native.
        const drop = Math.max(0, h.peekPx - nextH);
        this.el.style.height = `${h.peekPx}px`;
        this.el.style.transform = `translate3d(0, ${drop.toFixed(1)}px, 0)`;
        this.currentHeight = Math.max(0, nextH);
        this.onHeightChange(Math.max(0, h.peekPx - drop));
      } else {
        this.el.style.transform = "";
        this.el.style.height = `${nextH.toFixed(1)}px`;
        this.currentHeight = nextH;
        this.onHeightChange(nextH);
      }
    });
    const finish = (e: PointerEvent) => {
      if (!active || e.pointerId !== active.id) return;
      const a = active;
      active = null;
      this.el.classList.remove("dragging");
      // Quick tap on the grabber bar toggles peek ↔ expanded.
      if (a.moved < 6 && (e.target as Element | null)?.closest("[data-grabber]")) {
        this.setDetent(this.detent === "expanded" ? "peek" : "expanded");
        return;
      }
      const heights = sheetHeights(window.innerHeight);
      const snap = resolveSheetSnap(this.currentHeight, a.vel, heights);
      this.setDetent(snap);
    };
    this.dragEl.addEventListener("pointerup", finish);
    this.dragEl.addEventListener("pointercancel", finish);
  }
}

/** The caption for the current track: shown on arrival, then out of the way; the (i) button brings it back. */
export class Caption {
  private el: HTMLElement;
  private timer = 0;
  lang: Lang = "en";
  visible = false;
  onChange: (partIds: readonly string[] | null) => void = () => {};

  constructor(el: HTMLElement) {
    this.el = el;
    el.addEventListener("click", () => this.hide());
  }

  show(trackId: string, seconds = 9): void {
    const c = trackCaptions[trackId];
    window.clearTimeout(this.timer);
    if (!c) { this.hide(); return; }
    const t = c[this.lang];
    this.el.innerHTML = "";
    const h = document.createElement("h3");
    h.textContent = t.title;
    const p = document.createElement("p");
    p.textContent = t.text;
    this.el.lang = this.lang;
    this.el.append(h, p);
    this.el.hidden = false;
    requestAnimationFrame(() => this.el.classList.add("show"));
    this.visible = true;
    this.onChange(c.partIds);
    if (seconds > 0) this.timer = window.setTimeout(() => this.hide(), seconds * 1000);
  }

  hide(): void {
    window.clearTimeout(this.timer);
    if (!this.visible) return;
    this.visible = false;
    this.el.classList.remove("show");
    this.onChange(null);
    window.setTimeout(() => { if (!this.visible) this.el.hidden = true; }, 400);
  }
}
