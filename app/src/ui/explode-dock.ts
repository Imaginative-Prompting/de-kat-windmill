// The exploded view's dock (r13): play, the slider, the free camera, close. Play and the slider drive the same
// `set(a)` as window.__windmill.explode; the view itself has no clock of its own (render/explode.ts).

import type { Lang } from "./labels.ts";

/** Seconds from closed to open, from open to closed, and to close up when the visitor leaves. */
export const OPEN_S = 6;
export const CLOSE_S = 4;
export const LEAVE_S = 1.2;

/** Open, but by so little that it looks closed: the opening's first frame, which pays for what only drawing makes. */
export const AJAR = 1e-4;

/** One frame of playing: the amount after `dt` seconds going `dir`, over `seconds` for the whole way. */
export function playStep(a: number, dir: 1 | -1, dt: number, seconds: number): { a: number; done: boolean } {
  const next = a + (dir * Math.max(0, dt)) / seconds;
  return next >= 1 ? { a: 1, done: true } : next <= 0 ? { a: 0, done: true } : { a: next, done: false };
}

const WORDS = {
  en: { play: "Play", pause: "Pause", range: "How far the mill is opened", free: "Free", freeOn: "Free camera", close: "Close the exploded view", button: "Exploded view", title: "Exploded view", whole: "Whole mill" },
  nl: { play: "Afspelen", pause: "Pauzeren", range: "Hoe ver de molen open is", free: "Vrij", freeOn: "Vrije camera", close: "Explosieweergave sluiten", button: "Explosieweergave", title: "Explosieweergave", whole: "Hele molen" },
} as const;

export const explodeWords = (lang: Lang) => WORDS[lang === "nl" ? "nl" : "en"];

export interface DockHost {
  get(): number;
  set(a: number): void;
  toggleFree(): void;
  /** The visitor asked to leave: the mill has closed up. */
  left(): void;
  /** The close button. */
  leave(): void;
}

export class ExplodeDock {
  private readonly bar: HTMLElement;
  private readonly playBtn: HTMLButtonElement;
  private readonly range: HTMLInputElement;
  private readonly freeBtn: HTMLButtonElement;
  private readonly host: DockHost;
  private lang: Lang = "en";
  private dir: 0 | 1 | -1 = 0;
  private leaving = false;
  private dragging = false;
  private waiting = 0;
  private shown = -1;

  constructor(bar: HTMLElement, host: DockHost) {
    this.bar = bar;
    this.host = host;
    const find = <T extends HTMLElement>(id: string) => bar.querySelector<T>(`#${id}`)!;
    this.playBtn = find("explode-play");
    this.range = find("explode-range");
    this.freeBtn = find("explode-free");
    this.playBtn.addEventListener("click", () => this.toggle());
    // A hand on the slider takes over from play.
    this.range.addEventListener("pointerdown", () => { this.dragging = true; this.stop(); });
    for (const up of ["pointerup", "pointercancel", "change"]) this.range.addEventListener(up, () => { this.dragging = false; });
    this.range.addEventListener("input", () => {
      this.stop();
      this.host.set(Number(this.range.value) / 1000);
      this.draw();
    });
    this.freeBtn.addEventListener("click", () => this.host.toggleFree());
    find<HTMLButtonElement>("explode-close").addEventListener("click", () => this.host.leave());
  }

  get open(): boolean {
    return !this.bar.hidden;
  }

  get playing(): boolean {
    return this.dir !== 0;
  }

  /** Play starts once `ready` has settled (the pieces cut and compiled: no stall in the middle of the opening). */
  show(play: boolean, ready?: Promise<unknown>): void {
    const turn = ++this.waiting;
    if (ready) void ready.catch(() => {}).then(() => { if (this.waiting === turn) this.waiting = 0; });
    else this.waiting = 0;
    this.bar.hidden = false;
    this.leaving = false;
    this.dragging = false;
    this.dir = play ? 1 : 0;
    this.shown = -1;
    this.relabel(this.lang);
    this.draw();
  }

  hide(): void {
    this.waiting = 0;
    this.bar.hidden = true;
    this.leaving = false;
    this.dragging = false;
    this.dir = 0;
  }

  /** Close up, quickly, then say so. */
  closeUp(): void {
    if (!this.open) return;
    this.leaving = true;
    this.waiting = 0;
    this.dir = -1;
    this.draw();
  }

  toggle(): void {
    this.leaving = false;
    this.dir = this.dir ? 0 : this.host.get() >= 0.999 ? -1 : 1;
    this.draw();
  }

  private stop(): void {
    this.dir = 0;
    this.leaving = false;
    this.draw();
  }

  setFree(on: boolean): void {
    this.freeBtn.setAttribute("aria-pressed", String(on));
  }

  relabel(lang: Lang): void {
    this.lang = lang;
    const w = explodeWords(lang);
    this.range.setAttribute("aria-label", w.range);
    this.bar.querySelector("#explode-free-label")!.textContent = w.free;
    this.freeBtn.setAttribute("aria-label", w.freeOn);
    this.bar.querySelector("#explode-close")!.setAttribute("aria-label", w.close);
    this.draw();
  }

  /** Each frame: play on, and keep the slider where the amount is (a script may have set it). */
  update(dt: number): void {
    if (!this.open) return;
    if (this.dir > 0 && !this.waiting && this.host.get() < AJAR) {
      // The pieces' first drawn frame (every pass compiles its programs, the buffers upload) before anything moves.
      this.host.set(AJAR);
    } else if (this.dir && !this.waiting) {
      const step = playStep(this.host.get(), this.dir, dt, this.leaving ? LEAVE_S : this.dir > 0 ? OPEN_S : CLOSE_S);
      this.host.set(step.a);
      if (step.done) {
        const leaving = this.leaving;
        this.dir = 0;
        this.leaving = false;
        this.draw();
        if (leaving) { this.host.left(); return; }
      }
    }
    if (this.host.get() !== this.shown) this.draw();
  }

  private draw(): void {
    const a = this.host.get(), w = explodeWords(this.lang);
    this.shown = a;
    if (!this.dragging) this.range.value = String(Math.round(a * 1000));
    this.range.style.setProperty("--p", `${(a * 100).toFixed(1)}%`);
    this.range.setAttribute("aria-valuetext", `${Math.round(a * 100)} %`);
    this.bar.classList.toggle("playing", this.dir !== 0);
    this.playBtn.setAttribute("aria-label", this.dir ? w.pause : w.play);
  }
}
