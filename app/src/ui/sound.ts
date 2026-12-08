// The mill's sound in the app (src/audio: createMillAudio, the sound lane's spatial mix driven by the
// simulation's telemetry and the camera). Browsers play nothing before a tap, so it starts on the first one anywhere,
// at the lane's gentle default volume (DEFAULT_MILL_VOLUME), and a mute stays on screen (remembered per viewer). Nothing
// is created or fetched before that tap (the first view and the phone budget don't change); no simulation, no sound
// (the button stays hidden); ?sound=off (the checks: they tap, and nothing may play while checking) never makes any.
//
// Timing: the picture shows the simulation one publication behind (bridge/interpolate.ts), and createMillAudio spreads a
// publication's contacts over the interval after it arrives, so each publication goes to the mix as it lands.

import type { Camera } from "three";
import { DEFAULT_MILL_VOLUME, createMillAudio, resumeMillAudioOnGesture } from "../audio/index.ts";
import type { Telemetry } from "../audio/parameters.ts";
import type { Frame } from "../bridge/protocol.ts";

/** The part of the simulation view sound needs: its latest frame and each new one. */
export interface SoundSource {
  latest(): Frame | undefined;
  onFrame(listener: (frame: Frame) => void): () => void;
}

export interface SoundOptions {
  button: HTMLButtonElement;
  source: SoundSource | null;
  camera: Camera;
  /** Muted at the start (the viewer's last choice). */
  muted: boolean;
  /** The viewer muted or unmuted (to remember it). */
  onMuted?: (muted: boolean) => void;
  /** Where the sample bank is served ("./audio/"). */
  base?: string;
  /** The page events that count as the first tap (document, normally). */
  target?: EventTarget;
}

type Mix = ReturnType<typeof createMillAudio>;
export type SoundStatus = "off" | "waiting" | "loading" | "playing" | "failed";

export class MillSound {
  status: SoundStatus;
  muted: boolean;
  ctx: AudioContext | null = null;
  private mix: Mix | null = null;
  private last: Telemetry | null = null;
  private stops: (() => void)[] = [];
  private opts: SoundOptions;

  constructor(opts: SoundOptions) {
    this.opts = opts;
    this.muted = opts.muted;
    const b = opts.button;
    if (!opts.source) {
      this.status = "off";
      b.hidden = true;
      return;
    }
    this.status = "waiting";
    b.hidden = false;
    this.show();
    b.addEventListener("click", () => this.setMuted(!this.muted));
    // The first tap starts it, inside the gesture (iOS only lets a context start there). Capture, so a first tap on the
    // mute button itself starts it before the button mutes it: tapping mute first means silence.
    const target = opts.target ?? document;
    const first = () => { for (const e of FIRST) target.removeEventListener(e, first, true); this.start(); };
    for (const e of FIRST) target.addEventListener(e, first, { capture: true, passive: true });
    this.stops.push(() => { for (const e of FIRST) target.removeEventListener(e, first, true); });
    const vis = () => {
      if (!this.ctx || this.ctx.state === "closed") return;
      if (document.hidden) void this.ctx.suspend().catch(() => {});
      else void this.ctx.resume().catch(() => {});
    };
    document.addEventListener("visibilitychange", vis);
    this.stops.push(() => document.removeEventListener("visibilitychange", vis));
  }

  setMuted(muted: boolean): void {
    this.muted = muted;
    this.mix?.setMuted(muted);
    this.show();
    this.opts.onMuted?.(muted);
  }

  /** Stops it for good (the page going away, a test). */
  dispose(): void {
    for (const s of this.stops) s();
    this.stops = [];
    this.mix?.dispose();
    this.mix = null;
    void this.ctx?.close().catch(() => {});
  }

  private start(): void {
    if (this.ctx || this.status === "off") return;
    const ctx = new AudioContext({ latencyHint: "interactive" });
    this.ctx = ctx;
    void ctx.resume().catch(() => {});
    this.stops.push(resumeMillAudioOnGesture(ctx)); // after a phone call or the like
    this.status = "loading";
    const src = this.opts.source!;
    const begin = (frame: Frame) => {
      const mix = createMillAudio(ctx, frame.mill, ctx.listener, { base: this.opts.base ?? "./audio/" });
      this.mix = mix;
      this.last = frame.mill;
      mix.setVolume(DEFAULT_MILL_VOLUME);
      mix.setMuted(this.muted);
      mix.ready.then(() => { if (this.mix === mix) this.status = "playing"; }).catch((e: unknown) => {
        // No sample bank (a checkout without the local media, a failed fetch): no sound, and no button promising it.
        console.warn("Mill sound unavailable:", e instanceof Error ? e.message : e);
        this.status = "failed";
        this.mix = null;
        this.opts.button.hidden = true;
        void ctx.close().catch(() => {});
      });
      this.stops.push(src.onFrame((f) => this.frame(f)));
    };
    const now = src.latest();
    if (now) begin(now);
    else { const off = src.onFrame((f) => { off(); begin(f); }); this.stops.push(off); }
  }

  private frame(f: Frame): void {
    if (!this.mix || !this.last) return;
    const dt = Math.max(0, f.mill.timeS - this.last.timeS);
    this.last = f.mill;
    const cam = this.opts.camera;
    this.mix.update(dt, f.mill, { position: cam.position, quaternion: cam.quaternion });
  }

  private show(): void {
    const b = this.opts.button;
    b.setAttribute("aria-pressed", String(this.muted));
    b.setAttribute("aria-label", this.muted ? "Sound off: tap for the mill's sound" : "Sound on: tap to mute the mill");
    b.title = this.muted ? "Sound off" : "Sound on";
  }
}

/** What counts as the first tap. */
const FIRST = ["pointerup", "touchend", "click", "keydown"] as const;
