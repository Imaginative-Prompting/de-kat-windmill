// Feed and collect in the tour (WP-32): "put different things in to crush from wind power" (the brief). From the
// runner tracks (the open pair: chalk; the Red Room: pigments, wood chips) and the kapperij (dyewood blocks into the
// chopping tub), a panel picks a material (its swatch and one line on how De Kat uses it), shovels it in, sweeps, sieves
// into the bag and shows the bag's colour and fineness. Everything it shows is the simulation's (sim/grind/feed.ts on the
// worker's own beds and tub, via the bridge) or the content's (content/materials.ts, content/miller.ts); refusals are
// the miller's words. It works in Tour (the virtual miller runs the mill: you feed what he has in gear) and in Miller
// mode (you put the stones in gear and work the brake). Time runs faster only when the visitor picks it, and says so.
// Phone first: a sheet over the lower part of the view, big targets, one hand; the view above stays live.

import { millerControls, millerMessages, millerPairs } from "../content/miller.ts";
import { materialContent } from "../content/materials.ts";
import type { MaterialCard } from "../content/materials.ts";
import type { Command, CommandResult, Frame, SpeedFactor } from "../bridge/protocol.ts";
import { speedFactors } from "../bridge/protocol.ts";
import { feedPair } from "../sim/grind/feed.ts";
import type { FeedStation } from "../sim/grind/feed.ts";
import type { MaterialId } from "../sim/grind/materials.ts";
import { openSide, redSide } from "../content/pairs.ts";

type Lang = "en" | "nl";
type Pair = "n" | "s";

/** The tracks a visitor feeds from, and the station each feeds. */
/** The station each track feeds: the open chalk pair, the Red Room's, the chopping tub (the pairs from pairs.room). */
export const FEED_TRACKS: Record<string, FeedStation> = { "runners-open": openSide, "red-room": redSide, kapperij: "tub" };

const WOOD: MaterialId[] = ["logwood", "brazilwood"];
/** What each station takes (feed.ts: chalk to the open pair, everything else to the Red Room; dyewood blocks to the tub). */
export function stationMaterials(station: FeedStation): MaterialId[] {
  const ids = Object.keys(materialContent) as MaterialId[];
  return station === "tub" ? WOOD : ids.filter((id) => feedPair(id) === station);
}

/** The panel's own words (the material and the miller's words come from content/). */
const T = {
  feed: { en: "Feed", nl: "Voeren" },
  feedLabel: { en: "Feed the mill", nl: "De molen voeren" },
  close: { en: "Close", nl: "Sluiten" },
  tub: { en: "Chopping tub", nl: "Kapkuip" },
  shovel: { en: "Shovel in", nl: "Schep erin" },
  shovelWood: { en: "Put in wood", nl: "Hout erin" },
  sweep: { en: "Sweep", nl: "Vegen" },
  sieve: { en: "Sieve into the bag", nl: "Zeven in de zak" },
  chips: { en: "Chips to the Red Room", nl: "Snippers naar de Rode Kamer" },
  watch: { en: "Watch the stones", nl: "Kijk bij de stenen" },
  watchTub: { en: "Watch the tub", nl: "Kijk bij de kuip" },
  onBed: { en: "On the bed", nl: "Op de ligger" },
  fine: { en: "fine enough to pass the sieve", nl: "fijn genoeg voor de zeef" },
  inTub: { en: "In the tub", nl: "In de kuip" },
  blocks: { en: "blocks", nl: "blokken" },
  chipsReady: { en: "chips", nl: "snippers" },
  bag: { en: "Bag", nl: "Zak" },
  bagEmpty: { en: "Nothing sieved yet.", nl: "Nog niets gezeefd." },
  half: { en: "half finer than", nl: "de helft fijner dan" },
  fed: { en: "fed", nl: "gevoerd" },
  time: { en: "Time", nl: "Tijd" },
  timeNote: { en: "Faster time is your choice: the badge at the top says so while it's on.", nl: "Snellere tijd is jouw keuze: het label bovenin laat het zien zolang het aan staat." },
  device: { en: "this device manages", nl: "dit apparaat haalt" },
  tour: { en: "The miller runs the mill: you feed what he has in gear.", nl: "De molenaar bedient de molen: jij voert wat hij in het werk heeft." },
  bethe: { en: "Be the miller", nl: "Zelf molenaar" },
  backTour: { en: "Let the miller run it", nl: "Laat de molenaar het doen" },
  inGear: { en: "In gear", nl: "In het werk" },
  brakeOn: { en: "Brake on", nl: "Vang erop" },
  turning: { en: "Turning", nl: "Draait" },
  stillBrake: { en: "The stones are still: the brake is on.", nl: "De stenen staan stil: de vang ligt erop." },
  stillWind: { en: "The stones are still: there isn't enough wind to turn the sails.", nl: "De stenen staan stil: er is niet genoeg wind om de wieken te laten draaien." },
  stillBrakeTub: { en: "The chisels are still: the brake is on.", nl: "De messen staan stil: de vang ligt erop." },
  stillWindTub: { en: "The chisels are still: there isn't enough wind to turn the sails.", nl: "De messen staan stil: er is niet genoeg wind om de wieken te laten draaien." },
  notInGear: { en: "Not in gear.", nl: "Niet in het werk." },
  stalled: { en: "The mill has stalled: the wind can't carry everything in gear. Take something out of gear.", nl: "De molen is stilgevallen: de wind kan niet alles trekken wat in het werk staat. Zet iets uit het werk." },
  onlyThis: { en: "Only this in gear", nl: "Alleen dit in het werk" },
  more: { en: "Details", nl: "Meer" },
  less: { en: "Less", nl: "Minder" },
  display: { en: "On show at De Kat, not ground there: the simulation lets you try.", nl: "Te zien bij De Kat, daar niet gemalen: de simulatie laat je het proberen." },
  estimated: { en: "colour estimated", nl: "kleur geschat" },
  landed: { en: "landed on the bed", nl: "op de ligger" },
  inTubNow: { en: "in the tub", nl: "in de kuip" },
  swept: { en: "Swept back under the stones", nl: "Teruggeveegd onder de stenen" },
  bagged: { en: "into the bag", nl: "in de zak" },
  moved: { en: "of chips to the Red Room bed", nl: "snippers naar de ligger in de Rode Kamer" },
} as const;

export interface FeedPanelOptions {
  panel: HTMLElement;
  button: HTMLButtonElement;
  badge: HTMLElement;
  lang: () => Lang;
  frame: () => Frame | undefined;
  send: (c: Command) => Promise<CommandResult>;
  /** Bring the view to where the station's charge shows (a close look at the bed or the tub). */
  watch: (station: FeedStation) => void;
  /** Where on the bed the view looks (the bed's frame), so a shovelful lands in sight; undefined: where the miller would. */
  aim?: (station: FeedStation) => { angleRad: number; radiusM: number } | undefined;
}

const hex = (rgb: readonly number[] | null | undefined) => rgb ? `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})` : "transparent";
const kg = (x: number) => (x < 10 ? x.toFixed(2) : x.toFixed(1)) + " kg";
const um = (m: number | null | undefined) => (m == null ? "?" : `${Math.round(m * 1e6)} µm`);

export class FeedPanel {
  station: FeedStation | null = null;
  material: MaterialId | null = null;
  /** The last refusal or result, for the checks. */
  lastMessage = "";
  private o: FeedPanelOptions;
  private el: Record<string, HTMLElement> = {};
  private rate: { t: number; sim: number }[] = [];
  private timer = 0;
  private busy = false;
  private more!: HTMLButtonElement;
  private expanded = false;
  /** The mode row (Tour / Be the miller; in gear, the brake) shows when it's needed, or expanded. */
  private modeNeeded = false;

  private layout(): void {
    const l = this.o.lang();
    this.o.panel.classList.toggle("expanded", this.expanded);
    this.o.panel.classList.toggle("needs-mode", this.modeNeeded);
    this.more.textContent = this.expanded ? T.less[l] : T.more[l];
    this.more.setAttribute("aria-expanded", String(this.expanded));
  }

  constructor(o: FeedPanelOptions) {
    this.o = o;
    const q = <T extends HTMLElement>(sel: string) => o.panel.querySelector<T>(sel)!;
    for (const k of ["title", "status", "mode", "materials", "card", "actions", "bed", "bag", "speed", "message", "watch"]) this.el[k] = q(`[data-feed="${k}"]`);
    // Compact by default (a quarter of a phone's screen: the shovelful and the grinding stay in view); the material's
    // description, the bed and the bag expand on a tap.
    this.more = q<HTMLButtonElement>("[data-feed-more]");
    this.more.addEventListener("click", () => { this.expanded = !this.expanded; this.layout(); this.refresh(); });
    o.button.addEventListener("click", () => this.open(o.panel.hidden !== false));
    q("[data-feed-close]").addEventListener("click", () => this.open(false));
    o.panel.addEventListener("keydown", (e) => { if (e.key === "Escape") { this.open(false); o.button.focus(); } });
    this.el.watch.addEventListener("click", () => { if (this.station) o.watch(this.station); });
    this.renderSpeed();
  }

  /** The current track: the button shows on a feeding track, and the panel follows the station. */
  setTrack(trackId: string | null): void {
    const station = trackId ? FEED_TRACKS[trackId] ?? null : null;
    this.o.button.hidden = !station;
    if (station !== this.station) {
      this.station = station;
      this.material = station ? stationMaterials(station)[0] : null;
      if (!station) this.open(false);
      else this.build();
    }
  }

  /** The language changed. */
  relabel(): void {
    if (this.station) this.build();
    this.refresh();
  }

  open(on: boolean): void {
    if (on && !this.station) return;
    this.o.panel.hidden = !on;
    this.o.button.setAttribute("aria-expanded", String(on));
    document.body.classList.toggle("feeding", on);
    window.clearInterval(this.timer);
    if (on) { this.build(); this.refresh(); this.timer = window.setInterval(() => this.refresh(), 250); }
  }

  /** The time badge and the speed buttons, every frame-ish (cheap). */
  tick(): void {
    const f = this.o.frame();
    if (!f) return;
    const now = performance.now();
    this.rate.push({ t: now, sim: f.mill.timeS });
    while (this.rate.length > 2 && now - this.rate[0].t > 2000) this.rate.shift();
    const b = this.o.badge, l = this.o.lang();
    if (f.speed > 1) {
      const a = this.rate[0], z = this.rate[this.rate.length - 1];
      const actual = z.t > a.t ? (z.sim - a.sim) / ((z.t - a.t) / 1000) : f.speed;
      const lag = actual < f.speed * 0.8 && z.t - a.t > 1000 ? ` · ${T.device[l]} ×${Math.max(1, Math.round(actual))}` : "";
      b.textContent = `${T.time[l]} ×${f.speed}${lag}`;
      b.hidden = false;
    } else b.hidden = true;
  }

  private build(): void {
    const s = this.station, l = this.o.lang();
    if (!s) return;
    this.el.title.textContent = s === "tub" ? T.tub[l] : millerPairs[s][l];
    this.o.button.querySelector("span")!.textContent = T.feed[l];
    this.o.button.setAttribute("aria-label", T.feedLabel[l]);
    this.o.panel.setAttribute("aria-label", T.feedLabel[l]);
    (this.el.watch as HTMLButtonElement).textContent = s === "tub" ? T.watchTub[l] : T.watch[l];
    // Materials: a swatch per material the station takes (its raw colour → its powder's), radio buttons.
    const m = this.el.materials;
    m.replaceChildren(...stationMaterials(s).map((id) => {
      const c = materialContent[id], b = document.createElement("button");
      b.type = "button"; b.setAttribute("role", "radio"); b.dataset.material = id;
      b.setAttribute("aria-checked", String(id === this.material));
      const sw = document.createElement("i");
      const sam = c.colour.samples;
      sw.style.background = `linear-gradient(135deg, ${hex(sam[0].rgb)} 0 50%, ${hex(sam[sam.length - 1].rgb)} 50% 100%)`;
      const name = document.createElement("span"); name.textContent = l === "nl" ? c.nl : c.en;
      b.append(sw, name);
      b.addEventListener("click", () => { this.material = id; for (const x of m.children) x.setAttribute("aria-checked", String(x === b)); this.renderCard(); this.refresh(); });
      return b;
    }));
    // Actions.
    const a = this.el.actions;
    const act = (label: string, run: () => void, primary = false) => { const b = document.createElement("button"); b.type = "button"; b.className = primary ? "act primary" : "act"; b.textContent = label; b.addEventListener("click", run); return b; };
    a.replaceChildren(...(s === "tub"
      ? [act(T.shovelWood[l], () => this.shovel(), true), act(T.chips[l], () => this.run({ type: "move-chips" }, (r) => `${kg(r.kg ?? 0)} ${T.moved[l]}`))]
      : [act(T.shovel[l], () => this.shovel(), true), act(T.sweep[l], () => this.run({ type: "sweep", pair: s }, (r) => `${T.swept[l]}: ${kg(r.kg ?? 0)}`)),
         act(T.sieve[l], () => this.run({ type: "collect", pair: s }, (r) => r.collected ? `${kg(r.collected.product.kg)} ${T.bagged[l]}` : ""))]));
    this.renderCard();
    this.layout();
  }

  private renderCard(): void {
    const id = this.material, l = this.o.lang();
    if (!id) return;
    const c: MaterialCard = materialContent[id];
    const name = l === "nl" ? `${c.nl}` : `${c.en}`;
    this.el.card.replaceChildren();
    const h = document.createElement("b"); h.textContent = name;
    const p = document.createElement("p"); p.textContent = c.millUse;
    const small = document.createElement("small");
    small.textContent = (c.context === "display" ? T.display[l] + " " : "") + `(${T.estimated[l]})`;
    this.el.card.append(h, p, small);
  }

  private renderSpeed(): void {
    const box = this.el.speed;
    box.replaceChildren(...speedFactors.map((f) => {
      const b = document.createElement("button"); b.type = "button"; b.setAttribute("role", "radio"); b.dataset.speed = String(f);
      b.textContent = `×${f}`;
      b.addEventListener("click", () => void this.o.send({ type: "speed", factor: f as SpeedFactor }).then(() => this.refresh()));
      return b;
    }));
  }

  private async shovel(): Promise<void> {
    const s = this.station, id = this.material, l = this.o.lang();
    if (!s || !id) return;
    await this.run({ type: "shovel", material: id, station: s, aim: this.o.aim?.(s) }, (r) => `${kg(r.kg ?? 0)} ${s === "tub" ? T.inTubNow[l] : T.landed[l]}`);
  }

  /** Sends one action; a refusal is told in the miller's words (and, in Tour, how to take the controls). */
  private async run(c: Command, ok: (r: CommandResult) => string): Promise<void> {
    if (this.busy) return;
    this.busy = true;
    try {
      const r = await this.o.send(c), l = this.o.lang(), f = this.o.frame();
      if (r.accepted) this.say(ok(r));
      else {
        const reason = r.reason as keyof typeof millerMessages | undefined;
        let text = reason && reason in millerMessages ? millerMessages[reason][l] : (r.reason ?? "");
        if ((reason === "pair-not-engaged" || reason === "chopper-not-engaged") && f?.mode === "tour") text += " " + millerMessages["tour-controls-the-mill"][l];
        this.say(text, true);
      }
    } finally {
      this.busy = false;
      this.refresh();
    }
  }

  private say(text: string, refusal = false): void {
    this.lastMessage = text;
    this.el.message.textContent = text;
    this.el.message.classList.toggle("refusal", refusal);
  }

  /** The readouts, from the latest frame (4 Hz while open). */
  refresh(): void {
    const f = this.o.frame(), s = this.station, l = this.o.lang();
    if (!f || !s) return;
    const geared = s === "tub" ? f.machinery.chopping : f.machinery.engaged[s];
    const moving = Math.abs(f.mill.rpm) > 0.05;
    const tub = s === "tub";
    const loads = Number(f.machinery.engaged.n) + Number(f.machinery.engaged.s) + Number(f.machinery.chopping);
    const status = !geared ? T.notInGear[l] : moving ? `${T.turning[l]} · ${Math.abs(f.mill.rpm).toFixed(1)} rpm`
      : f.mill.brake.lift < 1 ? (tub ? T.stillBrakeTub : T.stillBrake)[l] : loads > 1 ? T.stalled[l] : (tub ? T.stillWindTub : T.stillWind)[l];
    this.el.status.textContent = status;
    this.el.status.classList.toggle("warn", !geared || !moving);
    // Always in Miller mode (they're the visitor's controls: in gear, the brake, back to Tour); in Tour, when there's
    // something to do here (not in gear: "Be the miller").
    const needed = f.mode === "miller" || !geared || f.mill.brake.lift < 1 || (!moving && loads > 1);
    if (needed !== this.modeNeeded) { this.modeNeeded = needed; this.layout(); }
    this.renderMode(f, geared);
    if (s === "tub") {
      this.el.bed.textContent = `${T.inTub[l]}: ${kg(f.tub.tubKg)} ${T.blocks[l]} · ${kg(f.tub.chipKg)} ${T.chipsReady[l]}`;
      this.el.bed.style.setProperty("--swatch", "transparent");
    } else {
      const bed = f.beds[s as Pair];
      this.el.bed.textContent = `${T.onBed[l]}: ${kg(bed.bedKg)} · ${kg(bed.passingKg)} ${T.fine[l]}`;
      this.el.bed.style.setProperty("--swatch", hex(bed.colour));
    }
    const id = this.material, bag = id ? f.bags[id] : undefined;
    if (bag && bag.kg > 0) {
      this.el.bag.textContent = `${T.bag[l]}: ${kg(bag.kg)} · ${T.half[l]} ${um(bag.d50M)} · d90 ${um(bag.d90M)} · ${kg(bag.fedKg)} ${T.fed[l]}`;
      this.el.bag.style.setProperty("--swatch", hex(bag.colour));
    } else {
      this.el.bag.textContent = `${T.bag[l]}: ${T.bagEmpty[l]}${bag?.fedKg ? ` · ${kg(bag.fedKg)} ${T.fed[l]}` : ""}`;
      this.el.bag.style.setProperty("--swatch", "transparent");
    }
    for (const b of this.el.speed.children) b.setAttribute("aria-checked", String(Number((b as HTMLElement).dataset.speed) === f.speed));
    this.el.speed.title = T.timeNote[l];
  }

  /** Tour: one line and "Be the miller". Miller: in gear, the brake, and back to Tour. */
  private renderMode(f: Frame, geared: boolean): void {
    const s = this.station!, l = this.o.lang(), box = this.el.mode;
    const others = (s !== "n" && f.machinery.engaged.n) || (s !== "s" && f.machinery.engaged.s) || (s !== "tub" && f.machinery.chopping);
    const key = `${f.mode}|${geared}|${f.mill.brake.lift}|${l}|${s}|${others}`;
    if (box.dataset.key === key) return;
    box.dataset.key = key;
    const btn = (label: string, run: () => void, pressed?: boolean) => {
      const b = document.createElement("button"); b.type = "button"; b.className = "act"; b.textContent = label;
      if (pressed !== undefined) b.setAttribute("aria-pressed", String(pressed));
      b.addEventListener("click", run); return b;
    };
    if (f.mode === "tour") {
      const p = document.createElement("p"); p.textContent = T.tour[l];
      box.replaceChildren(p, btn(T.bethe[l], () => void this.run({ type: "mode", mode: "miller" }, () => millerControls[s === "tub" ? "chopping" : "engaged"][l].text)));
    } else {
      const gear = s === "tub"
        ? btn(T.inGear[l], () => void this.run({ type: "controls", controls: { chopping: !geared } }, () => ""), geared)
        : btn(T.inGear[l], () => void this.run({ type: "controls", controls: { engaged: { ...f.machinery.engaged, [s]: !geared } } }, () => ""), geared);
      const braked = f.mill.brake.lift < 1;
      const brake = btn(T.brakeOn[l], () => void this.run(braked ? { type: "lift-rope", lift: 1 } : { type: "release-rope" }, () => millerControls[braked ? "lift-rope" : "release-rope"][l].title), braked);
      // Everything else out of gear, this in: one job for the wind, as the miller would in a light one.
      const only = others ? [btn(T.onlyThis[l], () => void this.run({ type: "controls", controls: { engaged: { n: s === "n", s: s === "s" }, chopping: s === "tub" } }, () => ""))] : [];
      box.replaceChildren(gear, brake, ...only, btn(T.backTour[l], () => void this.run({ type: "mode", mode: "tour" }, () => "")));
    }
  }
}
