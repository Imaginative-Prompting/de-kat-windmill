// Why the sails are still (release 13, item 5, design note 5 Dec).
// Beside the rpm chip once the sails have stood still for a few seconds: the reason, read from the simulation's own frame
// (the weather it runs on, the 10 m wind, the virtual miller's action and brake), never guessed from the chip.
//   too little wind   "1.0 m/s at Zaandam now; the sails need about 3.1 m/s to start" (N measured by tools/start-wind.ts)
//   braked            for a storm, while the cap is wound into the wind, while the cloth is set, or (under 0.5 m/s)
//                     because the miller keeps them on the brake in a calm
// With too little wind (and not already on it) the line offers the wind from the morning it was filmed, one tap.
import type { Lang } from "./labels.ts";
import type { Frame } from "../bridge/protocol.ts";

/** Which wind the visitor chose (the mill panel): the live Zaandam wind, the filmed morning, or their own. */
export type WindChoice = "live" | "filmed" | "set";
export interface Why { text: string; offerFilmed: boolean; reason: "wind" | "brake" | "starting" }

const ms = (v: number, lang: Lang) => `${(lang === "nl" ? v.toFixed(1).replace(".", ",") : v.toFixed(1))} m/s`;

/** The wind now, in the words of where it comes from. */
export function windPhrase(f: Pick<Frame, "weather">, choice: WindChoice, lang: Lang): string {
  const v = ms(f.weather.reference.speed10, lang);
  if (f.weather.mode === "replay-2026-11-30") return lang === "nl" ? `${v} op de ochtend van de opnames` : `${v} on the morning it was filmed`;
  if (f.weather.mode === "live") return lang === "nl" ? `nu ${v} bij Zaandam` : `${v} at Zaandam now`;
  if (choice === "set") return lang === "nl" ? `${v}, de wind die je instelde` : `${v}, the wind you set`;
  return lang === "nl" ? `een vaste ${v} (de wind van nu kon niet worden opgehaald)` : `a steady ${v} (the live wind couldn't be fetched)`;
}

/** The reason the sails stand still, or null when the frame doesn't say (then the line stays hidden). */
export function whyStill(f: Pick<Frame, "weather" | "tour" | "mill">, choice: WindChoice, lang: Lang, needMs: number): Why | null {
  const nl = lang === "nl", wind = windPhrase(f, choice, lang), need = ms(needMs, lang);
  const offerFilmed = f.weather.mode !== "replay-2026-11-30";
  const action = f.tour?.action ?? null;
  if (action === "storm") return { reason: "brake", offerFilmed: false, text: nl
    ? `De wieken staan op de vang: er komt storm, dus de molenaar heeft ze stilgezet (${wind}).`
    : `The sails are braked: a storm is coming, so the miller has stopped them (${wind}).` };
  if (action === "winding") return { reason: "brake", offerFilmed: false, text: nl
    ? "De wieken staan op de vang terwijl de molenaar de kap op de wind kruit."
    : "The sails are braked while the miller winds the cap into the wind." };
  if (action === "reefing") return { reason: "brake", offerFilmed: false, text: nl
    ? "De wieken staan op de vang terwijl de molenaar de zeilen voorlegt."
    : "The sails are braked while the miller sets their cloth." };
  if (action === "sheltered") return { reason: "brake", offerFilmed, text: nl
    ? `${cap(wind)}: te weinig om te werken, dus de molenaar houdt de wieken op de vang. Ze hebben ongeveer ${need} nodig.`
    : `${cap(wind)}: too little to work, so the miller keeps the sails on the brake. They need about ${need}.` };
  if (f.weather.reference.speed10 < needMs) return { reason: "wind", offerFilmed, text: nl
    ? `${cap(wind)}; de wieken hebben ongeveer ${need} nodig om te gaan draaien.`
    : `${cap(wind)}; the sails need about ${need} to start.` };
  if (action === "starting" || action === "loose" || action === null) return { reason: "starting", offerFilmed: false, text: nl
    ? `De wieken komen op gang (${wind}; ze hebben ongeveer ${need} nodig).`
    : `The sails are starting (${wind}; they need about ${need}).` };
  // The stones in gear at a marginal wind: the miller takes them out when the sails stall (miller/index.ts "starting").
  return { reason: "starting", offerFilmed: false, text: nl
    ? `De stenen in het werk houden de wieken tegen bij ${wind}; de molenaar zet ze uit het werk en begint opnieuw.`
    : `The stones in gear hold the sails back at ${wind}; the miller takes them out and starts again.` };
}

const cap = (s: string) => s.charAt(0).toUpperCase() + s.slice(1);

/** The one tap's label. */
export const filmedLabel = (lang: Lang) => (lang === "nl" ? "Gebruik de wind van de ochtend van de opnames" : "Use the wind from the morning it was filmed");
