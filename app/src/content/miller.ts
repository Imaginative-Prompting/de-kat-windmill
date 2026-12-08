import type { Command, CommandResult, Frame, MillReading } from "../bridge/protocol.ts";
import type { FeedRefusal } from "../sim/grind/feed.ts";
import type { Cloth } from "../sim/sails.ts";
import { openSide, redSide, type Side } from "./pairs.ts";

export interface MillerControl {
  en: { title: string; text: string };
  nl: { title: string; text: string };
}

function control(enTitle: string, enText: string, nlTitle: string, nlText: string): MillerControl {
  return { en: { title: enTitle, text: enText }, nl: { title: nlTitle, text: nlText } };
}

export const millerIntro = {
  en: { title: "Be the miller",
    text: "De Kat’s miller starts by “listening to the weather forecast” and watches flags and smoke on the ride to the mill. He turns the cap into the wind, chooses how much cloth to spread and puts the stones to work if the wind will carry them. At closing time he applies the brake, furls the cloth and lashes the sails.",
    source: "https://www.verfmolendekat.com/en/the-paintmill/the-miller/" },
  nl: { title: "Zelf molenaar",
    text: "De molenaar van De Kat begint zijn dag met “het beluisteren van de uitgebreide weerberichten” en kijkt op de fiets naar vlaggen en rookpluimen. Hij kruit de kap op de wind, kiest hoeveel zeil hij voorlegt en zet de stenen in het werk als er genoeg wind staat. Aan het eind van de dag vangt hij de molen, rolt hij de zeilen op en zet hij de wieken vast.",
    source: "https://www.verfmolendekat.com/nl/de-verfmolen/de-molenaar/" },
} as const;

// The hyphenated keys follow the worker commands. Heading, engaged and chopping are fields in its controls command.
// Procedures follow docs/research.md §§4 and 6 and sim/{stage,winding,brake,sim}.ts.
export const millerControls = {
  "wind-cap": control("Wind the cap", "Turn the winding wheel to draw in the rope and pull the tail round until the sails face the wind.",
    "Kruien", "Draai aan het kruirad om de kruireep in te halen en de staart om te trekken tot het gevlucht op de wind staat."),
  headingDeg: control("Choose a heading", "Choose the direction the wind comes from and the miller will wind the cap round, one hook at a time.",
    "Richting kiezen", "Kies de richting waar de wind vandaan komt, dan kruit de molenaar de kap haak voor haak die kant op."),
  "winding-effort": control("Pull on the wheel", "Pull harder on the winding wheel to put more tension on the rope.",
    "Kracht op het kruirad", "Trek harder aan het kruirad om meer spanning op de kruireep te zetten."),
  rehook: control("Move the winding rope", "When the rope runs short, move it to the next iron hook on the stage and haul again.",
    "Kruireep verhaken", "Als de kruireep te kort wordt, leg je hem aan de volgende ijzeren haak op de stelling en krui je verder."),
  "secure-cap": control("Secure the cap", "When the sails face the wind, make the tail fast at the stage to hold the cap there.",
    "Kap vastzetten", "Zet de staart aan de stelling vast zodra het gevlucht op de wind staat."),
  cloth: control("Set the sailcloth", "With the brake on and the sails still, set the cloth on the sail within reach of the stage.",
    "Zeil zetten", "Leg met opgelegde vang en stilstaande wieken het zeil voor op de wiek die je vanaf de stelling kunt bereiken."),
  "next-sail": control("Bring down the next sail", "Start with the brake on, ease it to let the wind bring the next sail down, then catch that sail at the stage.",
    "Volgende wiek voorzetten", "Begin met opgelegde vang, licht hem even zodat de wind de volgende wiek omlaag brengt en vang die bij de stelling."),
  "cancel-sail": control("Stop the sail here", "Let the brake come on again to stop bringing the next sail round.",
    "Voorzetten afbreken", "Laat de vang weer zakken om de wieken tijdens het voorzetten te stoppen."),
  "lift-rope": control("Lift the brake", "Pull the brake rope to raise the weighted lever and free the brake wheel.",
    "Vang lichten", "Trek aan het vangtouw om de vangbalk te lichten en het bovenwiel vrij te geven."),
  "hook-rope": control("Hook up the brake lever", "Lift the lever fully with the rope, then hang it on its hook to keep the brake off.",
    "Vangbalk ophangen", "Licht de vangbalk helemaal met het vangtouw en hang hem aan de haak om de vang vrij te houden."),
  "unhook-rope": control("Unhook the brake lever", "Pull the rope fully to take the weight of the lever before lifting it off its hook.",
    "Vangbalk van de haak nemen", "Trek het vangtouw helemaal aan om het gewicht van de vangbalk over te nemen en licht hem van de haak."),
  "release-rope": control("Let the brake rope out", "Once the lever is off its hook, ease the rope out so the lever lowers the brake onto the wheel.",
    "Vang opleggen", "Vier het vangtouw zodra de vangbalk van de haak is, zodat de balk zakt en de vang om het bovenwiel grijpt."),
  pawl: control("Set the pawl", "Seat the pawl only once the sails have stopped to keep the wind from driving them backwards.",
    "Pal inleggen", "Leg de pal pas in als de wieken stilstaan om te voorkomen dat de wind ze achteruit drijft."),
  engaged: control("Engage a pair of stones", "Move the spindle’s bearing beam to bring its stone wheel into gear when the wind can carry the load.",
    "Stenen in het werk zetten", "Verzet de wervelbalk van de steenspil om het steenwiel in het werk te zetten als de wind de last kan trekken."),
  chopping: control("Work the chopping tub", "Lower the chisels from their suspension ropes so the cams can lift and drop them into the wood, or hang them up to stop chopping.",
    "Kapperij in het werk zetten", "Laat de messen uit de schorttouwen zakken zodat de nokken ze optillen en in het hout laten vallen, of schort ze op om te stoppen met hakken."),
};

// Keyed by where each pair really is (content/pairs.ts; the 1 Dec swap put the open chalk pair south), never by a typed side.
const chalkStones = { en: "Open chalk stones", nl: "Open koppel krijtstenen" } as const;
const redRoomStones = { en: "Red Room pigment stones", nl: "Pigmentstenen in de Rode Kamer" } as const;
export const millerPairs: Record<Side, { readonly en: string; readonly nl: string }> = {
  [openSide]: chalkStones, [redSide]: redRoomStones,
} as Record<Side, { readonly en: string; readonly nl: string }>;

// The six working settings run from full cloth to the smallest reef. Bare is also available for furling.
export const millerCloth = {
  vol: control("Full sail", "Spread the whole cloth over the lattice.", "Vol zeil", "Leg het hele zeil voor op het hekwerk."),
  duikertje: control("First reef", "Take in a little cloth from full sail.", "Duikertje", "Neem een klein stuk van het volle zeil in."),
  "lange halve": control("Long half sail", "Leave a little more than half the cloth spread.", "Lange halve", "Laat iets meer dan de helft van het zeil voorliggen."),
  halve: control("Half sail", "Leave about half the cloth spread.", "Halve", "Laat ongeveer de helft van het zeil voorliggen."),
  "hoge lijn": control("High-line reef", "Take in more cloth than for a half sail.", "Hoge lijn", "Neem meer zeil in dan bij een halve."),
  stormeindje: control("Storm tip", "Leave just a small end of the cloth spread.", "Stormeindje", "Laat alleen een klein eind van het zeil voorliggen."),
  bare: control("Bare sails", "Furl all the cloth, leaving the sail boards in place.", "Blote benen", "Rol het zeil helemaal op en laat de windborden zitten."),
} satisfies Record<Cloth, MillerControl>;

interface Message { en: string; nl: string }
type StageReason = NonNullable<MillReading["stage"]["reason"]>;

const stageMessages = {
  "too-strong": { en: "The brake cannot catch the next sail in this wind. Keep it on and wait for the gust to ease.",
    nl: "Met deze wind kan de vang de volgende wiek niet houden. Houd de vang opgelegd en wacht tot de wind afneemt." },
  "no-forward-travel": { en: "The next sail did not come round. Face the sails into the wind and wait for enough wind to move them.",
    nl: "De volgende wiek kwam niet voor. Krui de molen op de wind en wacht tot er genoeg wind is om de wieken te laten draaien." },
  moving: { en: "The sails are still turning. Apply the brake and wait until they stop.",
    nl: "De wieken draaien nog. Leg de vang op en wacht tot ze stilstaan." },
  "brake-released": { en: "Apply the brake before working on a sail. If the lever is hooked up, take its weight, unhook it and ease out the rope.",
    nl: "Leg de vang op voordat je aan een wiek werkt. Hangt de vangbalk aan de haak, trek het vangtouw aan, licht de balk van de haak en vier het touw." },
} satisfies Record<StageReason, Message>;

const feedMessages = {
  "pair-not-engaged": { en: "Put this pair of stones in gear before adding material.", nl: "Zet dit koppel stenen in het werk voordat je materiaal toevoegt." },
  "bed-too-full": { en: "The bed is too full for another shovelful. Grind and sieve some powder into the bag first.",
    nl: "Er kan geen schep meer bij op de ligger. Maal eerst verder en zeef wat poeder in de zak." },
  "wrong-station": { en: "Take chalk to the open stones, wood blocks to the chopping tub, and pigments or wood chips to the Red Room.",
    nl: "Breng krijt naar de open stenen, houtblokken naar de kapkuip en pigmenten of houtsnippers naar de Rode Kamer." },
  "batch-in-use": { en: "Finish the batch here first. Collect the powder from the stones or move the cut chips out of the tub.",
    nl: "Maak eerst de huidige partij af. Zeef het poeder van de ligger of schep de gehakte snippers uit de kuip." },
  "chopper-not-engaged": { en: "Put the chopping chisels to work before adding wood to the tub.",
    nl: "Zet de messen van de kapperij in het werk voordat je hout in de kuip doet." },
  "no-chips-ready": { en: "There are no cut chips to move yet. Put wood in the tub and let the chisels chop it first.",
    nl: "Er zijn nog geen snippers om over te scheppen. Doe hout in de kuip en laat de messen het eerst hakken." },
  "outside-bed": { en: "Aim at the stone bed between the centre spindle and the outer rim.",
    nl: "Richt op de ligger tussen de steenspil in het midden en de buitenrand." },
  "invalid-mesh": { en: "Choose a sieve opening greater than zero, then collect the powder again.",
    nl: "Kies een maaswijdte groter dan nul en zeef het poeder opnieuw." },
} satisfies Record<FeedRefusal, Message>;

export const millerMessages = {
  ...stageMessages,
  ...feedMessages,
  "tour-controls-the-mill": { en: "Choose “Be the miller” to work the controls yourself.",
    nl: "Kies ‘Zelf molenaar’ om de molen zelf te bedienen." },
  "superseded-weather": { en: "A newer weather selection has replaced this one. Use the latest selection or choose the weather again.",
    nl: "Er is inmiddels ander weer gekozen. Gebruik die keuze of kies het weer opnieuw." },
  "already-indexing": { en: "A sail is on its way down. Wait until it stops at the stage.",
    nl: "Er komt al een wiek omlaag. Wacht tot die bij de stelling stilstaat." },
  "inaccessible-sail": { en: "That sail is out of reach. Bring it down to the stage and stop it before changing the cloth.",
    nl: "Je kunt niet bij deze wiek. Zet hem voor bij de stelling en vang hem voordat je het zeil verandert." },
  "wind-from-behind": { en: "The wind is on the backs of the sails. Apply the brake and wind the cap until the sails face the wind.",
    nl: "De wind komt van achteren op de wieken. Leg de vang op en krui de kap totdat het gevlucht op de wind staat." },
  storm: { en: "Strong gusts or a storm are expected. Keep the mill braked and wait for the weather to ease.",
    nl: "Er worden zware windstoten of onweer verwacht. Houd de molen op de vang en wacht tot het weer verbetert." },
  "lift-rope-first": { en: "Pull the brake rope all the way to take the weight before using the hook.",
    nl: "Trek het vangtouw helemaal aan en neem het gewicht van de vangbalk over voordat je de haak gebruikt." },
  "lever-already-unhooked": { en: "The lever is already off the hook. Ease out the rope to apply the brake.",
    nl: "De vangbalk is al van de haak. Vier het vangtouw om de vang op te leggen." },
  "pawl-moving": { en: "Brake the sails and wait for a complete stop before seating the pawl.",
    nl: "Vang de molen en wacht tot de wieken helemaal stilstaan voordat je de pal inlegt." },
  rehook: { en: "The winding rope has run short. Move it to the next deck hook to keep turning the cap.",
    nl: "De kruireep is te kort geworden. Verhaak hem naar de volgende kruihaak om verder te kruien." },
  "cap-secured": { en: "The cap is secured. Choose a winding direction to start hauling.",
    nl: "De kap staat vast. Kies een kruirichting om te beginnen." },
  "keep-hauling": { en: "There is still rope on this hook. Keep winding until it is time to move to the next hook.",
    nl: "Je kunt nog verder kruien op deze haak. Blijf aan het kruirad draaien tot je de reep kunt verhaken." },
} satisfies Record<string, Message>;

export type MillerMessageKey = keyof typeof millerMessages;
function knownReason(reason: string): reason is MillerMessageKey {
  return Object.hasOwn(millerMessages, reason);
}

/** Some worker commands return only accepted:false. Use the reading from the same action to explain the refusal. */
export function millerRefusal(command: Command, result: CommandResult, mill: MillReading): MillerMessageKey | null {
  if (result.accepted) return null;
  if (result.reason && knownReason(result.reason)) return result.reason;
  switch (command.type) {
    case "cloth":
      if (mill.stage.indexing) return "already-indexing";
      if (mill.brake.lift > 0) return "brake-released";
      if (mill.rpm !== 0) return "moving";
      return "inaccessible-sail";
    case "hook-rope": return mill.stage.indexing ? "already-indexing" : "lift-rope-first";
    case "unhook-rope": return mill.brake.hooked ? "lift-rope-first" : "lever-already-unhooked";
    case "pawl": return "pawl-moving";
    case "controls": return command.controls.pawl ? "pawl-moving" : null;
    case "rehook": return mill.winding.phase === "secured" ? "cap-secured" : "keep-hauling";
    default: return null;
  }
}

/** Stage failures can arrive after the original command succeeded, while the wind turns the sail. */
export function millerWarnings({ mill, tour }: Pick<Frame, "mill" | "tour">): MillerMessageKey[] {
  const warnings: MillerMessageKey[] = [];
  if (mill.windFromBehind) warnings.push("wind-from-behind");
  if (tour?.action === "storm") warnings.push("storm");
  if (mill.stage.reason) warnings.push(mill.stage.reason);
  if (mill.winding.phase === "rehook") warnings.push("rehook");
  return warnings;
}
