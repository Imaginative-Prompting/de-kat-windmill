import type { Section } from "../tour/types.ts";
import { openSide, redSide, sideEn, sideNl, underWheelSide } from "./pairs.ts";

export interface TrackCaption {
  section: Section;
  en: { title: string; text: string };
  nl: { title: string; text: string };
  /** The first part is the main subject. All ids are keys in the parts catalogue. */
  partIds: readonly string[];
}

export const trackCaptions: Readonly<Record<string, TrackCaption>> = {
  water: {
    section: "outside", partIds: ["dock", "water", "sails"],
    en: { title: "De Kat from the Zaan", text: "Across the water you can see the sails above the sheds and the dock at the river’s edge. Boats brought chalk to that dock for grinding." },
    nl: { title: "De Kat vanaf de Zaan", text: "Aan de overkant zie je de wieken boven de schuren en de kade aan de Zaan. Daar brachten schippers het krijt aan wal om het te laten malen." },
  },
  dyke: {
    section: "outside", partIds: ["stage", "shed", "drying-shed"],
    en: { title: "From the Kalverringdijk", text: "From the dyke you can see the gallery standing on posts above the sheds. Wind passes through the shutters of the drying shed to dry the chalk." },
    nl: { title: "Vanaf de Kalverringdijk", text: "Vanaf de dijk zie je de stelling op palen boven de schuren. Door de open luiken van de droogschuur kan de wind het krijt drogen." },
  },
  "stage-ring": {
    section: "stage", partIds: ["stage", "sails"],
    en: { title: "Behind the sails", text: "The gallery runs around the thatched tower. Here the miller can reach each sail in turn to set as much canvas as the wind allows." },
    nl: { title: "Achter de wieken", text: "De stelling loopt om het rieten achtkant. Hier kan de molenaar bij elke wiek om zoveel zeil voor te leggen als de wind toelaat." },
  },
  tail: {
    section: "stage", partIds: ["winding-wheel", "tail", "cap"],
    en: { title: "The winding wheel", text: "At the foot of the tail, the miller turns the winding wheel to draw in a rope fixed to the gallery. The tail pulls the cap round until the sails face the wind." },
    nl: { title: "Bij het kruirad", text: "Onderaan de staart draait de molenaar aan het kruirad om een touw in te halen dat aan de stelling vastzit. Zo trekt de staart de kap rond tot de wieken op de wind staan." },
  },
  "runners-open": {
    section: "ground-floor", partIds: [`runner-${openSide}-1`, `runner-${openSide}-2`, `bed-${openSide}`, `sweeps-${openSide}`],
    en: { title: "Beside the chalk stones", text: "Two upright stones roll over the chalk on the open bed. The sweeps push the chalk back into their path for another pass." },
    nl: { title: "Naast de krijtstenen", text: "Twee kantstenen rollen over het krijt op de open ligger. De strijkers schuiven het krijt terug in hun baan voor de volgende ronde." },
  },
  "red-room": {
    section: "ground-floor", partIds: ["red-room", `runner-${redSide}-1`, `runner-${redSide}-2`, `bed-${redSide}`],
    en: { title: "Behind the Red Room glass", text: "Visitors look through the windows at the second pair of grinding stones. The miller grinds one colour at a time and cleans the room between batches of different colours." },
    nl: { title: "Achter het glas van de Rode Kamer", text: "Door de ramen zien bezoekers het tweede koppel kantstenen. De molenaar maalt één kleur tegelijk en maakt de kamer schoon voordat er een andere kleur op de stenen gaat." },
  },
  kapperij: {
    section: "ground-floor", partIds: ["tub", "chisel-1", "camshaft"],
    en: { title: "At the chopping tub", text: "Cams on the shaft lift the chisels one after another. As the chisels drop into the tub, they cut dyewood into chips for the grinding stones." },
    nl: { title: "Bij de kapkuip", text: "De nokken op de wentelas tillen de messen een voor een op. Als de messen in de kuip vallen, hakken ze het verfhout tot snippers voor de maalstenen." },
  },
  "drive-loop": {
    section: "drive-floor", partIds: ["lantern", "stone-wheel-n", "stone-wheel-s", "cam-wheel"],
    en: { title: "Where the drive divides", text: "The iron bars of the central pinion drive whichever stone wheels the miller has engaged. A separate wheel below takes power to the chopping tub." },
    nl: { title: "Waar de aandrijving zich splitst", text: "De ijzeren staven van de steenschijfloop drijven de steenwielen aan die de molenaar in het werk heeft gezet. Een apart wiel daaronder drijft de kapperij aan." },
  },
  "shaft-up": {
    section: "special", partIds: ["upright-shaft", "wallower"],
    en: { title: "Up the upright shaft", text: "The camera follows the shaft up through the floor openings, a route visitors cannot take. The shaft carries power the other way, from the cap down to the machinery." },
    nl: { title: "Langs de koningsspil omhoog", text: "De camera volgt de spil omhoog door de vloeropeningen, waar bezoekers niet doorheen kunnen. De spil brengt de kracht juist omlaag, van de kap naar de werktuigen." },
  },
  "cap-air-orbit": {
    section: "air", partIds: ["cap", "sails", "windshaft", "tail"],
    en: { title: "Top air orbit", text: "Visitors cannot reach the open air around the cap and the 21.8 m sails. This aerial loop sweeps past the poll end and rises over the thatched cap and tailpole toward the Zaan." },
    nl: { title: "Rond de kap in de lucht", text: "Bezoekers kunnen niet in de open lucht rond de kap en het wiekenkruis komen. Deze baan zweeft langs de askop en stijgt over de rieten kap en de staart boven de Zaan." },
  },
  "cap-orbit": {
    section: "special", partIds: ["brake-wheel", "windshaft", "brake-blocks"],
    en: { title: "Inside the cap", text: "Visitors cannot enter the cap, where the sails turn the windshaft and its large brake wheel. The brake blocks close around the rim to slow the sails." },
    nl: { title: "Binnen in de kap", text: "Bezoekers mogen de kap niet in. Hier draaien de wieken de bovenas met het grote bovenwiel, en kan de vang om dat wiel grijpen om de wieken af te remmen." },
  },
  "between-cogs": {
    section: "special", partIds: ["brake-wheel", "wallower", "upright-shaft"],
    en: { title: "Between the wooden cogs", text: "Visitors cannot get this close to the teeth of the two wheels in the cap. Here the tilted windshaft drives the upright shaft below." },
    nl: { title: "Tussen de houten kammen", text: "Bezoekers kunnen niet zo dicht bij de kammen van het bovenwiel en de bovenbonkelaar komen. Hier drijft de schuine bovenas de koningsspil aan." },
  },
  "under-stone-wheel": {
    section: "special", partIds: [`stone-wheel-${underWheelSide}`, "lantern", `spindle-${underWheelSide}`],
    en: { title: `Under the ${sideEn(underWheelSide)} stone wheel`, text: `The camera looks up from beneath the wheel, where visitors cannot stand. When this wheel is engaged, the pinion’s iron bars push its wooden cogs and turn ${underWheelSide === openSide ? "the chalk spindle" : "the Red Room’s spindle"}.` },
    nl: { title: `Onder het ${sideNl(underWheelSide)} steenwiel`, text: `De camera kijkt van onder het wiel omhoog, vanaf een plek waar bezoekers niet mogen staan. Als het wiel in het werk staat, duwen de ijzeren staven tegen de houten kammen en draait ${underWheelSide === openSide ? "de steenspil van de krijtstenen" : "de steenspil van de Rode Kamer"}.` },
  },
};
