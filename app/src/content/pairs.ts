// Which runner pair is where, for the words (the ground-floor swap, 1 Dec: the open chalk pair is south and the Red Room
// north, docs/decisions.md#the-ground-floor-swap). From the dimension sheet's pairs.room through the sim's chalkPair, so the text
// follows the model and never says a side by itself.
import { chalkPair } from "../sim/drive.ts";

export type Side = "n" | "s";
/** The open chalk pair's side and the Red Room's. */
export const openSide: Side = chalkPair, redSide: Side = chalkPair === "n" ? "s" : "n";
export const sideEn = (s: Side) => (s === "n" ? "north" : "south"), sideNl = (s: Side) => (s === "n" ? "noordelijke" : "zuidelijke");
export const openEn = sideEn(openSide), redEn = sideEn(redSide), openNl = sideNl(openSide), redNl = sideNl(redSide);
/** The stone wheel the "under the stone wheel" shot looks up at: where the model puts anchor:mesh-lantern-stone (the
 * south wheel since the model build's 793ea4e, 1 Dec; build_mill.py places it by spindles.bearing_deg.s). */
export const underWheelSide: Side = "s";
