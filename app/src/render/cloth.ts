// The sails' cloth (docs/contract.md, "Sail cloth", 29d5ade): under each part:sail-N the model carries one node per
// simulation setting, `cloth:<setting>` (the sim's names, spaces hyphenated: cloth:vol, cloth:duikertje,
// cloth:lange-halve, cloth:halve, cloth:hoge-lijn, cloth:stormeindje, cloth:bare). Each is that state's whole look,
// spread and furled; they overlap in space and one is shown at a time: the one the simulation has set on that sail
// (frame.mill.cloth). The rest of the sail (lattice, boards, cleats, lines) is always shown. Cloth nodes stay out of the
// merged batches (batch.ts `alone`), so switching one is only its visibility.

import type { Object3D } from "three";
import { nodeName } from "../model/mill-index.ts";
import { clothFraction } from "../sim/sails.ts";
import type { Cloth } from "../sim/sails.ts";

/** The simulation's settings, fullest first. */
export const CLOTH_SETTINGS = Object.keys(clothFraction) as Cloth[];
/** A setting's node name. */
export const clothNodeName = (c: Cloth): string => `cloth:${c.replace(/ /g, "-")}`;

/** Under a cloth:* node (one of a sail's alternatives). */
export function inCloth(o: Object3D): boolean {
  for (let p: Object3D | null = o; p; p = p.parent) if (nodeName(p).startsWith("cloth:")) return true;
  return false;
}

export class SailCloth {
  /** Per sail (index 0 = sail-1): each setting's node, where the model has it. */
  readonly sails: Map<Cloth, Object3D>[] = [];
  private shown: (Cloth | null)[] = [];

  constructor(parts: ReadonlyMap<string, Object3D>) {
    for (let n = 1; n <= 4; n++) {
      const nodes = new Map<Cloth, Object3D>();
      const sail = parts.get(`sail-${n}`);
      sail?.traverse((o) => {
        const name = nodeName(o);
        const c = CLOTH_SETTINGS.find((s) => clothNodeName(s) === name);
        if (c && !nodes.has(c)) nodes.set(c, o);
      });
      this.sails.push(nodes);
      this.shown.push(null);
    }
  }

  /** The model carries cloth nodes at all (a model from before the contract has none: nothing to switch). */
  get present(): boolean {
    return this.sails.some((s) => s.size > 0);
  }

  /** Every setting a sail lacks, as "sail-N cloth:<setting>" (the app check fails on any, once the model has cloth). */
  missing(): string[] {
    if (!this.present) return [];
    return this.sails.flatMap((s, i) => CLOTH_SETTINGS.filter((c) => !s.has(c)).map((c) => `sail-${i + 1} ${clothNodeName(c)}`));
  }

  /** Shows each sail's set cloth and hides its others; only sails whose setting changed are touched. */
  apply(cloth: readonly Cloth[]): void {
    this.sails.forEach((nodes, i) => {
      const want = cloth[i];
      if (!want || this.shown[i] === want || !nodes.size) return;
      for (const [c, node] of nodes) node.visible = c === want;
      this.shown[i] = want;
    });
  }

  /** What each sail shows now. */
  showing(): (Cloth | null)[] {
    return [...this.shown];
  }
}
