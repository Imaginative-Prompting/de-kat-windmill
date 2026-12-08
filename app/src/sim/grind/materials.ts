// SI for mechanics. Colours are 8-bit sRGB under diffuse white light, before adding binder.
export type Srgb = readonly [number, number, number];
export type ColourStops = readonly [Srgb, Srgb, Srgb];

export interface GrindMaterial {
  label: string;
  origin: "mill" | "display";
  /** Apparent density of dry individual pieces, before voids between pieces (kg/m³). */
  densityKgM3: number;
  hardness: { mohs: number } | { texture: string };
  feedSizeM: number;
  /** Vogel–Peukert effective susceptibility [kg/(J m)] and size × threshold [J m/kg]. */
  fMat: number;
  xWmin: number;
  colour: ColourStops;
  /** Basis for density/hardness, feed size and both breakage constants, and all three colour stops. */
  basis: { physical: string; grinding: string; colour: string };
}

// One fitted susceptibility for the Red Room earth group. Density, feed size and threshold still differ.
const earthSusceptibility = .34;
export const materials = {
  chalk: {
    label: "Champagne chalk", origin: "mill", densityKgM3: 1750, hardness: { mohs: 3 },
    feedSizeM: .018, fMat: .217, xWmin: .00040, colour: [[202, 193, 168], [231, 225, 207], [245, 243, 234]],
    basis: { physical: "Estimated porous dry lump density below calcite crystal density. Mohs 3 is the calcite constituent (Handbook of Mineralogy, calcite).",
      grinding: "Estimated broken barrow lumps near the coarse end of the bed grid. Sensitivity fitted to the reported chalk throughput in the Bft 5 lab; the small fracture threshold is estimated for friable chalk.",
      colour: "Estimated warm cream in lump shadows, rising to near-white as dry calcite scatters light." },
  },
  "yellow-ochre": {
    label: "Yellow ochre", origin: "mill", densityKgM3: 2600, hardness: { mohs: 4 },
    feedSizeM: .010, fMat: earthSusceptibility, xWmin: .00057, colour: [[136, 88, 33], [193, 137, 51], [217, 171, 84]],
    basis: { physical: "Estimated clay/goethite aggregate density and effective mineral scratch hardness. The clay dilutes the denser iron oxyhydroxide.",
      grinding: "Estimated centimetre-sized dry earthy nodules. Goethite-bearing grains persist after the clay aggregate falls apart.",
      colour: "Estimated ochre brown in the lumps, mustard yellow as iron-bearing earth disperses." },
  },
  "red-ochre": {
    label: "Red ochre", origin: "mill", densityKgM3: 2900, hardness: { mohs: 4.5 },
    feedSizeM: .010, fMat: earthSusceptibility, xWmin: .00066, colour: [[110, 48, 35], [163, 68, 44], [190, 98, 69]],
    basis: { physical: "Estimated clay/hematite mixture, denser and harder than the yellow earth batch.",
      grinding: "Estimated shovelled earth nodules. The shared earth fit applies; hard hematite inclusions raise the fracture threshold.",
      colour: "Estimated dark brick-red to a more diffusely reflecting iron-oxide red." },
  },
  "raw-umber": {
    label: "Raw umber", origin: "mill", densityKgM3: 2700, hardness: { mohs: 4 },
    feedSizeM: .009, fMat: earthSusceptibility, xWmin: .00057, colour: [[64, 51, 39], [99, 78, 55], [129, 107, 80]],
    basis: { physical: "Estimated clay-rich iron/manganese earth aggregate, intermediate mineral hardness and density.",
      grinding: "Estimated small dry clods, friable around harder mixed oxide grains.",
      colour: "Estimated deep cool brown to a muted lighter brown; manganese darkens all grades." },
  },
  "burnt-sienna": {
    label: "Burnt sienna", origin: "mill", densityKgM3: 2550, hardness: { mohs: 4.5 },
    feedSizeM: .009, fMat: earthSusceptibility, xWmin: .00070, colour: [[105, 48, 33], [161, 75, 45], [192, 108, 72]],
    basis: { physical: "Estimated porous calcined earth with iron oxide in a clay matrix.",
      grinding: "Estimated roasted clods. Calcining gives more resistant aggregates than a loose raw earth.",
      colour: "Estimated orange-red hematitic burnt earth; the finer powder returns more light." },
  },
  "tile-red": {
    label: "Tile red", origin: "mill", densityKgM3: 2080, hardness: { mohs: 6 },
    feedSizeM: .020, fMat: earthSusceptibility * .25, xWmin: .00115, colour: [[118, 56, 40], [168, 87, 62], [201, 130, 100]],
    basis: { physical: "Estimated porous fired earthenware density and effective scratch hardness including quartz grains.",
      grinding: "Estimated pre-broken roof-tile shards at the feed-size limit. The fired ceramic matrix needs more work than unfired clods.",
      colour: "Estimated iron-red fracture faces becoming lighter terracotta dust." },
  },
  logwood: {
    label: "Logwood chips", origin: "mill", densityKgM3: 870, hardness: { texture: "Tough, fibrous heartwood" },
    feedSizeM: .006, fMat: earthSusceptibility * .50, xWmin: .00062, colour: [[69, 40, 42], [107, 65, 65], [142, 98, 91]],
    basis: { physical: "Estimated dry dense hardwood chip density including wood pores. Hardness described by fibre behaviour.",
      grinding: "Estimated screen-equivalent chip width after the chopping tub. Fibres resist transverse fracture.",
      colour: "Estimated brown-purple dry heartwood fines, before extraction of the dye." },
  },
  brazilwood: {
    label: "Brazilwood chips", origin: "mill", densityKgM3: 1000, hardness: { texture: "Dense, interlocked heartwood" },
    feedSizeM: .006, fMat: earthSusceptibility * .40, xWmin: .00075, colour: [[111, 52, 35], [156, 74, 46], [184, 109, 74]],
    basis: { physical: "Estimated dense dry pernambuco heartwood including wood pores. Hardness described by fibre behaviour.",
      grinding: "Estimated width of pre-chopped chips. Dense interlocked fibres resist grinding more than logwood.",
      colour: "Estimated red-orange shavings becoming a paler wood powder, before extraction." },
  },
  cochineal: {
    label: "Cochineal", origin: "mill", densityKgM3: 1120, hardness: { texture: "Soft, fatty dried insect" },
    feedSizeM: .004, fMat: earthSusceptibility * 2.6, xWmin: .00012, colour: [[68, 49, 51], [110, 54, 68], [147, 76, 88]],
    basis: { physical: "Estimated density of dried organic tissue including fat and chitin. Mohs scratch hardness has little meaning here.",
      grinding: "Estimated millimetre-scale dried insects; soft bodies rupture readily, with residual cuticle and fat.",
      colour: "Estimated dark dried insects opening into a wine-red powder. Extracted carmine has a different colour." },
  },
  "lapis-lazuli": {
    label: "Lapis lazuli", origin: "display", densityKgM3: 2650, hardness: { mohs: 5.5 },
    feedSizeM: .012, fMat: earthSusceptibility * .35, xWmin: .00095, colour: [[38, 52, 120], [54, 77, 166], [153, 158, 186]],
    basis: { physical: "Estimated composite rock density and hardness from lazurite with calcite, pyrite and silicates (Handbook of Mineralogy, lazurite).",
      grinding: "Estimated pre-cracked display-rock fragments. Resistant silicates grind more slowly than earth pigments.",
      colour: "Estimated rich mineral blue through pigment grade, then weak grey-blue as unseparated lapis is pulverised (Bodleian, Exploring ultramarine)." },
  },
  malachite: {
    label: "Malachite", origin: "display", densityKgM3: 4000, hardness: { mohs: 3.75 },
    feedSizeM: .010, fMat: earthSusceptibility * .55, xWmin: .00070, colour: [[30, 89, 63], [49, 136, 99], [151, 192, 162]],
    basis: { physical: "Rounded mineral density and midpoint of Mohs 3.5–4 (Handbook of Mineralogy, malachite).",
      grinding: "Estimated crushed carbonate fragments: massive mineral takes longer to comminute than porous chalk.",
      colour: "Estimated deep green through green to milky pastel, following size-graded micrographs (GIA, Gems on Canvas)." },
  },
} as const satisfies Record<string, GrindMaterial>;

export type MaterialId = keyof typeof materials;

// Optical comparison from the brief. Azurite is separate from the mill and display inventory.
export const azuriteColour: ColourStops = [[27, 60, 109], [55, 100, 156], [154, 184, 193]];
// Estimated anchor diameters: visible coarse grains, sieve-grade powder, and the grid's finest dust.
// Azurite sRGB estimates follow GIA's dark coarse and pale fine grades photographed in Gems on Canvas.
export const colourDiametersM = [.001, .000075, .000002] as const;

export function powderColour(stops: ColourStops, sizeM: number): Srgb {
  if (!Number.isFinite(sizeM) || sizeM <= 0) throw new RangeError("grain diameter must be finite and positive");
  const [coarse, middle, fine] = colourDiametersM;
  if (sizeM >= coarse) return stops[0];
  if (sizeM <= fine) return stops[2];
  const i = sizeM >= middle ? 0 : 1;
  const t = Math.log(sizeM / colourDiametersM[i]) / Math.log(colourDiametersM[i + 1] / colourDiametersM[i]);
  const channel = (c: number) => Math.round(stops[i][c] + t * (stops[i + 1][c] - stops[i][c]));
  return [channel(0), channel(1), channel(2)];
}
