import { colourDiametersM, materials, powderColour } from "../sim/grind/materials.ts";
import type { MaterialId, Srgb } from "../sim/grind/materials.ts";
import { openEn, redEn } from "./pairs.ts";

interface Quotation {
  title: string;
  file: string;
  quote: string;
  url?: string;
}

interface MaterialText {
  nl: string;
  what: string;
  provenance: string;
  millUse: string;
  handling: string;
  colourChange: string;
  sources: {
    research: Quotation;
    operator: Quotation;
    background?: { title: string; url: string };
  };
}

export interface MaterialCard extends MaterialText {
  id: MaterialId;
  en: string;
  context: "mill" | "display";
  colour: {
    confidence: "estimated";
    source: string;
    samples: readonly { diameterM: number; rgb: Srgb }[]; // coarse → fine, dry, before binder or dye extraction
  };
}

function research(quote: string): Quotation {
  return { title: "Mill research, §5. What it grinds, and how", file: "docs/research.md", quote };
}

function operator(page: "dyes" | "the-mill" | "the-miller", quote: string): Quotation {
  const titles = { dyes: "Dyes", "the-mill": "The mill", "the-miller": "The miller" };
  return { title: `De Kat · ${titles[page]}`, quote,
    file: `local/sources/verfmolendekat/the-paintmill_${page}.txt`,
    url: `https://www.verfmolendekat.com/en/the-paintmill/${page}/` };
}

function cameo(page: string) {
  return { title: `Museum of Fine Arts, Boston · ${page}`, url: `https://cameo.mfa.org/wiki/${page.replaceAll(" ", "_")}` };
}

const earthResearch = research("large batches of one colour");
const earthOperator = operator("the-miller", "all ground fine in our closed mill chamber");
const earthOrigin = "The miller names France and Italy as sources for the earth colours as a group.";
const woodResearch = research("chopped to chips");
const woodOperator = operator("dyes", "then ground further in the “Red Room”");
const displayResearch = research("lapis lazuli and natural ultramarine, synthetic ultramarine, malachite");
const displayOperator = operator("dyes", "lapis lazuli, malachite and chalk");

function card(id: MaterialId, text: MaterialText): MaterialCard {
  const model = materials[id];
  return { id, en: model.label, context: model.origin, ...text,
    colour: {
      confidence: "estimated",
      source: `app/src/sim/grind/materials.ts#${id}`,
      samples: colourDiametersM.map(diameterM => ({ diameterM, rgb: powderColour(model.colour, diameterM) })),
    } };
}

/** Select by the same id as the grind bed. Source quotes accompany the mill use on each card. */
export const materialContent: Readonly<Record<MaterialId, MaterialCard>> = {
  chalk: card("chalk", {
    nl: "Champagnekrijt",
    what: "Chalk is soft limestone formed from the tiny shells and plates of sea organisms.",
    provenance: "De Kat receives chalk in lumps from the Champagne region of France.",
    millUse: `Wind dries the lumps in the shed before the open ${openEn} stones grind them. Forbo uses the powder as filler in linoleum.`,
    colourChange: "The warm beige of the lumps lightens to ivory, then to an almost white powder.",
    handling: "Keep the scoop close to the container so fine chalk stays out of the air.",
    sources: { research: research("under the big open edge runners"), operator: operator("the-mill", "linoleum maker Forbo as a filler"), background: cameo("Chalk") },
  }),
  "yellow-ochre": card("yellow-ochre", {
    nl: "Gele oker",
    what: "Yellow ochre is a clay-rich earth. An iron mineral called goethite gives it its yellow colour.",
    provenance: earthOrigin,
    millUse: "The miller grinds yellow ochre in the enclosed Red Room and cleans the room before changing colour.",
    colourChange: "The brown lumps break down to mustard yellow and then a lighter golden yellow.",
    handling: "Use a clean scoop so darker pigments do not dull the yellow.",
    sources: { research: earthResearch, operator: earthOperator, background: cameo("Yellow ocher") },
  }),
  "red-ochre": card("red-ochre", {
    nl: "Rode oker",
    what: "Red ochre is earth coloured by hematite, a red iron oxide mixed with clay.",
    provenance: earthOrigin,
    millUse: `The ${redEn} stones grind a batch of red ochre behind the Red Room windows.`,
    colourChange: "Dark brick-red grains become a stronger red, then a softer, lighter clay red.",
    handling: "Clean up the red powder before opening the next colour.",
    sources: { research: earthResearch, operator: earthOperator, background: cameo("Red ocher") },
  }),
  "raw-umber": card("raw-umber", {
    nl: "Ruwe omber",
    what: "Raw umber is an unheated brown earth. Iron and manganese compounds give it its dark colour.",
    provenance: earthOrigin,
    millUse: "The miller lists umber among the earths ground in the Red Room. The simulation uses the raw grade.",
    colourChange: "Deep brown clods turn earth brown and finally a lighter, muted brown.",
    handling: "Keep this manganese-bearing earth covered when the powder is at rest.",
    sources: { research: earthResearch, operator: earthOperator, background: cameo("Raw umber") },
  }),
  "burnt-sienna": card("burnt-sienna", {
    nl: "Gebrande siena",
    what: "Heating raw sienna changes its iron compounds and gives this earth its reddish brown colour.",
    provenance: earthOrigin,
    millUse: "The miller names sienna among the pigments ground in the closed chamber. The simulation starts with the burnt grade.",
    colourChange: "Dark red-brown clods give a rusty powder that turns a lighter orange-brown as it gets finer.",
    handling: "Label the powder as burnt sienna so it stays distinct from raw sienna.",
    sources: { research: earthResearch, operator: earthOperator, background: cameo("Burnt sienna") },
  }),
  "tile-red": card("tile-red", {
    nl: "Pannenrood",
    what: "Tile red is a pigment made from pieces of fired clay roofing tile.",
    provenance: "De Kat identifies roof tiles as the raw material.",
    millUse: "The Red Room stones grind the fired fragments into a terracotta pigment.",
    colourChange: "The broken tile faces are brick red. The grains lighten to a rusty red and the finest dust to pale terracotta.",
    handling: "Handle broken tile carefully because freshly broken edges can be sharp.",
    sources: { research: research("from ground roof tiles"), operator: operator("dyes", "tile red (from ground roof tiles)") },
  }),
  logwood: card("logwood", {
    nl: "Blauwhoutsnippers",
    what: "Logwood, also called Campeche wood, is a tropical hardwood whose dark heartwood yields a textile dye.",
    provenance: "The tree grows naturally from southern Mexico to Honduras.",
    millUse: "The chisels chop the wood into splinters. The miller takes them to the Red Room stones to grind them finer.",
    colourChange: "The dry chips go from dark purple-brown through reddish brown to a dusty rose-brown before any dye is extracted.",
    handling: "Collect the wood dust at the grinder so it stays out of the air.",
    sources: { research: woodResearch, operator: woodOperator, background: { title: "Kew · Haematoxylum campechianum",
      url: "https://powo.science.kew.org/taxon/urn:lsid:ipni.org:names:316401-2/general-information" } },
  }),
  brazilwood: card("brazilwood", {
    nl: "Fernambukhoutsnippers",
    what: "Brazilwood, or pernambuco, has reddish heartwood used to make a dye.",
    provenance: "The pernambuco tree is native to eastern Brazil.",
    millUse: "De Kat names pernambuco among the woods that pass from the chopping tub to the Red Room for grinding.",
    colourChange: "Before dye extraction, the deep red-brown chips become rust-coloured grains and then a lighter orange-brown powder.",
    handling: "Use a scoop for the fibrous chips to avoid splinters.",
    sources: { research: woodResearch, operator: woodOperator, background: { title: "Kew · Paubrasilia echinata",
      url: "https://powo.science.kew.org/taxon/urn:lsid:ipni.org:names:77158012-1/general-information" } },
  }),
  cochineal: card("cochineal", {
    nl: "Cochenille",
    what: "Cochineal is a red dyestuff made from the dried bodies of female scale insects.",
    provenance: "The insects live on prickly pear cacti in places including Mexico and the Canary Islands.",
    millUse: "De Kat describes using the ground insects to dye wool or silk.",
    colourChange: "The dark grey-purple insects break down to burgundy grains and then a muted wine-red powder before the dye is extracted.",
    handling: "Keep the dye scoop separate from food utensils.",
    sources: { research: research("for dyeing wool or silk"), operator: operator("the-mill", "dye your own wool or silk"), background: cameo("Cochineal") },
  }),
  "lapis-lazuli": card("lapis-lazuli", {
    nl: "Lapis lazuli",
    what: "Lapis lazuli is a rock. Its blue mineral, lazurite, can be separated from the other minerals to make natural ultramarine.",
    provenance: "Northeastern Afghanistan is a historic source. The origin of De Kat’s specimen is unrecorded in the display notes.",
    millUse: "The display case shows lapis beside natural and synthetic ultramarine. Grinding the whole rock is an experiment in the simulation.",
    colourChange: "The deep blue intensifies at pigment size, then fades to grey-blue when the whole rock is ground very fine.",
    handling: "Keep coarse and fine samples in separate jars to preserve the difference in colour.",
    sources: { research: displayResearch, operator: displayOperator, background: { title: "Bodleian Libraries · Exploring ultramarine",
      url: "https://www.bodleian.ox.ac.uk/about/libraries/our-work/conservation/exploring-ultramarine" } },
  }),
  malachite: card("malachite", {
    nl: "Malachiet",
    what: "Malachite is a green copper mineral that can be ground for pigment.",
    provenance: "It forms where copper ores weather near the surface. The display notes give no locality for De Kat’s specimen.",
    millUse: "The case displays malachite among the pigment minerals. The simulation lets visitors try grinding a sample.",
    colourChange: "Deep green grains turn a brighter green at pigment size, then lose colour strength and become pale mint green.",
    handling: "Avoid breathing the fine copper-bearing dust.",
    sources: { research: displayResearch, operator: displayOperator, background: { title: "Handbook of Mineralogy · Malachite",
      url: "https://www.handbookofmineralogy.org/pdfs/malachite.pdf" } },
  }),
};

export const grindCopy = {
  feed: { label: "Feed the stones", hint: "Add a shovelful to the bed. Each pass of the stones crushes the grains finer." },
  collect: { label: "Collect powder", hint: "Sieve the charge. Grains that pass go into the bag. Larger pieces stay on the bed.",
    empty: "No powder passes this sieve yet." },
} as const;
