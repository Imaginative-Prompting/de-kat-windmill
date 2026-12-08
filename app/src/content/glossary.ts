import type { Cloth } from "../sim/sails.ts";
import { modelFile, research } from "./facts.ts";
import type { Source } from "./facts.ts";

export interface GlossaryEntry { nl: string; en: string; meaning: string; partId: string; source: Source }
const mechanism = research("4. Every mechanism, from sails to powder");
const building = research("3. Type and building");
const work = research("6. How the millers run it");
const pigments = research("5. What it grinds, and how");

function term(nl: string, en: string, meaning: string, partId: string, source: Source = mechanism): GlossaryEntry {
  return { nl, en, meaning, partId, source };
}
function setting(control: Cloth | null, nl: string, en: string, meaning: string) {
  return { ...term(nl, en, meaning, "sails"), control };
}

/** Most canvas to least, following Beatrixmolen's Zeilvoeringen (research source 7).
 * The final historical setting removes boards as well. The simulation exposes the other settings. */
export const sailSettings = [
  setting("vol", "vol zeil", "full sail", "The canvas is spread over the full lattice."),
  setting("duikertje", "duikertje", "first reef", "The miller takes in a little canvas from a full sail."),
  setting("lange halve", "lange halve", "long half sail", "More canvas remains spread than on a half sail."),
  setting("halve", "halve", "half sail", "The miller works with roughly half the canvas spread."),
  setting("hoge lijn", "hoge lijn", "high-line reef", "A smaller area of canvas remains than on a half sail."),
  setting("stormeindje", "stormeindje", "storm tip", "Only a small end of the sailcloth remains spread."),
  setting("bare", "blote benen", "bare sails", "The canvas is furled and the sail boards remain in place."),
  setting(null, "blote benen en geknipte nagels", "bare sails with boards removed",
    "With the canvas furled, the miller also removes the removable leading boards."),
] as const;

const names = [
  term("verfmolen", "paint mill", "A mill that grinds dry materials into pigment powder.", "base", pigments),
  term("stellingmolen", "stage mill", "A tower mill with an outside gallery from which the miller can reach the sails.", "stage", building),
  term("bovenkruier", "cap-winding mill", "The miller turns the cap on the fixed tower to face the wind.", "cap", building),
  term("buitenkruier", "externally wound mill", "The miller turns the cap from outside by working the tail.", "tail", building),
  term("gaande werk", "working machinery", "The moving parts that carry power from the sails into the mill.", "upright-shaft"),
  term("gevlucht", "sail cross", "The assembled stocks and sails on the nose of the windshaft.", "sails"),
  term("vlucht", "sail span", "The distance from one sail tip to the opposite tip.", "sails", building),
  term("wiek", "sail", "An arm of the sail cross, including its boards and lattice.", "sail-1"),
  term("enden", "sail ends or passes", "A miller can judge speed by counting each sail as it passes the stage.", "sails", work),
  term("roede", "sail stock", "A beam through the windshaft head that carries a sail on each end.", "sails"),
  term("binnenroede", "inner stock", "The sail stock closer to the cap.", "sail-1"),
  term("buitenroede", "outer stock", "The sail stock farther from the cap.", "sail-2"),
  term("hekwerk", "sail lattice", "The wooden grid supporting the sailcloth.", "sail-1"),
  term("borden", "sail boards", "Boards along the leading side of a sail that catch the wind.", "sail-2"),
  term("zeilvoering", "sailcloth setting", "The amount of canvas the miller sets for the wind and the load.", "sails"),
  term("zwichten", "to reef", "To take in sailcloth as the wind strengthens.", "sails", work),
  term("bovenas", "windshaft", "The inclined shaft carrying the sail cross and brake wheel.", "windshaft"),
  term("bovenwiel", "brake wheel", "The toothed wheel on the windshaft, with a rim for the brake to grip.", "brake-wheel"),
  term("vang", "mill brake", "The brake that grips the brake wheel to slow or hold the sails.", "brake-blocks"),
  term("vangstukken", "brake blocks", "The wooden segments that bear against the rim of the brake wheel.", "brake-blocks"),
  term("vangbalk", "brake lever", "The weighted beam that applies the brake blocks.", "brake-lever"),
  term("vangstok", "brake pole", "The pole linked to the stage rope that lets the miller work the brake lever from below.", "brake-lever"),
  term("kap", "cap", "The turning roof that carries the windshaft.", "cap"),
  term("kruien", "to wind the cap", "To turn the cap until the sails face the wind.", "cap", work),
  term("kruiwerk", "cap-winding gear", "The equipment that lets the cap turn on the tower.", "curb"),
  term("neuten", "sliding blocks", "Greased bearing blocks on which the cap slides as it turns.", "curb"),
  term("kruivloer", "winding curb", "The circular bearing surface at the top of the fixed tower.", "curb"),
  term("overring", "cap bearing ring", "The ring under the cap that bears on the winding gear.", "curb"),
  term("staart", "tail assembly", "The long tail beam and its braces give the miller leverage to turn the cap.", "tail"),
  term("staartbalk", "tail beam", "The main beam sloping from the back of the cap towards the stage.", "tail"),
  term("schoren", "tail braces", "The struts that brace the tail against the cap.", "tail"),
  term("kruirad", "winding wheel", "The handwheel that draws in the winding rope.", "winding-wheel"),
  term("kruireep", "winding rope", "The rope hooked to the stage so the winding wheel can pull the tail round.", "winding-wheel"),
  term("kruihaak", "winding hook", "An iron hook in the stage deck that anchors the rope while the miller turns the cap.", "stage"),
  term("kammen", "cogs", "The projecting teeth of a wooden mill wheel.", "brake-wheel"),
  term("bovenbonkelaar", "upper wallower", "The wheel that takes the drive from the brake wheel onto the upright shaft.", "wallower"),
  term("koningsspil", "upright shaft", "The main vertical shaft that carries power down from the cap.", "upright-shaft"),
  term("steenschijfloop", "stone lantern pinion", "The lantern whose iron staves mesh with the stone wheels.", "lantern"),
  term("staven", "lantern staves", "The bars that act as teeth between the end discs of the lantern.", "lantern"),
  term("steenwiel", "stone wheel", "The large toothed wheel on a stone spindle.", "stone-wheel-n"),
  term("steenspil", "stone spindle", "The upright shaft that takes a pair of runners round the bed.", "spindle-n"),
  term("wervelbalk", "engaging beam", "The beam at the spindle's upper bearing used to put the pair in or out of gear.", "wervelbalk-n"),
  term("kollergang", "edge-runner mill", "The grinding arrangement of upright rolling stones, bed and sweeps.", "runner-frame-n"),
  term("kantsteen", "edge runner", "An upright stone that crushes and shears material as it rolls round the bed.", "runner-n-1"),
  term("legger", "bed stone", "The stationary stone surface under the runners.", "bed-n"),
  term("strijkers", "sweeps", "The moving blades that guide material back under the runners.", "sweeps-s"),
  term("onderbonkelaar", "lower wallower", "The cog wheel on the upright shaft that drives the chopping gear.", "lower-wallower"),
  term("kamwiel", "cam wheel", "The wheel that takes the lower wallower's drive onto the camshaft.", "cam-wheel"),
  term("wentelas", "camshaft", "The shaft carrying the cams that lift the chopping chisels.", "camshaft"),
  term("kapperij", "chopping works", "The part of the mill where falling chisels chip dyewood before grinding.", "tub"),
  term("stampermes", "chopping chisel", "The heavy blade lifted by a cam and dropped into the tub.", "chisel-1"),
  term("schorttouwen", "suspension ropes", "The ropes that hold chisels raised when they are out of work.", "chisel-1"),
  term("kuip", "chopping tub", "The vessel that holds the wood under the falling chisels.", "tub"),
  term("Rode Kamer", "Red Room", "The enclosed room for grinding pigments and dyes separately from the open chalk pair.", "red-room", pigments),
  term("droogschuur", "drying shed", "The shuttered building in which chalk dries before grinding.", "drying-shed", building),
  term("onderbouw", "mill base", "The lower timber structure carrying the octagonal tower.", "base", building),
  term("achtkant", "octagonal tower", "The eight-sided timber body under the cap.", "thatch", building),
  term("riet", "reed thatch", "The reed covering that sheds rain from the tower and cap.", "thatch", building),
  term("stelling", "stage", "The outdoor gallery used to work the sails and winding gear.", "stage", building),
  term("weeg", "boarded wall", "The timber wall beneath the thatch at stage level.", "weeg"),
];
const exportTerm = (id: string, nl: string, en: string, meaning: string) =>
  term(nl, en, meaning, id, { file: modelFile, at: `part:${id}/extras` });
names.push(
  exportTerm("cap-frame", "kapgebint", "cap frame", "The beams supporting the windshaft and its bearings inside the cap."),
  exportTerm("runner-frame-n", "steenoor", "runner frame", "The frame that carries the runners' axle round with the spindle."),
  exportTerm("runner-n-1", "binnenbaan", "inner track", "The runner's path closer to the centre of the bed."),
  exportTerm("runner-s-2", "buitenbaan", "outer track", "The runner's path farther from the centre of the bed."),
  exportTerm("kapperij-frame", "stampergestel", "chisel frame", "The timber guides that keep the falling stampers aligned."),
  exportTerm("spoorbalk", "spoorbalk", "foot-bearing beam", "The timber beneath the upright shaft's foot bearing."),
  exportTerm("floor-0", "begane grond", "ground floor", "The working level containing the runner beds and chopping tub."),
  exportTerm("floor-1", "eerste zolder", "drive floor", "The floor above the runners, where the gears distribute power."),
  exportTerm("floor-2", "stellingzolder", "indoor stage floor", "The floor inside the octagon, above the level of the outside stage."),
  exportTerm("floor-3", "zolder", "loft or upper floor", "A floor inside the timber tower."),
  exportTerm("stair-0-1", "trap", "stairs", "The steps connecting the visitor floors."),
  exportTerm("ladder-2-3", "ladder", "ladder", "A steep means of access between the upper floors."),
  exportTerm("shed", "molenschuur", "mill shed", "The work and storage building around the base of the mill."),
  exportTerm("ground", "erf", "yard", "The ground around the mill buildings."),
  exportTerm("water", "waterkant", "riverbank", "The edge of the mill site alongside the Zaan."),
  exportTerm("dock", "kade", "dock", "The place where boats could unload their cargo."),
  exportTerm("crane", "kraan", "crane", "The lifting gear at the chalk dock."),
  exportTerm("quay", "beschoeiing", "bank edging", "The timber facing along the water's edge."),
);

export const glossary: readonly GlossaryEntry[] = [...names, ...sailSettings].sort((a, b) => a.nl.localeCompare(b.nl, "nl"));
