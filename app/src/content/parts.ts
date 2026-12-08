// Index with the suffix of a glTF node name, e.g. parts["brake-wheel"] for part:brake-wheel.
import type { Section } from "../tour/types.ts";
import { pairGeometry } from "../sim/grind/geometry.ts";
import { openEn, openSide, redEn, redSide } from "./pairs.ts";
import { cited, dim, dimsFile, modelFile, modelNumber, ratio, research, rollingRatio, teeth } from "./facts.ts";
import type { Fact, Source } from "./facts.ts";

export interface Label {
  id: string;
  nl: string;
  en: string;
  what: string;
  location: string;
  numbers: readonly Fact[];
  sources: readonly Source[];
  note?: string;
}
export interface PartLabel extends Label { section: Section }
const inventory: Record<string, PartLabel> = {};
export const parts: Readonly<Record<string, PartLabel>> = inventory;
const building = "3. Type and building", machinery = "4. Every mechanism, from sails to powder";
const material = "5. What it grinds, and how", operation = "6. How the millers run it";
function part(id: string, nl: string, en: string, section: Section, what: string, location: string,
  numbers: Fact[], chapter = machinery) {
  if (Object.hasOwn(inventory, id)) throw new Error(`Duplicate part label ${id}`);
  inventory[id] = { id, nl, en, section, what, location, numbers,
    sources: [research(chapter), { file: modelFile, at: `part:${id}/extras` }] };
}

const stageHeight = dim("Stage deck above ground", "octagon.stage_z");
const camLifts = dim("Lifts per chisel per camshaft turn", "kapperij.cams_per_rev", "lifts/rev");
const chiselCount = dim("Chisels", "kapperij.chisels", "count");
const chiselMass = dim("Mass of each chisel", "kapperij.chisel_mass", "kg");
const openSpindleSpeed = cited("Spindle speed in the runner clip", 3.3, "rpm", "measured",
  research(operation, "IMG_2036):** **~{n} rpm**"), "Approximate speed during this shot.");
const chalkRate = cited("Approximate chalk output", 80, "kg/h", "record", research(material, "**Rate:** ~**{n} kg/h**."));
const warp = ratio("windshaft");
const upperRatio = ratio("upright-shaft");
const camRatio = ratio("camshaft");
part("sails", "Gevlucht", "Sail cross", "outside",
  "Wind pushes on the boards and canvas and turns the windshaft.", "On the projecting nose of the cap.",
  [dim("Tip-to-tip span", "sails.span"), cited("Sails", 4, "count", "record", research(machinery, "wind → {n} sails")),
    cited("Low sail speed in the river-view clip", 5, "rpm", "measured", research(operation, "**{n}–6.5 rpm**")),
    cited("High sail speed in the same clip", 6.5, "rpm", "measured", research(operation, "**5–{n} rpm**")), warp]);
for (let i = 1; i <= 4; i++) {
  const inner = i % 2 === 1;
  part(`sail-${i}`, `Wiek ${i} (${inner ? "binnenroede" : "buitenroede"})`, `Sail ${i} · ${inner ? "inner" : "outer"} stock`, "stage",
    "The lattice supports the canvas while boards along the leading edge help the sail take the wind.",
    `One end of the ${inner ? "inner stock, nearer the cap" : "outer stock, farther from the cap"}.`,
    [dim("Lattice starts from hub", "sails.lattice_start_r"), dim("Lattice ends from hub", "sails.lattice_end_r"),
      dim("Leading-board width", "sails.leading_width"), dim("Lattice width behind stock", "sails.trailing_width"), warp]);
}
part("windshaft", "Bovenas", "Windshaft", "special",
  "The sails turn this cast-iron shaft, which carries the brake wheel inside the cap.",
  "Through the front of the cap, resting in bearings at the neck and tail.",
  [warp, dim("Shaft diameter", "windshaft.diameter"), dim("Upward tilt towards the sails", "windshaft.tilt_deg", "°"),
    dim("Height at the mill centreline", "windshaft.z_at_axis")]);
part("brake-wheel", "Bovenwiel", "Brake wheel", "special",
  "Its wooden teeth drive the wallower and its rim gives the brake blocks a surface to grip.",
  "On the windshaft inside the cap.",
  [teeth("brake-wheel"), warp, modelNumber("brake-wheel", "Pitch diameter", 2.90, "m", "pitch d {n} m"),
    dim("Cog pitch", "gears.pitch_cap"), dim("Cross arms", "brake_wheel.arms", "count")]);
part("brake-blocks", "Vangstukken", "Brake blocks", "special",
  "These wooden blocks press against the brake wheel to slow the sails.", "Around the rim of the brake wheel inside the cap.",
  [dim("Blocks", "brake.blocks", "count"), dim("Block width", "brake.block_section", "m", 0),
    dim("Block thickness", "brake.block_section", "m", 1)]);
part("brake-lever", "Vangbalk", "Brake lever", "special",
  "The lever's weight applies the brake and the miller lifts it with a rope to release the wheel.",
  "Beside the brake wheel, with the end of the lever projecting through the rear of the cap and the rope reachable from the stage.",
  [modelNumber("brake-lever", "Beam width", .18, "m", "beam {n} x 0.22 m"),
    modelNumber("brake-lever", "Beam depth", .22, "m", "0.18 x {n} m")]);
part("wallower", "Bovenbonkelaar", "Upper wallower", "special",
  "This wheel takes rotation from the tilted windshaft and turns the vertical shaft below.",
  "At the top of the upright shaft, just beneath the brake wheel.",
  [teeth("wallower"), upperRatio, modelNumber("wallower", "Pitch diameter", 1.43, "m", "pitch d {n} m")]);
part("upright-shaft", "Koningsspil", "Upright shaft", "special",
  "It carries power down through the mill to the gears for grinding and chopping.",
  "On the centreline, between the cap and the foot bearing on the drive floor.",
  [upperRatio, dim("Width across flats", "upright_shaft.section"), dim("Foot bearing above ground", "upright_shaft.foot_z")]);
part("spoorbalk", "Spoorbalk", "Foot-bearing beam", "drive-floor",
  "This timber carries the bearing under the upright shaft.", "Across the drive floor at the foot of the upright shaft.",
  [dim("Foot bearing above ground", "upright_shaft.foot_z")]);
part("lantern", "Steenschijfloop", "Stone lantern pinion", "drive-floor",
  "Its iron staves catch the wooden teeth of each engaged stone wheel.", "On the upright shaft between the stone wheels.",
  [teeth("lantern"), upperRatio, dim("Stave diameter", "lantern.stave", "m", 0),
    dim("Stave length between discs", "lantern.stave", "m", 1), dim("Stave mid-height above ground", "lantern.z")]);

for (const side of ["n", "s"] as const) {
  // north/south: the physical side (the records are of the south bed and spindle); open: the pair pairs.room puts in the
  // open chalk area (the ground-floor swap, 1 Dec: south).
  const north = side === "n", open = side === openSide, nl = north ? "noord" : "zuid", en = north ? "north" : "south";
  const room = open ? "the open chalk-grinding area" : "the closed Red Room";
  const key = `runners.${side}` as const, spindle = `spindle-${side}` as const;
  const wheel = `stone-wheel-${side}` as const;
  const spindleRate = ratio(spindle);
  function bedSize(label: string, key: "beds.diameter" | "beds.thickness"): Fact {
    const recorded = dim(label, key);
    return north ? { ...recorded, confidence: "estimated", note: "The north bed takes the south bed's recorded size in the model." } : recorded;
  }
  part(wheel, `Steenwiel (${nl})`, `Stone wheel · ${en} pair`, "drive-floor",
    "The lantern turns this wheel when the miller puts the stone pair in gear.",
    `On the ${en} stone spindle, on the ${en} side of the lantern.`,
    [teeth(wheel), spindleRate, modelNumber(wheel, "Pitch diameter", 3.06, "m", "pitch d {n} m"),
      dim("Cross arms", "stone_wheel.arms", "count")]);
  const length = cited("Shaft length", 7.5, "m", north ? "estimated" : "record",
    research("2. History (short)", "**{n} m stone spindle**"),
    north ? "The recorded length of the replacement south spindle is also used for the north spindle in the model." : "Replacement south spindle.");
  part(spindle, `Steenspil (${nl})`, `Stone spindle · ${en} pair`, "drive-floor",
    `Its stone wheel turns the spindle, which carries the runner frame round the bed. Under its canvas hood ${north ? "a wooden clamp (klem) is" : "two wooden clamps (klemmen) are"} bolted round it.`,
    `From the ${en} bed through the drive floor to a bearing on the stage floor.`,
    [spindleRate, length, dim("Width of square shaft", "spindles.section"), ...(open ? [openSpindleSpeed] : [])]);
  const beam = `wervelbalk-${side}`;
  part(beam, `Wervelbalk (${nl})`, `Engaging beam · ${en} pair`, "stage",
    "The lever (lichtboom) and pulley tackle (takel) swing the hinged beam, shifting the spindle bearing to put the stone wheel into or out of gear.",
    `Inside at stage level, at the top of the ${en} stone spindle.`,
    [modelNumber(beam, "Beam length", 2.7, "m", "hinged beam {n} m"),
      modelNumber(beam, "Lever length", 2.1, "m", "lever {n} m"),
      { label: "Swing to disengage", value: 4.5, unit: "°", confidence: "estimated",
        source: { file: modelFile, at: `part:${beam}/extras/swing_deg` } }, stageHeight]);
  part(`runner-frame-${side}`, `Steenoor (${nl})`, `Runner frame · ${en} pair`, "ground-floor",
    "The revolving frame carries the runners' axle round the stone bed.",
    `On the ${en} spindle in ${room}.`, [spindleRate, dim("Frame beams above axle", "runner_frame.height")]);
  for (const i of [0, 1]) {
    const inner = i === 0;
    part(`runner-${side}-${i+1}`, `Kantsteen (${nl}, ${inner ? "binnenbaan" : "buitenbaan"})`,
      `Edge runner · ${en} ${inner ? "inner" : "outer"} track`, "ground-floor",
      open ? "The stone rolls and slips over dry chalk, crushing the lumps and grinding them finer."
        : "The stone rolls and slips over pigment or chopped dyewood, grinding the charge against the bed.",
      `On the ${inner ? "inner" : "outer"} track of the bed in ${room}.`,
      [dim("Diameter", key, "m", "diameter"), dim("Width", key, "m", "width"),
        { label: "Approximate mass per runner", value: Math.round(pairGeometry[side].runnerMassKg / 100) / 10,
          unit: "t", confidence: "estimated", calculation: "granite-disc-mass", source: { file: dimsFile, at: `/dims/${key}/value` },
          note: "Estimated as a granite disc from its diameter and width, using 2,700 kg/m³." },
        dim("Track radius", key, "m", "track_radii", i), ratio(spindle, "Orbits of bed per sail revolution"), rollingRatio(side, i)]);
  }
  part(`bed-${side}`, `Legger (${nl})`, `Bed stone · ${en} pair`, "ground-floor",
    "The bed stays still under the runners and provides the surface against which they grind.",
    `Inside the wooden curb in ${room}.`,
    [bedSize("Diameter", "beds.diameter"), bedSize("Thickness", "beds.thickness"), dim("Top above floor", "beds.top_z"),
      ...(open ? [chalkRate] : []), ...(north ? [] : [cited("Bed mass", 9, "t", "record", research(building, "67 cm thick, {n} t (2018)"))])]);
  part(`sweeps-${side}`, `Strijkers (${nl})`, `Sweeps · ${en} pair`, "ground-floor",
    "The sweeps return material from the rim and centre to the path of the runners.",
    `Just above the ${en} bed, moving with its runner frame.`,
    [dim("Sweeps on this pair", "sweeps.count", "count"), spindleRate]);
}

part("lower-wallower", "Onderbonkelaar", "Lower wallower", "drive-floor",
  "Its downward-facing cogs drive the cam wheel for the chopping tub.", "Low on the upright shaft, below the lantern.",
  [teeth("lower-wallower"), upperRatio, dim("Cog plane above ground", "lower_wallower.z"),
    modelNumber("lower-wallower", "Pitch diameter", .90, "m", "pitch d {n} m")]);
part("cam-wheel", "Kamwiel", "Cam wheel", "drive-floor",
  "This wheel turns the horizontal camshaft when the lower wallower pushes its teeth.",
  "On the camshaft, directly below the lower wallower.",
  [teeth("cam-wheel"), camRatio, modelNumber("cam-wheel", "Pitch diameter", 2.02, "m", "pitch d {n} m")]);
part("camshaft", "Wentelas", "Camshaft", "drive-floor",
  "As the shaft turns, its projecting cams lift the chisels and release them into the tub.",
  "Across the drive floor above the chopping tub.",
  [camRatio, modelNumber("camshaft", "Shaft length", 3.29, "m", "{n} m, d"),
    dim("Shaft diameter", "camshaft.diameter"), dim("Axis above drive floor", "camshaft.axis_above_floor"), camLifts]);
for (let i = 1; i <= 4; i++) {
  part(`chisel-${i}`, `Stampermes ${i}`, `Chopping chisel ${i}`, "ground-floor",
    "A cam lifts this chisel and gravity drops its blade into the dyewood.",
    `In the chopping frame above the tub, at position ${i} counting outward along the camshaft.`,
    [chiselMass, dim("Lift", "kapperij.lift"), camLifts, dim("Distance along the camshaft from mill centre", "kapperij.chisel_radial", "m", i-1)]);
}
part("kapperij-frame", "Stampergestel", "Chisel frame", "ground-floor",
  "The frame guides the chisels straight down into the tub.", "Around the chisel stems between the ground and drive floors.",
  [chiselCount, dim("Width of a guided stamper", "kapperij.stamper_section", "m", 0),
    dim("Depth of a guided stamper", "kapperij.stamper_section", "m", 1)]);
part("tub", "Kuip", "Chopping tub", "ground-floor",
  "The tub holds dyewood under the falling chisels until it is chipped for grinding.",
  "On the ground floor below the camshaft, beside the chisel frame.",
  [dim("Diameter", "kapperij.tub", "m", 0), dim("Tub height", "kapperij.tub", "m", 1), chiselCount]);
part("tub-ratchet", "Ratelmechanisme van de kuip", "Chopping tub ratchet", "ground-floor",
  "The lever moves a pawl against the toothed ring to turn the tub one notch at a time, bringing fresh wood under the chisels.",
  "Beside the chopping tub, with the pawl resting against the ring around its base.",
  [dim("Teeth on the tub ring", "kapperij.ratchet_teeth", "count")]);
part("stamperpotten", "Stamperpotten", "Chipping mortars", "ground-floor",
  "The pots hold the material under the falling pestles.",
  "Set into a timber block beside the chopping tub, with a catch trough in front.",
  [dim("Mortar pots", "stamperpotten.pots", "count"), dim("Block length", "stamperpotten.bench", "m", 0),
    dim("Block depth", "stamperpotten.bench", "m", 1), dim("Block top above floor", "stamperpotten.bench", "m", 2)]);
inventory.stamperpotten.note = "“It is used to reduce very hard timber species to fine chips. The end product, amaril, is used as a metal polish.” — Verfmolen De Kat, The mill, ‘Chipping mortar’.";
for (const [i, position] of ["inner", "outer"].entries()) {
  const id = `pestle-${i + 1}`;
  part(id, `Stamper (${i === 0 ? "binnenste" : "buitenste"} pot)`, `Pestle · ${position} mortar`, "ground-floor",
    "The rounded iron foot on this wooden pestle strikes the material in the mortar below.",
    `Suspended over the ${position} pot beside the chopping tub, along the line of the camshaft.`,
    [dim("Position along camshaft from mill centre", "stamperpotten.radial", "m", i),
      modelNumber(id, "Stem width", 0.14, "m", "{n} x 0.16 m stamper"),
      modelNumber(id, "Stem depth", 0.16, "m", "0.14 x {n} m stamper")]);
}

const supports = cited("Greased bearing blocks", 24, "count", "record", research(building, "**{n} neuten**"));
part("cap", "Kap", "Turning cap", "special",
  "The cap turns on the fixed tower so the miller can face the sails into the wind.",
  "At the top of the thatched octagon.",
  [cited("Approximate cap mass", 15, "t", "record", research(building, "about **{n} t**")),
    dim("Top above ground", "cap.top_z"), dim("Radius", "cap.radius")], building);
part("cap-frame", "Kapgebint", "Cap frame", "special",
  "The beams carry the windshaft bearings and hold the machinery in place as the cap turns.",
  "Beneath the thatch inside the turning cap, above the curb.", [supports, dim("Supporting curb above ground", "cap.curb_z")]);
part("curb", "Kruivloer en overring", "Winding curb", "special",
  "The cap slides on greased blocks around this timber ring when the miller winds it.",
  "At the joint between the fixed tower and the turning cap.", [supports, dim("Curb above ground", "cap.curb_z")]);
part("tail", "Staart", "Winding tail", "stage",
  "The miller pulls on the braced tail to turn the cap into the wind.",
  "Behind the cap, sloping down to the winding wheel above the stage.",
  [dim("Bracing struts", "tail.struts", "count"), dim("Height of tail foot", "tail.foot", "m", 1),
    dim("Beam width", "tail.section", "m", 0), dim("Beam depth", "tail.section", "m", 1)]);
part("winding-wheel", "Kruirad", "Winding wheel", "stage",
  "Turning the wheel winds in a rope hooked to the stage and draws the tail round.",
  "At the foot of the tail where the miller can reach it from the stage.",
  [dim("Diameter", "winding_wheel.diameter"), dim("Spokes", "winding_wheel.spokes", "count")]);
part("base", "Onderbouw", "Timber base", "outside",
  "The old timber base carries the thatched tower and encloses the lower machinery.",
  "Inside the main shed, from the yard up to the stage.",
  [dim("Centre to a flat side at ground level", "octagon.base_flat_r"), dim("Top above ground", "octagon.base_top_z"),
    cited("Year of surviving base", 1783, "year", "record", research("2. History (short)", "(onderbouw) dates from {n}"))], building);
part("thatch", "Rieten achtkant", "Thatched tower", "outside",
  "Reed thatch keeps rain off the timber tower and the machinery on its upper floors.",
  "Around the fixed octagon between the boarded base and the cap.",
  [dim("Radius at a lower corner", "octagon.thatch_profile", "m", 0, 1),
    dim("Radius at an upper corner", "octagon.thatch_profile", "m", 9, 1), dim("Thatch thickness", "octagon.thatch_thickness")], building);
part("weeg", "Weeg", "Boarded wall at the stage", "stage",
  "This timber wall closes the lower tower: three stage doors open onto the gallery—the open visitor door on the WNW flat beside the safety gate, a closed door on the SSW flat below the upper window, and an open east door opposite on the ESE flat beside the southeast safety gate.",
  "Immediately above the stage deck and below the skirt of the thatch.",
  [dim("Wall top above ground", "octagon.weeg_top_z"), stageHeight,
    modelNumber("weeg", "Door width", .95, "m", "door {n} x 1.95 m"),
    modelNumber("weeg", "Door height", 1.95, "m", "0.95 x {n} m")], building);
part("stage", "Stelling", "Outside stage", "stage",
  "From the gallery the miller sets the sailcloth, works the brake rope and turns the cap by anchoring the winding rope to iron hooks in the deck.",
  "Around the tower above the shed roof, level with the stage door.",
  [stageHeight, dim("Centre to an outer corner", "stage.outer_corner_r"), dim("Railing height", "stage.rail_height"),
    dim("Winding hooks in the deck", "stage.hook_count", "count")], machinery);
part("stage-gate", "Stellinghek", "Stage safety gate", "stage",
  "A hinged green wire-mesh safety gate closes the stage past the visitor doorway so visitors stay clear of the sails and winding gear; it swings flush against the wall when the sails or tail pass.",
  "Hinged on the boarded wall at the WNW/WSW corner beside the visitor stage door.",
  [modelNumber("stage-gate", "Gate length", 3.27, "m", "length {n} m"),
    modelNumber("stage-gate", "Gate height", 0.78, "m", "height {n} m"),
    stageHeight], operation);
part("stage-gate-se", "Stellinghek (zuidoost)", "Southeast stage safety gate", "stage",
  "A second hinged green wire-mesh safety gate closes the southeast stage deck beside the shed roof gable and swings flush against the wall when the sails or winding gear pass.",
  "Hinged on the boarded wall at the SSE/ESE corner beside the south shed ridge.",
  [modelNumber("stage-gate-se", "Gate length", 3.37, "m", "length {n} m"),
    modelNumber("stage-gate-se", "Gate height", 0.78, "m", "height {n} m"),
    stageHeight], operation);
part("red-room", "Rode Kamer", "Red Room", "ground-floor",
  "The closed room keeps the pigment-grinding work together while the miller processes one colour at a time.",
  `Around the ${redEn} runner pair on the ground floor.`,
  [dim("Room length", "red_room.walls", "m", 0), dim("Room width", "red_room.walls", "m", 1),
    dim("Room height", "red_room.walls", "m", 2)], material);
part("runner-plaque", "Hoekstijl en informatiebord", "Oak corner post and stone plaque", "ground-floor",
  "The heavy oak corner post supports the drive floor above and carries the framed sign describing the 3,000 kg runner stones.",
  "On the ground floor right beside the open chalk runner bed, on the corner post's face.",
  [modelNumber("runner-plaque", "Runner stone mass stated on the plaque", 3000, "kg", "framed {n} kg info plaque")], building);
part("runner-barrier", "Afzetting bij de kantstenen", "Visitor barrier and warning sign", "ground-floor",
  "Timber posts, hemp rope, a warning sign and a low wooden rail keep visitors clear of the turning granite runner stones.",
  `Around the open ${openEn} runner bed on the ground floor.`,
  [modelNumber("runner-barrier", "Timber stanchions", 5, "count", "{n} oak stanchions")], operation);
part("runner-lamps", "Verlichting begane grond", "Ground-floor lanterns and festoon bulbs", "ground-floor",
  "A hanging brass lantern, a small lantern on the south post and a string of warm bulbs light the working floor around the stones.",
  "Under the drive-floor beams around the open chalk runner bed, and on the south corner post.",
  [modelNumber("runner-lamps", "Hanging lanterns", 1, "count", "{n} hanging brass"),
    modelNumber("runner-lamps", "Festoon bulbs", 6, "count", "{n}-bulb yellow festoon")], building);
part("mill-signage", "Borden en waarschuwingen", "Interior signs and historical boards", "drive-floor",
  "Factory boards, a framed Zaanse Schans panorama and visitor safety signs document the mill's history and steep stairs.",
  "Mounted on the walls of the ground floor, drive floor and stage doorway.",
  [modelNumber("mill-signage", "Signage boards", 7, "count", "{n} historical")], building);
part("spindle-wrap-s", "Stofmanchet boven de zuidelijke steenspil", "South spindle canvas dust wrap", "drive-floor",
  `A hood of coated canvas in two tiers, yellow over grey, hugging the square south spindle above ${openSide === "s" ? "the open chalk runner bed" : "the Red Room"} to catch grease and ${openSide === "s" ? "chalk" : "pigment"} dust, with eyelets along the yellow hems. It turns with the spindle.`,
  "On the drive floor, round the south stone spindle between its wooden clamps and the braces of the south stone wheel.",
  [modelNumber("spindle-wrap-s", "Sleeve height", 0.8, "m", "height {n} m")], building);
part("spindle-wrap-n", "Stofmanchet boven de noordelijke steenspil", "North spindle canvas dust wrap", "drive-floor",
  `A hood of grey coated canvas in two tiers hugging the square north spindle above ${openSide === "n" ? "the open chalk runner bed" : "the Red Room"} to catch grease and mill dust, with snap studs along the hems and down a lapped seam. It turns with the spindle.`,
  "On the drive floor, round the north stone spindle between its wooden clamp and the braces of the north stone wheel.",
  [modelNumber("spindle-wrap-n", "Sleeve height", 0.82, "m", "height {n} m")], building);
part("drive-fence", "Houten hekwerk eerste zolder", "Drive-floor wooden visitor fence", "drive-floor",
  "A fence of oak picket boards on three rails, with small posts and foot braces, closing off the turning gearing in the middle of the drive floor; it has a braced gate with a latch on the south side and a sloping handrail beside the south spindle.",
  "Round the middle of the drive floor, from the west wall past the north and east of the stone spindles to the gate on the south side.",
  [modelNumber("drive-fence", "Rail height", 1.04, "m", "top rail {n} m")], building);
part("drive-barrels", "Verfvaten, klompen en blusmiddelen eerste zolder", "Drive-floor pigment casks, clogs and fire gear", "drive-floor",
  "Stacked coopered oak pigment casks along the east tower wall, a pair of yellow Dutch clogs hanging beside the panorama board, a red fire extinguisher and a round red wall-mounted fire hose reel under the stair.",
  "On the drive floor, against the east and southeast octagon walls.",
  [modelNumber("drive-barrels", "Cask height", 0.68, "m", "casks height {n} m")], building);
part("cap-model", "Opengewerkt kapmodel De Kat op standaard", "Cutaway cap demonstration model on stand", "ground-floor",
  "A green-and-white cutaway wooden demonstration model of De Kat's cap, brake wheel, and windshaft on a tall painted post, with bare crossed black sail stocks and no canvas sails.",
  "On the west side of the ground floor, immediately beside the stamperpotten and chopping tub.",
  [modelNumber("cap-model", "Stand height", 1.18, "m", "stand height {n} m")], building);
part("kapperij-ropes", "Schorttouwen bij de kapperij", "Kapperij hanging hoist ropes", "ground-floor",
  "Braided hemp hoist ropes draped from the upper kapperij frame to lift and secure the chisel assembly.",
  "On the west side of the ground floor, hanging along the front-left post of the kapperij frame.",
  [modelNumber("kapperij-ropes", "Drop length", 1.85, "m", "drop length {n} m")], building);
part("kapperij-barrels", "Krijt- en verfvaten bij de kapperij", "Kapperij barrels, lid and pigment drums", "ground-floor",
  "A weathered oak cask and leaning wooden lid beside the chopping tub, with a red pigment drum and white bucket behind.",
  "On the west side of the ground floor, flanking the chopping tub against the west shed wall.",
  [modelNumber("kapperij-barrels", "Barrel height", 0.78, "m", "barrel height {n} m")], building);
part("ground-displays", "Vitrines, borden, tandwiel en kerstguirlandes begane grond", "Ground-floor display cases, boards, giant cogwheel and garlands", "ground-floor",
  "Illuminated pigment apothecary and three-bay display interiors, cutaway miniature windmill model, Delft tile tableau, hinged photo rack, historical boards, giant garlanded spare cogwheel, festive pine garlands, benches and pigment barrels.",
  "Along the ground-floor south, southwest, east and northeast interior walls.",
  [modelNumber("ground-displays", "Spare cogwheel diameter", 2.04, "m", "diameter {n} m")], building);
part("runner-rear-fence", "Achterhekwerk en krijtbankje begane grond", "Ground-floor rear safety fence and bench", "ground-floor",
  "Low slatted oak safety fencing behind the open chalk bed and a wooden chalk-handling bench beside the stairs.",
  "On the ground floor, behind the open chalk runner bed.",
  [modelNumber("runner-rear-fence", "Fence height", 0.85, "m", "fence height {n} m")], building);
part("shed", "Molenschuur", "Main shed", "outside",
  "The shed houses stores, the pigment shop and workrooms around the foot of the mill.",
  "Beside and around the timber base, extending south towards the drying shed.",
  [dim("Ridge above ground", "shed.ridge_z"), dim("River-side eaves above ground", "shed.eaves_wsw_z"),
    dim("Land-side eaves above ground", "shed.eaves_ene_z")], building);
part("drying-shed", "Droogschuur", "Chalk drying shed", "outside",
  "Air passes through the shuttered shed to dry the chalk before it goes under the runners.",
  "Along the water southwest of the mill.",
  [cited("Shutters", 17, "count", "record", research(building, "**{n} shutters**")),
    cited("Approximate drying time", 2, "months", "record", research(building, "~{n} months' drying")),
    cited("Capacity", 8, "t", "record", research(building, "**{n} t** capacity")),
    dim("Eaves above ground", "drying_shed.eaves_z"), dim("Ridge above ground", "drying_shed.ridge_z")], building);
part("ground", "Erf en Kalverringdijk", "Mill yard and dyke", "outside",
  "The dyke gives access to the mill yard from the land side.", "East of the Zaan, between the river and the polder.",
  [dim("Dyke crest above mill ground", "site.dyke_crest_z"), dim("Polder height relative to mill ground", "site.polder_z")], building);
part("water", "Zaan", "River Zaan", "outside",
  "Boats brought chalk to the mill along this river.", "Along the west side of the mill yard.",
  [dim("Water level relative to mill ground", "site.water_z")], building);
part("dock", "Kade", "Crane dock", "outside",
  "Boats could lie alongside the dock to unload chalk.", "At the river's edge beside the crane.",
  [dim("Length along the bank", "dock.size", "m", 1), dim("Width out from bank", "dock.size", "m", 0)], building);
part("crane", "Kraan", "Dock crane", "outside",
  "The crane lifted loads of chalk off the boats.", "On the dock at the Zaan bank.",
  [dim("Post height", "dock.crane_height")], building);
part("quay", "Beschoeiing", "Timber river edging", "outside",
  "The timber edging holds the bank and the platforms carry the sheds where they extend over the water.",
  "Along the water under the main shed and the drying shed.",
  [dim("West edge of main-shed platform, east coordinate from mill centre", "shed.footprint", "m", 8, 0),
    dim("Waterline relative to mill ground", "site.water_z")], building);
part("reeds-south", "Rietkraag zuid", "South bank reeds", "outside",
  "Winter Phragmites reeds line the south-eastern bank of the Zaan beside the mill yard.",
  "Along the south-east riverbank between the drying shed and the Kalverringdijk.",
  [dim("Waterline relative to mill ground", "site.water_z")], building);
part("reeds-north", "Rietkraag noord", "North bank reeds", "outside",
  "Winter Phragmites reeds edge the north-eastern shore of the Zaan past the mill.",
  "Along the north-east riverbank beside the Kalverringdijk.",
  [dim("Waterline relative to mill ground", "site.water_z")], building);
part("skyline-backdrop", "Zaanse horizon", "Distant Zaanse Schans skyline", "outside",
  "Neighbouring mills, sheds and low polder trees frame De Kat across the water and dyke.",
  "Around the distant horizon beyond the Zaan and Kalverringdijk.",
  [modelNumber("skyline-backdrop", "Horizon radius", 228, "m", "radius {n} m")], building);

// Every floor's height is its own (floors.z); the stage deck outside is a separate number (octagon.stage_z). Floor 2 used
// to borrow the stage's: release 11's re-stack puts it at 8.70 m, above the stage's 7.10 (the review, 2 Dec).
const floorHeight = (i: number, label = "Floor height above ground") => dim(label, "floors.z", "m", `floor-${i}`);
/** Planked floors in ascending order. The curb and the cap frame are separate parts above the top floor. Release 11 (the
 * review, 2 Dec): there is no floor 4; one ladder rises from floor 3 into the cap. */
export const floors = ["floor-0", "floor-1", "floor-2", "floor-3"] as const;
part("floor-0", "Begane grond", "Ground floor", "ground-floor",
  "The miller feeds chalk to the open runners and handles dyewood and pigments in the chopping and grinding rooms.",
  "At the foot of the mill, inside the base and adjoining shed.",
  [dim("Ground level relative to Dutch datum", "site.ground_nap", "m NAP")], building);
part("floor-1", "Eerste zolder", "Drive floor", "drive-floor",
  "Here the upright shaft divides the drive between the grinding stones and the chopping gear.",
  "Above the runner beds and below the stage floor.", [floorHeight(1), dim("Plank thickness", "floors.thickness")], building);
part("floor-2", "Stellingzolder", "Indoor stage floor", "stage",
  "Here the miller can put the stone wheels in gear. The door out to the stage is lower, below this floor.",
  "Inside the octagon, above the level of the outside gallery.", [floorHeight(2), dim("Plank thickness", "floors.thickness")], building);
part("floor-3", "Zolder boven de stelling", "Upper floor", "special",
  "The upright shaft passes through this floor on its way to the drive below, and the last ladder rises from here into the cap.",
  "The highest floor in the fixed tower, above the indoor stage floor and below the cap.", [floorHeight(3), dim("Plank thickness", "floors.thickness")], building);
const connections = [
  ["stair-0-1", "Trap naar de eerste zolder", "Stairs to the drive floor", "ground-floor", 0, 1],
  ["stair-1-2", "Trap naar de stellingzolder", "Stairs to the stage floor", "drive-floor", 1, 2],
  ["ladder-2-3", "Ladder naar de zolder", "Ladder to the upper floor", "special", 2, 3],
] as const;
for (const [id, nl, en, section, lower, upper] of connections) {
  const bottom = parts[floors[lower]].en.toLowerCase(), top = parts[floors[upper]].en.toLowerCase();
  part(id, nl, en, section, `It gives access from the ${bottom} to the ${top}.`,
    `Inside the tower at the opening in the ${top}.`,
    [floorHeight(lower, "Lower landing above ground"), floorHeight(upper, "Upper landing above ground")], building);
}
part("ladder-3-cap", "Ladder naar de kap", "Ladder into the cap", "special",
  "The miller climbs this ladder to reach the windshaft and brake.",
  "From the upper floor to a landing just below the cap curb.",
  [floorHeight(3, "Lower landing above ground"), modelNumber("ladder-3-cap", "Upper end above ground", 16.01, "m", "-> {n} m")], building);

/** The keys are the tour's Section ids. A section can share its main part's geometry without replacing its label. */
export const sections: Readonly<Record<Section, Label>> = {
  outside: { id: "outside", nl: "Erf en waterkant", en: "Yard and riverbank",
    what: "Chalk came ashore here and dried in the shuttered shed before grinding.",
    location: "Between the Kalverringdijk and the Zaan.", numbers: parts["drying-shed"].numbers, sources: [research(building)] },
  air: { id: "air", nl: "In de lucht", en: "In the air",
    what: "These views fly round the cap and the turning sails, in the open air where no visitor can go.",
    location: "Around the cap, above the stage and the yard.",
    numbers: [dim("Tip-to-tip span", "sails.span"), dim("Cap top above ground", "cap.top_z")], sources: [research(building)] },
  stage: { ...parts.stage, en: "Stage and winding gear" },
  "ground-floor": { ...parts["floor-0"], id: "ground-floor", numbers: [chalkRate, chiselMass] },
  "drive-floor": { ...parts["floor-1"], id: "drive-floor" },
  special: { id: "special", nl: "Binnen in het gaande werk", en: "Inside the machinery",
    what: "These views follow the shaft through the tower and into the gaps between the working gears.",
    location: "Along the upright shaft, under a stone wheel and inside the cap.",
    numbers: [upperRatio, dim("Cap top above ground", "cap.top_z")], sources: [research(machinery)] },
};

// The building footprint, entrance and operator's account support this placement; the walk-through has no compass.
for (const entry of Object.values(inventory)) {
  const side = entry.id === "red-room" ? redSide : entry.id.match(/-([ns])(?:-[12])?$/)?.[1];
  if (side) {
    entry.sources = [...entry.sources, { file: dimsFile, at: `/dims/pairs.room/value/${side}` }];
    entry.note = `The open chalk pair is to the ${openEn} and the Red Room pair to the ${redEn}: an independent check of the footage against our own account of the two staircases (1 Dec).`;
  }
}

export interface PowerStep { partId: string; line: string }
/** The open chalk pair is the one visitors stand beside and the footage shows running in IMG_2036. */
export const followPower: readonly PowerStep[] = [
  { partId: "sails", line: "Wind presses on the canvas and boards and sets the sail cross turning." },
  { partId: "windshaft", line: "The stocks turn the cast-iron shaft that runs into the cap." },
  { partId: "brake-wheel", line: "The wheel on the windshaft pushes its wooden teeth against the wallower." },
  { partId: "wallower", line: "The wallower turns the drive onto a vertical axis." },
  { partId: "upright-shaft", line: "The upright shaft carries that rotation down to the drive floor." },
  { partId: "lantern", line: "Iron staves on the lantern push against the teeth of the engaged stone wheel." },
  { partId: `stone-wheel-${openSide}`, line: `The ${openEn} stone wheel turns the chalk pair’s spindle more slowly than the lantern.` },
  { partId: `spindle-${openSide}`, line: "The spindle carries the frame round the open bed beside the visitor rail." },
  { partId: `runner-${openSide}-1`, line: "The granite runner rolls over the dry chalk as the frame takes it around." },
  { partId: `bed-${openSide}`, line: "Between the moving stone and the fixed bed, repeated passes crush and rub chalk lumps into powder." },
];

export interface PowerBranch { id: string; label: string; fromPartId: string; steps: readonly PowerStep[] }
export const followPowerBranches: readonly PowerBranch[] = [
  { id: "red-room", label: "The pigment pair behind glass", fromPartId: "lantern", steps: [
    { partId: `stone-wheel-${redSide}`, line: `On the opposite side of the lantern, the ${redEn} stone wheel turns its own spindle.` },
    { partId: `runner-${redSide}-1`, line: `Behind the Red Room window, the ${redEn} runners roll over the pigment.` },
    { partId: `bed-${redSide}`, line: "Against this bed the runners grind the colour fine, and the room is cleaned between colours." },
  ] },
  { id: "chopping-tub", label: "From dyewood to chips", fromPartId: "upright-shaft", steps: [
    { partId: "lower-wallower", line: "Below the stone lantern, the lower wallower drives the cam wheel." },
    { partId: "camshaft", line: "The cam wheel turns this shaft and its cams lift the chisels." },
    { partId: "chisel-1", line: "As each cam passes, the raised chisel drops into the wood." },
    { partId: "tub", line: "The falling blades chop the dyewood in the tub into chips." },
    { partId: `bed-${redSide}`, line: `The miller takes the chips to the Red Room bed, where the ${redEn} runners grind them finer.` },
  ] },
];

export { glossary, sailSettings } from "./glossary.ts";
export type { GlossaryEntry } from "./glossary.ts";
