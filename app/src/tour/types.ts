// The tour's track data (docs/contract.md, "Track data"), plus a few optional fields the engine adds.

export type V3 = [number, number, number];

// "air" (release 13): views from the open air round the cap and sails, where no visitor can go (the cap air orbit; R14's
// unreachable views join it). Not "special": that section is inside the machinery.
export type Section = "outside" | "air" | "stage" | "ground-floor" | "drive-floor" | "special";

export const SECTION_LABEL: Record<Section, string> = {
  outside: "Outside",
  air: "In the air",
  stage: "The stage",
  "ground-floor": "Ground floor",
  "drive-floor": "Drive floor",
  special: "Where nobody goes",
};

export const SECTION_ORDER: Section[] = ["outside", "air", "stage", "ground-floor", "drive-floor", "special"];

export interface TrackLook {
  /**
   * - `target`: look at a point (or a point that moves along the track: `targets`);
   * - `along`: look along the path, a little ahead;
   * - `orbit-centre`: look towards the vertical axis through `centre`, at the camera's own height plus `pitch`.
   */
  mode: "target" | "along" | "orbit-centre";
  target?: V3;
  /** A target that moves along the track: `u` is the track parameter 0..1 (sorted). */
  targets?: { u: number; p: V3 }[];
  centre?: V3;
  /** `along`: metres ahead to aim at. */
  ahead?: number;
  /** `along` / `orbit-centre`: base pitch in degrees (+ up). */
  pitch?: number;
  /** `along` / `orbit-centre`: base yaw offset in degrees (+ turns left), e.g. to look ahead round a ring. */
  yaw?: number;
}

export interface Track {
  id: string;
  section: Section;
  label: string;
  kind: "loop" | "path";
  /** Catmull-rom control points (centripetal), metres, in `frame`'s coordinates. */
  points: V3[];
  look: TrackLook;
  /** How far the view may turn from the designed framing, ± degrees. */
  yawLimit: number;
  pitchLimit: number;
  /** Vertical field of view range (degrees, at 16:9 landscape; narrow screens widen it). */
  fov: [number, number];
  /** Idle drift, metres per second along the track (negative = backwards). */
  driftSpeed: number;
  /** Where the camera starts, 0..1 along the track. */
  start: number;
  /** It looks at its subject from another room, through glass (as a visitor would), on purpose: the app check's
   * same-room guard lets it pass. */
  throughGlass?: boolean;
  // Engine additions (optional):
  /** Coordinates are world (default) or in the cap's frame, turning with the cap. */
  frame?: "world" | "cap";
  /** The designed field of view; defaults to the top of `fov`. */
  fovDefault?: number;
  /** Where its hotspot sits (same frame as `points`); defaults to the look target or the track's start. */
  hotspot?: V3;
  /** One line for the track list. */
  blurb?: string;
  /** How big the thing it looks at is (m): its look target may sit inside it (the checks' line of sight). */
  subjectRadius?: number;
  /** The mill part it shows (an id in mill.parts), for a track whose look has no target point (the shaft it spirals up):
   * the app check's guard measures the start frame's share on that part and the room it stands in. */
  subjectPart?: string;
  /**
   * On a narrow (portrait) screen: "width" (default) widens the view to keep the sides, for interiors; "height" keeps
   * the shot's height, for a tall subject such as the whole mill from outside.
   */
  portrait?: "width" | "height";
  /** Optional ceiling on widened portrait vertical FOV (degrees, default 100) to avoid fisheye bowing in interiors. */
  portraitFovMax?: number;
  /** The camera's near plane on this track, m (default 0.05). The tracks that thread the gears use less. */
  near?: number;
}
