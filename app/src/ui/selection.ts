// Selection dismissal rules, capped bottom-sheet detents, and camera framing shift math (release 13, design note 2 Dec).
// Plain math & rules, no DOM — unit-tested directly in node.

export type SheetDetent = "closed" | "peek" | "expanded";

export interface SheetHeights {
  /** Default capped height (~34% of viewport height on portrait phones). */
  peekPx: number;
  /** Optional drag-up expanded reading height (~58% of viewport height). */
  expandedPx: number;
}

/**
 * Large architectural shells, floors, and outdoor ground/horizon surfaces that fill the background of nearly every
 * view. Tapping one selects it normally when no card is open, but while a part card is ALREADY open, tapping one
 * acts as "tap empty space" and dismisses the current selection instead of jumping to "Timber base" or "Ground floor".
 */
export const BACKDROP_PARTS: ReadonlySet<string> = new Set([
  "base", "thatch", "weeg", "shed", "ground", "water", "quay",
  "reeds-south", "reeds-north", "skyline-backdrop",
  "floor-0", "floor-1", "floor-2", "floor-3", "floor-4",
]);

export function isBackdropPart(id: string): boolean {
  return BACKDROP_PARTS.has(id);
}

export type TapDecision =
  | { action: "none" }
  | { action: "select"; id: string }
  | { action: "dismiss" };

/**
 * Decide what tapping a 3D point (which hit `hitId` or null) should do given `currentId` (currently open part card).
 * - Nothing open: select whatever was tapped (or none).
 * - Card open: tapping nothing, the same part again, or any structural backdrop dismisses cleanly; tapping a
 *   different focal mechanism/prop switches directly to it.
 */
export function resolvePartTap(currentId: string | null, hitId: string | null): TapDecision {
  if (!currentId) return hitId ? { action: "select", id: hitId } : { action: "none" };
  if (!hitId || hitId === currentId || isBackdropPart(hitId)) return { action: "dismiss" };
  return { action: "select", id: hitId };
}

/** Capped mobile bottom-sheet heights (~34% default peek, ~58% optional drag-up expand). */
export function sheetHeights(viewportHeightPx: number): SheetHeights {
  const h = Math.max(320, viewportHeightPx);
  const peekPx = Math.round(Math.min(Math.max(220, h * 0.34), 310));
  const expandedPx = Math.round(Math.min(Math.max(peekPx + 120, h * 0.58), h - 110));
  return { peekPx, expandedPx };
}

/**
 * Upward vertical projection shift (CSS px) for CameraController.setViewOffsetY(). Shifts the optical center to the
 * midpoint of the unobstructed upper viewport above the sheet (capped at 26% of viewport height). Returns 0 on desktop.
 */
export function sheetViewOffsetPx(sheetHeightPx: number, viewportHeightPx: number, isMobileSheet: boolean): number {
  if (!isMobileSheet || sheetHeightPx <= 0 || viewportHeightPx <= 0) return 0;
  return Math.min(sheetHeightPx * 0.5, viewportHeightPx * 0.26);
}

/**
 * Snap target after releasing a vertical sheet drag.
 * `velocityPxPerMs` > 0 means dragging downward (toward closing); < 0 means dragging upward (toward expanding).
 */
export function resolveSheetSnap(
  currentHeightPx: number,
  velocityPxPerMs: number,
  heights: SheetHeights,
): SheetDetent {
  if (velocityPxPerMs > 0.45 && currentHeightPx < heights.expandedPx - 40) return "closed";
  if (velocityPxPerMs < -0.45) return "expanded";
  if (currentHeightPx < heights.peekPx - 64) return "closed";
  if (currentHeightPx > (heights.peekPx + heights.expandedPx) * 0.5) return "expanded";
  return "peek";
}

/**
 * Compute a gentle extra look pitch delta (radians; negative pitches camera down so the tapped part rises on screen)
 * when a tapped part would still sit behind or too close to the top of the mobile sheet even after `setViewOffsetY`.
 * Returns 0 if the part is already comfortably framed inside the unobstructed upper viewport.
 */
export function partPitchNudgeRad(
  partScreenY: number,
  viewportHeightPx: number,
  sheetHeightPx: number,
  viewOffsetPx: number,
  verticalFovDeg: number,
): number {
  if (viewportHeightPx <= 0 || sheetHeightPx <= 0) return 0;
  const shiftedY = partScreenY - viewOffsetPx;
  const visibleTop = 104;
  const visibleBottom = viewportHeightPx - sheetHeightPx - 28;
  if (visibleBottom <= visibleTop + 60) return 0;
  if (shiftedY >= visibleTop && shiftedY <= visibleBottom) return 0;
  const desiredY = visibleTop + (visibleBottom - visibleTop) * 0.52;
  const dyPx = shiftedY - desiredY;
  const radPerPx = ((verticalFovDeg * Math.PI) / 180) / viewportHeightPx;
  return Math.max(-0.42, Math.min(0.32, -dyPx * radPerPx));
}
