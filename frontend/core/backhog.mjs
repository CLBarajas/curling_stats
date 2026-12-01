/* Back-to-hog: the seconds from the rock crossing the throwing end's back
 * line to crossing its hog line, read off the delivery path (schema 8's
 * `line.delivery`, [t, y, x] with t seconds from the release and y house
 * metres from the destination tee). The camera facing the thrower times the
 * path frame by frame from about 3 m behind the tee, so both lines are on it
 * for nearly every rock it followed (B 11/18: 92 of 96, 3.0-4.4 s).
 *
 * The Detail figure and the Timing row both read it from here. Pure -- core/**
 * may not touch the DOM -- and it imports nothing that imports it back.
 */
import { R } from "./constants.mjs";

const TEE_Y = 34.747;          // the throwing tee, house metres
// Outside this a path that crossed both lines is not a delivery read right
// (a stalled or turned-back track); it shows as not timed rather than wrong.
export const BACK_TO_HOG_RANGE_S = [1.5, 8];

/* When the path first crosses `yp` (metres past the throwing tee) going
 * up-sheet, interpolated between its samples; null when it never does. */
function crossing(pts, yp) {
  for (let i = 0; i + 1 < pts.length; i++) {
    const a = pts[i], b = pts[i + 1];
    if (a.yp <= yp && b.yp >= yp && b.yp > a.yp) return a.t + (b.t - a.t) * (yp - a.yp) / (b.yp - a.yp);
  }
  return null;
}

/* Seconds from the back line to the hog line, or null. */
export function backToHog(shot) {
  const d = shot?.line?.delivery;
  if (!Array.isArray(d)) return null;
  const pts = d.filter(p => Array.isArray(p) && p.length >= 3 && p.slice(0, 3).every(Number.isFinite))
    .map(([t, y]) => ({ t, yp: TEE_Y - y }));
  const back = crossing(pts, R.back);
  const hog = back == null ? null : crossing(pts.filter(p => p.t >= back), R.hog);
  if (back == null || hog == null) return null;
  const s = hog - back;
  const [lo, hi] = BACK_TO_HOG_RANGE_S;
  return s >= lo && s <= hi ? s : null;
}

/* "3.7 s", or null with no time. */
export function backToHogText(shot) {
  const s = backToHog(shot);
  return s == null ? null : `${s.toFixed(1)} s`;
}
