/* The middle of the sheet, estimated. On Rochester's sheets no camera sees a
 * rock from about 7.4 to 27.4 m from the destination tee: the throwing end
 * camera tracks it to just past its hog line (`line.hog_path`) and the
 * destination one picks it up just before the far hog line (`line.path`).
 * This draws a curve across that stretch from what the chart already has, and
 * only where the two tracks end at those hand-offs (MID_SEEN_NEAR and
 * MID_SEEN_FAR), so a club whose cameras see the middle gets none. It
 * is an estimate, never a track: nothing here may feed a figure or be merged
 * into hog_path or path (the House track, the hit search and the ice report's
 * tail bend read those as tracked).
 *
 * The shape, ported from out/midsheet-1122/gapfill/fill_json.py (the 11/22
 * mid-sheet study, which checked it against Granite rocks with the middle
 * hidden: a 3.5 cm median miss):
 *
 *  - Along the sheet, constant deceleration pinned at the throwing hog
 *    crossing (`t_hog_s`) and the far one (`t_far_s`), from the speed the
 *    delivery itself shows over its last ~2 m (`line.delivery`, [t, y, x] with
 *    t from `t_release_s`). hogtime's `v_hog_m_s` is a band mean, slower than
 *    the hog-to-hog average (impossible) on some rocks, so it is only the
 *    second choice. Without a far crossing the deceleration comes from the
 *    speed: a(v0) = 0.0897 - 0.0140 v0, the Ozarowsky game's 45 timed rocks.
 *  - Across, a cubic Hermite in time through both seams' x and sideways
 *    speed: the near seam a straight fit over the last ~3 m before the hog
 *    line, the far seam one over the first ~2 m past the far hog line. Where
 *    that Hermite inflects (an S, which a curling rock does not do), constant
 *    sideways acceleration instead: x quadratic in t, keeping the near end's
 *    x and slope and the far end's x.
 *  - With no usable timing at all, the same two rules in distance instead of
 *    time: a Hermite in y, or x quadratic in y where that inflects.
 *
 * Frame: metres from the destination tee, +y toward the thrower, +x the
 * thrower's right; points are [y, x] like line.hog_path and line.path.
 * Pure -- core/** may not touch the DOM. */
import { R } from "./constants.mjs";

const TEE_TO_TEE = 34.747;                      // line.mjs's TEE_Y
const HOG_NEAR = TEE_TO_TEE - R.hog;            // the throwing hog line's inside edge, 28.346
// The two timed events, as the stone's centre: hogtime's leading edge on the
// throwing hog line, and fartime's leading edge on the far one.
export const MID_Y_NEAR = HOG_NEAR + R.stone;   // 28.488
export const MID_Y_FAR = R.hog + R.stone;       // 6.543
const D = MID_Y_NEAR - MID_Y_FAR;               // 21.945
const NEAR_WIN = [HOG_NEAR - 0.8, HOG_NEAR + 3.0];   // the near seam's fit
const NEAR_V_WIN = [HOG_NEAR - 0.8, HOG_NEAR + 1.5]; // the delivery's speed at the line
const FAR_WIN = [R.hog - 2.0, 7.4];                  // the far seam's fit
const A_LO = 0.03, A_HI = 0.20;                 // outside this a (v0, T) pair is not believed
const A0 = 0.0897, A1 = -0.0140;                // a(v0) = A0 + A1 * v0
const V_LO = 1.2, V_HI = 4.0;                   // a speed at the hog line worth believing
const STEP_M = 0.5;
// Where Rochester's end cameras hand off, and so the only gap that is filled:
// hog_path ends within ~1.5 m past the throwing hog line (27.57 to 29.32 m on
// every local Rochester chart) and path starts within ~1.5 m of the far one
// (5.19 to 7.17 m). Granite's long cameras see the middle, so its seams sit
// elsewhere (hog_path ends at 22.7 to 24.7 m, path starts anywhere from 3.4
// to 24 m) and its charts get nothing, however long the gap between them.
export const MID_SEEN_NEAR = HOG_NEAR - 1.5;    // 26.846: hog_path's last y at least this
export const MID_SEEN_FAR = R.hog + 1.5;        // 7.901: path's first y at most this

const num = v => typeof v === "number" && Number.isFinite(v);
const span = vs => Math.max(...vs) - Math.min(...vs);

/* Least squares v = a + b u, with the fit's rms. */
function linfit(us, vs) {
  const n = us.length;
  const mu = us.reduce((s, u) => s + u, 0) / n, mv = vs.reduce((s, v) => s + v, 0) / n;
  let suu = 0, suv = 0;
  for (let i = 0; i < n; i++) { suu += (us[i] - mu) ** 2; suv += (us[i] - mu) * (vs[i] - mv); }
  const b = suv / suu, a = mv - b * mu;
  const rms = Math.sqrt(us.reduce((s, u, i) => s + (vs[i] - (a + b * u)) ** 2, 0) / n);
  return { a, b, rms };
}

/* A delivery's repeated (y, x), the tracker standing still, counted once. */
function dedupe(pts) {
  const out = [];
  for (const p of pts) {
    const q = out[out.length - 1];
    if (!q || p[1] !== q[1] || p[2] !== q[2]) out.push(p);
  }
  return out;
}

const within = (y, [lo, hi]) => y >= lo && y <= hi;

/* The near seam: x and dx/ds at the throwing hog crossing, from the delivery
 * where it is dense enough (it is the throwing camera's own track at full
 * rate), else from hog_path; and, from the delivery's clock, the speed and
 * time at the crossing. s runs down the sheet, so dx/ds = -dx/dy. */
function nearSeam(shot) {
  const l = shot.line;
  const dl = dedupe((Array.isArray(l.delivery) ? l.delivery : []).filter(p => Array.isArray(p) && p.length >= 3));
  let pts = dl.filter(p => within(p[1], NEAR_WIN)).map(p => [p[1], p[2]]);
  let src = "delivery";
  if (pts.length < 8 || span(pts.map(p => p[0])) < 1.5) {
    pts = l.hog_path.filter(p => within(p[0], NEAR_WIN));
    src = "hog_path";
  }
  if (pts.length < 3 || span(pts.map(p => p[0])) < 1.0) return null;
  const { a, b } = linfit(pts.map(p => p[0]), pts.map(p => p[1]));
  const out = { x: a + b * MID_Y_NEAR, dxdy: b, dxds: -b, src, v: null, t: null };
  if (src === "delivery" && num(shot.t_release_s)) {
    const vp = dl.filter(p => within(p[1], NEAR_V_WIN));
    if (vp.length >= 6 && span(vp.map(p => p[0])) > 0.3) {
      const { a: c, b: m } = linfit(vp.map(p => p[0]), vp.map(p => p[1]));   // y = c + m t
      out.v = -m;
      out.t = shot.t_release_s + (MID_Y_NEAR - c) / m;
    }
  }
  return out;
}

/* The far seam: x and dx/ds at the far hog crossing, from the path's first
 * ~2 m; failing that (too few points there), from its first three. */
function farSeam(path) {
  const pts = path.filter(p => within(p[0], FAR_WIN));
  let use = pts;
  if (pts.length < 3 || span(pts.map(p => p[0])) < 1.0) {
    use = path.slice(0, 3);
    if (use.length < 2 || Math.abs(use[0][0] - use[use.length - 1][0]) < 0.5) return null;
  }
  const { a, b } = linfit(use.map(p => p[0]), use.map(p => p[1]));
  return { x: a + b * MID_Y_FAR, dxdy: b, dxds: -b };
}

const aOf = v0 => A0 + A1 * v0;
/* Hog to hog in seconds at v0, slowing at a; null if it stops short. */
function tFrom(v0, a) {
  const disc = v0 * v0 - 2 * a * D;
  return disc <= 0 ? null : (v0 - Math.sqrt(disc)) / a;
}

/* A cubic Hermite on [0, h]: value and slope p0, m0 at 0, p1, m1 at h. */
function hermite(u, h, p0, m0, p1, m1) {
  const s = u / h;
  return (2 * s ** 3 - 3 * s ** 2 + 1) * p0 + (s ** 3 - 2 * s ** 2 + s) * h * m0
    + (-2 * s ** 3 + 3 * s ** 2) * p1 + (s ** 3 - s ** 2) * h * m1;
}
/* Its second derivative at the two ends: opposite signs, it inflects. */
function inflects(h, p0, m0, p1, m1) {
  const at = s => ((12 * s - 6) * p0 + (6 * s - 4) * h * m0 + (-12 * s + 6) * p1 + (6 * s - 2) * h * m1) / h ** 2;
  return at(0) * at(1) < 0;
}

/* How the rock moved along the sheet: { v0, a, T, timing }, or null when
 * nothing times it. */
function alongOf(shot, near) {
  const t0 = num(shot.t_hog_s) ? shot.t_hog_s : near.t;
  if (!num(t0)) return null;
  let T = num(shot.t_far_s) && shot.t_far_s - t0 > 0 ? shot.t_far_s - t0 : null;
  const believed = v => num(v) && v >= V_LO && v <= V_HI
    && (T != null ? v > D / T : tFrom(v, aOf(v)) != null);
  let v0 = believed(near.v) ? near.v : believed(shot.v_hog_m_s) ? shot.v_hog_m_s : null;
  if (v0 == null && T == null) return null;
  let a, timing = "measured";
  if (T == null) {
    a = aOf(v0);
    T = tFrom(v0, a);
    timing = "estimated";
    if (T == null) return null;
  } else {
    a = v0 == null ? NaN : 2 * (v0 * T - D) / T ** 2;
    if (!(a >= A_LO && a <= A_HI)) {
      // The speed and the split disagree: a from the split's own mean speed,
      // and v0 re-solved to meet both crossings.
      a = aOf(D / T);
      v0 = D / T + a * T / 2;
      timing = "pinned_a";
    }
  }
  return { t0, T, v0, a, timing };
}

/* The grid, every 0.5 m from the near crossing to the far one. */
function gridYs() {
  const ys = [];
  for (let k = 0; MID_Y_NEAR - STEP_M * k > MID_Y_FAR; k++) ys.push(MID_Y_NEAR - STEP_M * k);
  ys.push(MID_Y_FAR);
  return ys;
}

const r3 = v => Math.round(v * 1000) / 1000;

/* Whether the chart calls this rock hogged, any of the ways it can: the type
 * (classify.py's `hogged`, or a charter's), the miss reason a charter typed,
 * or the delivery's own reason -- unless the far hog line was timed, which
 * classify.py takes as proof it was not. */
export function isHogged(shot) {
  if (!shot) return false;
  if (shot.shot_type === "hogged") return true;
  if (typeof shot.miss_reason === "string" && shot.miss_reason.trim().toLowerCase() === "hogged") return true;
  return shot.reason === "hogged" && !num(shot.t_far_s);
}

/* The estimated stretch for one rock, or null: only between two seen ends
 * that sit at Rochester's hand-offs (hog_path's last y >= MID_SEEN_NEAR,
 * path's first y <= MID_SEEN_FAR), and never for a hogged rock.
 *   pts    what to draw, [y, x]: from hog_path's last point to path's first,
 *          through the grid points between them
 *   grid   the model every 0.5 m from y 28.488 to 6.543, [y, x]
 *   model  "hermite_time" | "const_lateral_accel" (timed) or
 *          "hermite_y" | "const_lateral_y" (untimed)
 *   timing "measured" | "pinned_a" | "estimated" (no far crossing) | null */
export function midsheetOf(shot) {
  const l = shot?.line;
  if (!l || isHogged(shot)) return null;
  const hp = Array.isArray(l.hog_path) ? l.hog_path : [], path = Array.isArray(l.path) ? l.path : [];
  if (hp.length < 2 || path.length < 2) return null;
  const last = hp[hp.length - 1], first = path[0];
  if (!(last[0] >= MID_SEEN_NEAR && first[0] <= MID_SEEN_FAR)) return null;
  const near = nearSeam(shot), far = farSeam(path);
  if (!near || !far) return null;
  const along = alongOf(shot, near);
  let xAt, model, extra = {};
  if (along) {
    const { T, v0, a } = along;
    const v1 = v0 - a * T;
    const u0 = near.dxds * v0, u1 = far.dxds * v1;
    let xOfT;
    if (inflects(T, near.x, u0, far.x, u1)) {
      model = "const_lateral_accel";
      const k = (far.x - near.x - u0 * T) / (T * T / 2);
      xOfT = t => near.x + u0 * t + 0.5 * k * t * t;
    } else {
      model = "hermite_time";
      xOfT = t => hermite(t, T, near.x, u0, far.x, u1);
    }
    xAt = y => {
      const disc = Math.max(v0 * v0 - 2 * a * (MID_Y_NEAR - y), 0);
      return xOfT((v0 - Math.sqrt(disc)) / a);
    };
    extra = { timing: along.timing, t_hog_s: along.t0, t_far_s: along.t0 + T,
              v_hog_m_s: v0, v_far_m_s: v1, decel_m_s2: a };
  } else if (inflects(D, near.x, near.dxds, far.x, far.dxds)) {
    model = "const_lateral_y";
    const k = (far.x - near.x - near.dxds * D) / (D * D / 2);
    xAt = y => { const s = MID_Y_NEAR - y; return near.x + near.dxds * s + 0.5 * k * s * s; };
  } else {
    model = "hermite_y";
    xAt = y => hermite(MID_Y_NEAR - y, D, near.x, near.dxds, far.x, far.dxds);
  }
  const grid = gridYs().map(y => [r3(y), r3(xAt(y))]);
  const pts = [[last[0], last[1]], ...grid.filter(([y]) => y < last[0] && y > first[0]), [first[0], first[1]]];
  return { pts, grid, model, timed: !!along, timing: null, t_hog_s: null, t_far_s: null,
           v_hog_m_s: null, v_far_m_s: null, decel_m_s2: null, ...extra,
           near: { x: near.x, dxds: near.dxds, src: near.src }, far: { x: far.x, dxds: far.dxds } };
}
