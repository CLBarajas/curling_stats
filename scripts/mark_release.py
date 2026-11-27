#!/usr/bin/env python
"""Mark, by eye, the frame the thrower's hand leaves the handle.

The pose release (the throwing wrist rising off the handle, read by a COCO pose
model on the long camera facing the thrower) needs a baseline it did not make
itself. This serves the same kind of scrubber as ``mark_hog.py``: the camera
that faces the thrower, cropped to follow the rock at one metric scale with the
handle in the middle, every frame from the tee to past the end of the delivery
path. A person steps to the first frame the hand is clearly off and marks it.
Nothing a model saw is drawn -- no wrist, no read, no distance -- so a mark is
the person's alone.

The camera facing the thrower is a long camera at the far end on Granite's
stream, and on Rochester's the end camera just past the throwing end's hog
line, looking back at the hack. An end camera's picture stops just past that
hog line, so its frames stop once the rock has left the picture (`EDGE_M`): a
hand still on then is "still on at the end".

    # on the GPU box, where the video is (inside the worker image):
    python scripts/mark_release.py --timeline tl.json --video v.mp4 \\
        --rocks 1:5,2:7 --out /data/mark --extract-only
    # every rock of the game with a delivery path, in a seeded random order:
    python scripts/mark_release.py --timeline out/<run>/timeline.json --video v.mp4 \\
        --all --seed 20261122 --tag B1118 --out out/release-marks/b1118 --extract-only
    # wherever it is served from:
    python scripts/mark_release.py --out /data/mark --prepared --host 0.0.0.0

Marks are written as they are made (``marks.json``, keyed by rock id), so it
can be closed and reopened. A mark is the frame's time from the release
(``t_release_s``), or "held" when the hand is still on at the last frame, or
null for can't tell. Each save keeps the file it replaces as
``marks.json.bak``, and only the page's own JSON, from its own origin, is
taken -- see `make_server`. ``scripts/release/marks_from_session.py`` turns a
session into a ``datasets/releasemarks`` file.
"""

import argparse
import json
import math
import os
import random
import shutil
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FPS = 30.0
# marks.json for a few hundred rocks is a few kB; a megabyte is no save.
MAX_SAVE_BYTES = 1 << 20
TEE_Y = 34.747
# hogtime.CAMERA_FOR[OTHER_HOUSE[house]], by the house the end is played to:
# the camera facing the thrower -- the long camera at the far end, or on an
# end-camera club the one at the throwing end (`analyze._end_views` names
# those by the same roles).
CAMERA = {"top": "right", "bottom": "left"}
# The crop, in metres around the rock's ice point at its own depth: wide enough
# for both hands and the handle, tall enough for the forearm. On Rochester's
# end cameras (B 11/18, both cameras, tee to past the hog line) it holds the
# hand and handle through the slide and the thrower's head at the tee; at
# 120-240 px/m there against 140-180 on Granite's, the scale is much the same.
ACROSS_M, UP_M, DOWN_M = 0.7, 1.0, 0.25
OUT_W = 560
# From the tee (nobody lets go behind it) to this long after the path's last
# sample, the rock carried on at its last speed, so a hand still on at hog
# +1.5 m can still be seen coming off.
FROM_YP = 0.0
AFTER_PATH_S = 1.2
# An end camera's frames stop at the first whose rock's ice point is this far
# (metres at the rock) below the picture's bottom edge: the handle's top, and a
# hand on it, are out of the picture too by then, and every later frame is the
# crop's grey border.
EDGE_M = 0.25
# The page opens an unmarked rock at its first frame this far past the tee.
# Some throwers let go in the house: on B 11/18 (marked 11/23) Bauman's front
# end let go 1.05-2.6 m past the tee on 12 rocks, so the page opens just past
# the tee, before any release, and the point comes from the path, not from a
# model, so it does not anchor the mark. A marked rock opens at its mark.
OPEN_YP = 0.5
# An "off" on a rock's first frame or behind the tee is refused, by the page
# and by `scripts/release/marks_from_session.py`: nobody lets go behind the
# tee, and the release read's crops start only 0.5 m behind it (FROM_M).
MIN_OFF_YP = 0.0
# A mark saves and opens the next rock at once, so the mark keys wait this long
# after a rock opens, and ignore a held key: a double-tap is not two marks.
SETTLE_MS = 300


def side_view(calibration, name):
    """Camera ``name`` as the run calibrated it, read back by the code the
    pipeline reads it with (`clips.sideviews_from_calibration`), so an end
    camera keeps its own depth (``d_m``, ~16 m on Rochester's against the
    long cameras' ~40) and its ``end_camera`` flag. Without them a Rochester
    crop sat up to 0.16 m off the rock and ~20% off scale."""
    from curling_score.game import clips
    view = clips.sideviews_from_calibration(calibration).get(name)
    if view is None or not view.has_lateral:
        raise LookupError(f"the timeline's calibration has no {name} camera that can place "
                          "the rock across the sheet")
    return view


def rock_at(dl, o):
    """(x, yp) of the rock at o seconds from the release: interpolated along the
    path, then carried on at the last half second's velocity past its end."""
    ts = [p[0] for p in dl]
    if o <= ts[-1]:
        import numpy as np
        return (float(np.interp(o, ts, [p[2] for p in dl])),
                TEE_Y - float(np.interp(o, ts, [p[1] for p in dl])))
    tail = [p for p in dl if p[0] >= ts[-1] - 0.5]
    a, b = tail[0], tail[-1]
    dt = max(1e-3, b[0] - a[0])
    vx, vy = (b[2] - a[2]) / dt, -(b[1] - a[1]) / dt
    return b[2] + vx * (o - b[0]), TEE_Y - b[1] + vy * (o - b[0])


def followed(view, dl):
    """The part of the delivery path the crop follows. On an end camera, up to
    its furthest point down the sheet: the picture's bottom edge is just past
    the hog line, and a path that turns back from there has followed something
    else along that edge (4 of B 11/18's 93 rocks) -- a rock does not."""
    if not getattr(view, "end_camera", False):
        return dl
    far = max(range(len(dl)), key=lambda i: TEE_Y - dl[i][1])
    return dl[:far + 1]


def out_of_picture(view, row, ppm) -> bool:
    """An end camera's rock whose ice point is `EDGE_M` past the bottom edge."""
    return getattr(view, "end_camera", False) and row - EDGE_M * ppm > view.rect[3]


def extract(video, tl, end_no, rock_no, dest, tag="", chosen=None, seed=None, run=None):
    """One rock's frames written to ``dest``, and its entry in the session's
    ``index.json``. ``chosen`` ("random", "hard") and ``seed`` say how it got
    into the set, and ``run`` the run its timeline is (`run_of`): the marks
    file's ``source_id``, which `scripts/release/cut.py` finds the timeline by."""
    import cv2
    import numpy as np
    from curling_score.detect import longview

    game = tl["games"][0]
    end = next(e for e in game["ends"] if e["number"] == end_no)
    shot = next(s for s in end["shots"] if s["number"] == rock_no)
    view = side_view(tl["calibration"], CAMERA[end["house"]])
    dl = followed(view, shot["line"]["delivery"])
    t_rel = shot["t_release_s"]
    o0 = next((p[0] for p in dl if TEE_Y - p[1] >= FROM_YP), dl[0][0])
    o1 = dl[-1][0] + AFTER_PATH_S
    frames, times = longview.decode(video, view.rect, t_rel + o0, t_rel + o1, FPS)
    stem = f"{tag}-e{end_no:02d}r{rock_no:02d}" if tag else f"e{end_no:02d}r{rock_no:02d}"
    out = []
    for i, (f, t) in enumerate(zip(frames, times)):
        o = float(t - t_rel)
        x, yp = rock_at(dl, o)
        sc, sr = view.to_image(-x, yp)
        ppm = view.lateral_px_per_m(view.row_for(yp))
        if o > dl[-1][0] and out_of_picture(view, sr, ppm):
            break
        z = OUT_W / (2 * ACROSS_M * ppm)
        h = int(round((UP_M + DOWN_M) * OUT_W / (2 * ACROSS_M)))
        M = np.float32([[z, 0, -(sc - ACROSS_M * ppm) * z], [0, z, -(sr - UP_M * ppm) * z]])
        img = cv2.warpAffine(cv2.cvtColor(f, cv2.COLOR_RGB2BGR), M, (OUT_W, h),
                             flags=cv2.INTER_CUBIC, borderValue=(40, 40, 40))
        name = f"{stem}_{i:03d}.jpg"
        cv2.imwrite(str(dest / name), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        out.append({"file": name, "o": round(o, 4), "yp": round(yp, 3)})
    return {"id": stem, "tag": tag, "video_id": tl.get("source", {}).get("video_id"),
            "run": run, "title": title_of(tl),
            "end": end_no, "rock": rock_no, "color": shot["color"],
            "position": shot.get("position"), "label": shot.get("label"),
            "t_release_s": t_rel, "chosen": chosen, "seed": seed,
            "camera": CAMERA[end["house"]], "end_camera": bool(view.end_camera),
            "frames": out}


def run_of(timeline_path) -> str:
    """The run a timeline file is: its folder for ``out/<run>/timeline.json``,
    else the file's stem."""
    p = Path(timeline_path)
    return p.parent.name if p.name == "timeline.json" else p.stem


def title_of(tl):
    """"Sheet B, Bauman (red) v Ozarowsky (yellow)", as much of it as the
    timeline knows."""
    sheet = (tl.get("source") or {}).get("sheet")
    teams = (tl.get("games") or [{}])[0].get("teams") or {}
    names = [f"{(teams.get(c) or {}).get('name')} ({c})" for c in ("red", "yellow")
             if (teams.get(c) or {}).get("name")]
    parts = ([f"Sheet {sheet}"] if sheet else []) + ([" v ".join(names)] if names else [])
    return ", ".join(parts) or None


def delivered(tl):
    """``(end, rock)`` of every rock of the timeline's first game with a
    delivery path, in throwing order."""
    return [(e["number"], s["number"]) for e in tl["games"][0]["ends"] for s in e["shots"]
            if (s.get("line") or {}).get("delivery")]


def shuffled(rocks, seed):
    """``rocks`` in a random order that ``seed`` fixes: marked in this order,
    any first ``n`` of them are a fair sample of the game."""
    out = list(rocks)
    random.Random(seed).shuffle(out)
    return out


PAGE = """<!doctype html><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Mark the release</title>
<style>
 body{margin:0;background:#15171a;color:#e8e8e8;font:14px system-ui,sans-serif}
 header{padding:10px 16px;border-bottom:1px solid #2c2f35;display:flex;gap:18px;
        align-items:center;flex-wrap:wrap}
 #img{display:block;margin:14px auto;max-width:98vw}
 .k{background:#24272d;border-radius:5px;padding:2px 7px;font-family:ui-monospace}
 #done{color:#4ade80} #mine{color:#93c5fd} #warn{color:#fca5a5}
 button{font:inherit;padding:7px 14px;border-radius:7px;border:1px solid #3a3f47;
        background:#24272d;color:#e8e8e8;cursor:pointer;touch-action:manipulation}
 button.go{background:#2b6cb0;border-color:transparent}
 input[type=range]{width:min(560px,96vw);display:block;margin:0 auto}
 /* A phone: no keyboard, so no key hints; bigger targets, and a tap does not zoom. */
 @media (hover:none),(max-width:700px){
  header{padding:8px 10px;gap:8px 12px;font-size:13px} header .hint{display:none}
  #img{margin:8px auto} button{padding:11px 14px;margin:3px 1px;font-size:15px}
  input[type=range]{height:34px}
 }
</style>
<header>
  <strong id=who></strong>
  <span id=pos></span>
  <span id=mine></span>
  <span id=done></span>
  <span id=warn></span>
  <span class=hint style="margin-left:auto">
    <span class=k>&larr;</span> <span class=k>&rarr;</span> frame &nbsp;
    <span class=k>shift</span> x5 &nbsp; <span class=k>&darr;</span> <span class=k>&uarr;</span> x30
    &nbsp; <span class=k>home</span> <span class=k>end</span> &nbsp;
    <span class=k>enter</span> off here &nbsp;
    <span class=k>h</span> still on at the end &nbsp; <span class=k>s</span> can't tell &nbsp;
    <span class=k>[</span> <span class=k>]</span> rock</span>
</header>
<img id=img>
<input id=bar type=range min=0 value=0 oninput="fi=+this.value;show()">
<div style="text-align:center;padding:12px 0 20px">
  <button onclick="go(-1)">&lsaquo; rock</button>
  <button onclick="step(-5)">&laquo; 5</button>
  <button onclick="step(-1)">&larr;</button>
  <button class=go onclick="settled(mark)">Hand is off here</button>
  <button onclick="step(1)">&rarr;</button>
  <button onclick="step(5)">5 &raquo;</button>
  <button onclick="settled(()=>save('held'))">Still on at the end</button>
  <button onclick="settled(()=>save(null))">Can't tell</button>
  <button onclick="go(1)">rock &rsaquo;</button>
</div>
<p style="max-width:780px;margin:0 auto 40px;color:#9aa0a6">
 The camera facing the thrower, following the rock. Each rock opens __OPEN_YP__ m past
 the tee, before anyone has let go (a rock you marked opens at your mark). Step to the
 <em>first frame the throwing hand is clearly off the handle</em> -- not touching
 it any more -- and mark it. If they let go, take hold again and let go again,
 mark the last let-go. If the hand is still on at the last frame, press
 <span class=k>h</span> (Still on at the end). Nothing the model saw is drawn.</p>
<script>
let D=[],di=0,fi=0,marks={},saving=false,opened=0;
const cache={};
// An unmarked rock opens OPEN_YP past the tee: before every release seen (the
// earliest on B 11/18 ~3.8 m), and found from the path, not from any model.
// Nobody lets go under LOW_YP. A mark saves and opens the next rock at once,
// so mark keys wait SETTLE_MS after a rock opens: a doubled key is not a mark.
const OPEN_YP=__OPEN_YP__, LOW_YP=__LOW_YP__, SETTLE_MS=__SETTLE_MS__;
async function load(){
  D=await (await fetch('index.json')).json();
  marks=await (await fetch('marks.json')).json().catch(()=>({}));
  while(di<D.length-1 && (D[di].id in marks)) di++;
  open_();
}
function start(d){
  const m=marks[d.id];
  if(typeof m==='number'){const i=d.frames.findIndex(f=>f.o===m); if(i>=0) return i;}
  if(m==='held') return d.frames.length-1;
  const i=d.frames.findIndex(f=>f.yp>=OPEN_YP);
  return i<0?0:i;
}
function open_(){
  const d=D[di];
  fi=d?start(d):0;
  opened=Date.now();
  if(d) d.frames.forEach(f=>{if(!cache[f.file]){const i=new Image();i.src=f.file;cache[f.file]=i;}});
  show();
}
function show(){
  const d=D[di];
  document.getElementById('warn').textContent='';
  if(fi>=d.frames.length) fi=d.frames.length-1;
  document.getElementById('img').src=d.frames[fi].file;
  const bar=document.getElementById('bar'); bar.max=d.frames.length-1; bar.value=fi;
  document.getElementById('who').textContent=(d.tag?d.tag+' · ':'')+
    'end '+d.end+', rock '+d.rock+' · '+d.color+' '+(d.position||'');
  document.getElementById('pos').textContent=
    'rock '+(di+1)+' of '+D.length+'  ·  frame '+(fi+1)+'/'+d.frames.length;
  const m=marks[d.id];
  document.getElementById('mine').textContent= d.id in marks
    ? (m===null?'yours: can\\'t tell':m==='held'?'yours: still on at the end'
       :'yours: frame '+(d.frames.findIndex(f=>f.o===m)+1)) : '';
  const v=Object.values(marks);
  document.getElementById('done').textContent=v.length+' of '+D.length+' done';
}
function step(n){fi=Math.max(0,Math.min(D[di].frames.length-1,fi+n));show();}
function go(n){di=Math.max(0,Math.min(D.length-1,di+n));open_();}
async function save(v){
  if(saving) return;      // one save at a time: a second would mark the next rock
  saving=true;
  try{
    marks[D[di].id]=v;
    const r=await fetch('save',{method:'POST',headers:{'Content-Type':'application/json'},
                                body:JSON.stringify(marks)});
    if(!r.ok){alert('Not saved: '+r.status+' '+r.statusText);return;}
    if(di<D.length-1) go(1); else show();
  }finally{saving=false;}
}
// A mark from a button waits out the same settle as a key: a doubled tap on a
// phone saves once, and does not mark the next rock where it opens.
function settled(f){ if(!saving && Date.now()-opened>=SETTLE_MS) f(); }
function mark(){
  const f=D[di].frames[fi];
  if(fi===0||f.yp<LOW_YP){
    document.getElementById('warn').textContent='Not saved: frame '+(fi+1)+' is '+
      f.yp.toFixed(1)+' m past the tee, where nobody lets go';
    return;
  }
  save(f.o);
}
addEventListener('keydown',e=>{
  if(e.metaKey||e.ctrlKey||e.altKey||!D[di]) return;   // the browser's own: cmd-s is no mark
  const n=D[di].frames.length;
  if(e.key==='ArrowLeft')step(e.shiftKey?-5:-1);
  else if(e.key==='ArrowRight')step(e.shiftKey?5:1);
  else if(e.key==='ArrowUp')step(30); else if(e.key==='ArrowDown')step(-30);
  else if(e.key==='Home')step(-n); else if(e.key==='End')step(n);
  else if(e.key==='Enter'||e.key==='h'||e.key==='s'){
    if(!e.repeat && !saving && Date.now()-opened>=SETTLE_MS)
      e.key==='Enter'?mark():save(e.key==='h'?'held':null);
  }
  else if(e.key==='[')go(-1); else if(e.key===']')go(1); else return;
  e.preventDefault();});
load();
</script>""".replace("__OPEN_YP__", repr(OPEN_YP)).replace(
    "__LOW_YP__", repr(MIN_OFF_YP)).replace("__SETTLE_MS__", str(SETTLE_MS))


def _is_mark(v) -> bool:
    """A frame's time from the release, "held", or null for can't tell."""
    if v is None or v == "held":
        return True
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _write_marks(root: Path, marks: dict) -> None:
    """``marks.json`` replaced whole, never left half written, with the file
    it replaces kept as ``marks.json.bak``: the page posts every mark it holds,
    so a tab opened before the last save would otherwise undo it unrecoverably."""
    path = root / "marks.json"
    fd, tmp = tempfile.mkstemp(dir=root, prefix=".marks.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(marks, fh, indent=1)
            fh.flush()
            os.fsync(fh.fileno())
        if path.exists():
            shutil.copyfile(path, root / "marks.json.bak")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def make_server(root: Path, host: str, port: int) -> ThreadingHTTPServer:
    """The marking page's server, not yet serving; ``port`` 0 picks a free one."""
    saving = threading.Lock()   # a backup is of the file its own save replaces

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            name = self.path.lstrip("/") or "index.html"
            if name == "index.html":
                body, ctype = PAGE.encode(), "text/html"
            else:
                p = root / name
                if "/" in name or not p.is_file():
                    self.send_error(404)
                    return
                body = p.read_bytes()
                ctype = "application/json" if name.endswith(".json") else "image/jpeg"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store" if name.endswith(".json") else "max-age=3600")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            # Served on a port anyone on the network can reach, to a browser
            # with other sites open: a page elsewhere can POST text/plain here
            # without the browser asking first, so only this page's own JSON,
            # from this page's own origin, is taken.
            if self.path != "/save":
                self.send_error(404)
                return
            origin = self.headers.get("Origin")
            if origin is not None and origin != f"http://{self.headers.get('Host')}":
                self.send_error(403, "not from this page")
                return
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != "application/json":
                self.send_error(415, "a save is application/json")
                return
            try:
                n = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self.send_error(411)
                return
            if n > MAX_SAVE_BYTES:
                self.send_error(413, f"a save is at most {MAX_SAVE_BYTES} bytes")
                return
            try:
                marks = json.loads(self.rfile.read(max(n, 0)))
                ids = {d["id"] for d in json.loads((root / "index.json").read_text())}
            except (ValueError, OSError, KeyError, TypeError):
                self.send_error(400, "not marks")
                return
            if not (isinstance(marks, dict) and set(marks) <= ids
                    and all(_is_mark(v) for v in marks.values())):
                self.send_error(400, "not marks: rock ids to a time, \"held\" or null")
                return
            with saving:
                _write_marks(root, marks)
            self.send_response(204)
            self.end_headers()

    return ThreadingHTTPServer((host, port), H)


def serve(root: Path, host: str, port: int):
    srv = make_server(root, host, port)
    print(f"\n  open  http://{host}:{srv.server_address[1]}/   ({root})\n", flush=True)
    srv.serve_forever()


def rocks_to_extract(args, tl):
    """``(rocks, chosen, seed)``: ``--rocks`` in its own order, or with
    ``--all`` every rock with a delivery path, shuffled by ``--seed``."""
    if args.all:
        if args.rocks:
            raise SystemExit("--all or --rocks, not both")
        if args.seed is None:
            raise SystemExit("--all needs --seed, so the order can be made again")
        return shuffled(delivered(tl), args.seed), args.chosen or "random", args.seed
    if not args.rocks:
        raise SystemExit("--rocks END:ROCK,... or --all --seed N")
    rocks = [tuple(int(v) for v in p.split(":")) for p in args.rocks.split(",") if p]
    return rocks, args.chosen, args.seed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--timeline")
    ap.add_argument("--video")
    ap.add_argument("--rocks", help="END:ROCK,END:ROCK,... in the order to mark them")
    ap.add_argument("--all", action="store_true",
                    help="every rock of the game with a delivery path, in an order --seed fixes "
                         "(chosen \"random\")")
    ap.add_argument("--seed", type=int,
                    help="the shuffle's seed for --all, recorded with each rock")
    ap.add_argument("--chosen", choices=("random", "hard"),
                    help="how these rocks got into the set, recorded with each; --all is random")
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8790)
    ap.add_argument("--prepared", action="store_true", help="skip extraction")
    ap.add_argument("--extract-only", action="store_true",
                    help="write the frames and exit without serving")
    ap.add_argument("--tag", default="",
                    help="a short name for this game, prefixed to every rock id, so several games "
                         "can share one session (with --append)")
    ap.add_argument("--append", action="store_true",
                    help="add these rocks to the session's index rather than replacing it")
    args = ap.parse_args(argv)

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    if not args.prepared:
        tl = json.loads(Path(args.timeline).read_text())
        rocks, chosen, seed = rocks_to_extract(args, tl)
        run = run_of(args.timeline)
        index = json.loads((root / "index.json").read_text()) \
            if args.append and (root / "index.json").exists() else []
        for n, (e, r) in enumerate(rocks):
            print(f"  extracting {n + 1}/{len(rocks)}: end {e} rock {r}", flush=True)
            got = extract(args.video, tl, e, r, root, args.tag, chosen=chosen, seed=seed, run=run)
            index = [d for d in index if d["id"] != got["id"]] + [got]
        (root / "index.json").write_text(json.dumps(index, indent=1))
        if not (root / "marks.json").exists():
            (root / "marks.json").write_text("{}")
    if args.extract_only:
        print(f"  extracted to {root}; serve it with --prepared")
        return
    serve(root, args.host, args.port)


if __name__ == "__main__":
    main()
