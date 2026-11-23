#!/usr/bin/env python
"""One game's marks from a ``scripts/mark_release.py`` session, as a
``datasets/releasemarks`` file that ``cut.py`` reads.

    python scripts/release/marks_from_session.py out/release-marks/b1118 \\
        --out datasets/releasemarks/rcc-b-1118-v3.json

The session's ``index.json`` has each rock as it was extracted (its frames'
``o`` and ``yp``, how it was chosen, the run its timeline is) and
``marks.json`` the person's mark for each: a frame's ``o``, "held", or null
for can't tell. A rock is written as the hand-marked files are:

- ``mark`` "off", with ``o`` (the marked frame's seconds from the shot's
  ``t_release_s``), ``frame`` (its index in the rock's frames, from 0, as the
  JPEG names number them; the page shows it from 1), ``yp`` (the rock's metres
  past the throwing tee at that frame) and ``yp_prev`` (at the frame before:
  the hand came off between the two). An "off" on the rock's first frame, or
  under ``MIN_OFF_YP`` past the tee, is refused: nobody lets go there;
- ``mark`` "held", still on at the last frame;
- ``mark`` null, can't tell.

A rock not marked yet is left out, and counted. ``source_id`` is the run the
timeline came from (``out/<run>/timeline.json``), which ``cut.py --timelines``
finds the timeline by; ``tag`` names the game in ``train.py``'s folds;
``seed`` is the shuffle's, from the rocks chosen "random" (a rock added by
hand, ``--chosen hard``, has none). A session holding several games
(``--append``) is written one game at a time, picked by ``--tag``.
"""

import argparse
import datetime
import json
import sys
from pathlib import Path

DEFINITION = ("the first frame the throwing hand is clearly off the handle "
              "(last let-go after a re-grip)")
FPS = 30
# A mark is the page's copy of a frame's o; anything further from every frame
# than this is not one of this rock's frames.
SAME_O = 1e-6
# Nobody lets go behind the tee (the earliest on B 11/18 was 1.05 m past it,
# Bauman's front end): an "off" there, or on a rock's first frame, is a slip,
# as `mark_release.py`'s page refuses it.
MIN_OFF_YP = 0.0


def frame_of(frames, o) -> int:
    """The index of the frame whose ``o`` the mark is."""
    best = min(range(len(frames)), key=lambda i: abs(frames[i]["o"] - o))
    if abs(frames[best]["o"] - o) > SAME_O:
        raise ValueError(f"mark {o} is none of the rock's frames "
                         f"(nearest {frames[best]['o']} at frame {best})")
    return best


def rock_row(entry, mark) -> dict:
    """One rock as the marks files have it."""
    row = {k: entry.get(k) for k in ("id", "end", "rock", "color", "position", "label",
                                     "t_release_s", "chosen")}
    if mark is None:
        return {**row, "mark": None}
    if mark == "held":
        return {**row, "mark": "held"}
    if isinstance(mark, bool) or not isinstance(mark, (int, float)):
        raise ValueError(f"{entry['id']}: mark {mark!r} is not a frame's time, \"held\" or null")
    frames = entry["frames"]
    i = frame_of(frames, float(mark))
    if i == 0 or frames[i]["yp"] < MIN_OFF_YP:
        raise ValueError(f"{entry['id']}: off at frame {i + 1}, {frames[i]['yp']} m past the "
                         f"tee, where nobody lets go (a doubled key?); mark it again in the page")
    return {**row, "mark": "off", "o": frames[i]["o"], "frame": i, "yp": frames[i]["yp"],
            "yp_prev": frames[i - 1]["yp"] if i > 0 else None}


def one_of(rocks, key, given=None, flag=None):
    """The one value of ``key`` the rocks share, or ``given`` when one is;
    ``flag`` is the option that gives one, where there is one."""
    if given is not None:
        return given
    values = {r.get(key) for r in rocks}
    if len(values) != 1:
        fix = (f"say which with {flag}" if flag
               else "one game's rocks should share one; extract another game under its own --tag")
        raise SystemExit(f"the rocks have {len(values)} values of {key}: "
                         f"{sorted(map(str, values))}; {fix}")
    return values.pop()


def seed_of(rocks):
    """The shuffle's seed: the rocks chosen "random" share it. A rock added
    by hand (``--chosen hard``, `mark_release.py --append`) has none, and
    a session of those alone has no seed."""
    shuffled = [r for r in rocks if r.get("chosen") == "random"]
    return one_of(shuffled, "seed") if shuffled else None


def convert(index, marks, *, tag=None, source_id=None, title=None, marked=None):
    """``(document, unmarked)``: the marks file for one game of a session,
    and how many of its rocks have no mark yet."""
    tags = sorted({d.get("tag") or "" for d in index})
    if tag is None:
        if len(tags) != 1:
            raise SystemExit(f"the session holds games {tags}; pick one with --tag")
        tag = tags[0]
    rocks = [d for d in index if (d.get("tag") or "") == tag]
    if not rocks:
        raise SystemExit(f"no rocks tagged {tag!r}; the session has {tags}")
    unknown = set(marks) - {d["id"] for d in index}
    if unknown:
        raise SystemExit(f"marks for rocks the session does not have: {sorted(unknown)}")
    rows = [rock_row(d, marks[d["id"]]) for d in rocks if d["id"] in marks]
    doc = {"source_id": one_of(rocks, "run", source_id, "--source-id"),
           "video_id": one_of(rocks, "video_id"),
           "game": 0,
           "title": one_of(rocks, "title", title, "--title"),
           "marked": marked,
           "fps": FPS,
           "seed": seed_of(rocks),
           "tag": tag or None,
           "definition": DEFINITION,
           "rocks": sorted(rows, key=lambda r: (r["end"], r["rock"]))}
    if doc["source_id"] is None:
        raise SystemExit("the session does not say which run its timeline is; give --source-id")
    return doc, len(rocks) - len(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("session", help="a mark_release.py --out folder: index.json and marks.json")
    ap.add_argument("--out", required=True, help="the marks file to write")
    ap.add_argument("--tag", help="the game to write, when the session holds several")
    ap.add_argument("--source-id", help="the run its timeline is, if the session does not say")
    ap.add_argument("--title", help="the game, if the session's own title will not do")
    ap.add_argument("--marked", help="YYYY-MM-DD; default the day marks.json was last saved")
    a = ap.parse_args(argv)

    session = Path(a.session)
    index = json.loads((session / "index.json").read_text())
    marks_path = session / "marks.json"
    marks = json.loads(marks_path.read_text())
    marked = a.marked or datetime.date.fromtimestamp(marks_path.stat().st_mtime).isoformat()
    try:
        doc, unmarked = convert(index, marks, tag=a.tag, source_id=a.source_id, title=a.title,
                                marked=marked)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + "\n")
    counts = {k: sum(r["mark"] == k for r in doc["rocks"]) for k in ("off", "held", None)}
    print(f"{doc['tag']}: {len(doc['rocks'])} rocks ({counts['off']} off, {counts['held']} held, "
          f"{counts[None]} can't tell), {unmarked} not marked yet -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
