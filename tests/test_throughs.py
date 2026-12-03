"""Rocks thrown through the house after an end's last stone stopped
(`analyze.tail_until`, `analyze.counted_on_into_the_gap`)."""

from types import SimpleNamespace as NS

import pytest

from curling_score import analyze


def _end(n, start, stop):
    return NS(number=n, start_s=start, end_s=stop)


def _seen(*pairs):
    return [(c, NS(t_ref=t)) for c, t in pairs]


def _turn(n, t0=100.0, gap=60.0, first="red"):
    other = {"red": "yellow", "yellow": "red"}
    c, out = first, []
    for i in range(n):
        out.append((c, t0 + i * gap))
        c = other[c]
    return out


def test_tail_runs_to_the_next_end():
    e3, e4 = _end(3, 1874.7, 2574.7), _end(4, 2664.7, 3254.7)
    game = NS(ends=[e3, e4])
    assert analyze.tail_until(game, e3) == 2664.7
    assert analyze.tail_until(game, e4) is None


def test_tail_none_when_next_end_overlaps():
    e1, e2 = _end(1, 0, 900), _end(2, 880, 1700)
    assert analyze.tail_until(NS(ends=[e1, e2]), e1) is None


def test_count_on_adds_a_hammer_throwaway():
    full = _turn(16)
    close = full[14][1] + 10           # the end closed after rock 15 stopped
    assert analyze.counted_on_into_the_gap(_seen(*full[:15]), _seen(*full), close, 16)


def test_count_on_adds_three_after_the_close():
    full = _turn(16)
    close = full[12][1] + 10
    assert analyze.counted_on_into_the_gap(_seen(*full[:13]), _seen(*full), close, 16)


def test_count_on_refused_out_of_turn():
    full = _turn(15) + [("red", 2000.0)]   # two reds in a row at the tail
    close = full[14][1] + 10
    assert not analyze.counted_on_into_the_gap(_seen(*full[:15]), _seen(*full), close, 16)


def test_count_on_refused_when_it_rewrites_the_end():
    full = _turn(16)
    close = full[14][1] + 10
    first = _turn(15, first="yellow")        # the first count read other colours
    assert not analyze.counted_on_into_the_gap(_seen(*first), _seen(*full), close, 16)


def test_fill_end_views_refits_only_the_missing_camera(monkeypatch):
    from curling_score.game import hogtime

    houses = {"top": ("left", None), "bottom": ("right", None)}
    club = NS(end_cameras=houses)
    names = {hogtime.CAMERA_FOR[h] for h in houses}
    first = {hogtime.CAMERA_FOR["top"]: "left-fit"}
    tries = []

    def fake_end_views(frames, panels, club_, progress):
        tries.append(frames)
        return ({n: f"refit-{n}" for n in names} if len(tries) == 2
                else {hogtime.CAMERA_FOR["top"]: "other-left"})

    monkeypatch.setattr(analyze, "_end_views", fake_end_views)
    got = analyze.fill_end_views("v", 4000.0, None, club, first, progress=lambda *_: None,
                                 sample=lambda p, a, b: [a, b])
    assert got[hogtime.CAMERA_FOR["top"]] == "left-fit"           # kept as fitted
    assert got[hogtime.CAMERA_FOR["bottom"]] == f"refit-{hogtime.CAMERA_FOR['bottom']}"
    assert len(tries) == 2                                         # stopped once whole


def test_fill_end_views_leaves_a_whole_set_alone(monkeypatch):
    from curling_score.game import hogtime

    club = NS(end_cameras={"top": ("left", None), "bottom": ("right", None)})
    whole = {hogtime.CAMERA_FOR["top"]: 1, hogtime.CAMERA_FOR["bottom"]: 2}
    monkeypatch.setattr(analyze, "_end_views", lambda *a: pytest.fail("refitted"))
    assert analyze.fill_end_views("v", 4000.0, None, club, whole) is whole


# A rock thrown after its end closed, while the house is being cleared.

def test_thrown_while_clearing_by_its_release():
    from curling_score.game import shots

    rel = NS(t=3417.0)
    dv = NS(t_enter=3422.0, release=rel)
    assert shots.thrown_while_clearing(dv, 3325.0)
    assert not shots.thrown_while_clearing(dv, 3500.0)
    assert not shots.thrown_while_clearing(dv, None)
    # No release seen: its entry stands in.
    assert shots.thrown_while_clearing(NS(t_enter=3400.0, release=None), 3325.0)


def _long(color, y):
    return {"color": color, "x": 0.4, "y": y, "source": "long"}


def test_a_guard_swept_away_during_the_clearing_is_no_hit():
    from curling_score.game import longguards

    guard = _long("red", 2.66)
    shots = [
        {"number": 15, "shot_type": "unknown", "t_rest_s": 3360.0, "t_release_s": 3354.6,
         "stones": [guard]},
        {"number": 16, "shot_type": "unknown", "t_rest_s": 3428.0, "t_release_s": 3417.0,
         "stones": []},
    ]
    assert longguards.struck_out_front(shots, closed_s=3325.0) == 0
    assert shots[1]["shot_type"] == "unknown"
    # Before the close the same disappearance is a hit, as it always was.
    assert longguards.struck_out_front(shots, closed_s=None) == 1


def test_add_carries_the_guards_past_the_close_unread():
    from curling_score.game import longguards

    reads = []

    def read(t):
        reads.append(t)
        return []

    end = {"shots": [
        {"number": 15, "shot_type": "unknown", "t_rest_s": 3360.0, "t_release_s": 3354.6,
         "stones": [_long("red", 2.66)]},
        {"number": 16, "shot_type": "unknown", "t_rest_s": 3428.0, "t_release_s": 3417.0,
         "stones": []},
    ], "final_stones": []}
    longguards.add(end, view=None, read_stones=read, from_m=1.7, closed_s=3300.0)
    assert reads == []                                  # neither rock is read
    assert end["shots"][1]["shot_type"] == "unknown"
