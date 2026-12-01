"""``scripts/mark_release.py`` is loaded by path, as ``test_mark_hog.py`` loads
its sibling. What it shows a person is what every mark in
``datasets/releasemarks`` was made through: the crop follows the rock, and past
the end of the delivery path it follows a guess, which these pin down.
"""

import http.client
import importlib.util
import json
import threading
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "mark_release", Path(__file__).resolve().parents[1] / "scripts" / "mark_release.py")
mark_release = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mark_release)

TEE_Y = mark_release.TEE_Y


def path(speed=2.0, x_per_s=0.05, until=3.0, step=0.1):
    """[t, y, x] like ``line.delivery``: y house metres from the far tee."""
    n = int(round(until / step))
    return [[i * step, TEE_Y - speed * i * step, x_per_s * i * step] for i in range(n + 1)]


class TestTheCropFollowsTheRock:
    def test_on_the_path_it_interpolates(self):
        x, yp = mark_release.rock_at(path(), 1.05)
        assert yp == pytest.approx(2.1)
        assert x == pytest.approx(0.0525)

    def test_past_the_path_it_carries_on_at_the_last_speed(self):
        # A hand still on at hog +1.5 m has to stay in the crop for the
        # second after, or "still on at the end" could not be told from lost.
        x, yp = mark_release.rock_at(path(), 3.0 + 1.2)
        assert yp == pytest.approx(2.0 * 4.2)
        assert x == pytest.approx(0.05 * 4.2)


# The save: a real server on a free port, in a thread. Anyone who can reach
# the port could write marks.json, and so could a page on another site open
# in the marker's own browser.

IDS = ["e01r01", "e01r02"]
BEFORE = {"e01r01": 0.5}


@pytest.fixture
def served(tmp_path):
    (tmp_path / "index.json").write_text(json.dumps([{"id": i, "frames": []} for i in IDS]))
    (tmp_path / "marks.json").write_text(json.dumps(BEFORE))
    srv = mark_release.make_server(tmp_path, "127.0.0.1", 0)
    # A short poll, or each shutdown waits out half a second.
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02},
                              daemon=True)
    thread.start()
    yield srv, tmp_path
    srv.shutdown()
    srv.server_close()
    thread.join(5)


def own_origin(srv):
    host, port = srv.server_address[:2]
    return f"http://{host}:{port}"


def post(srv, body, headers=None, path="/save"):
    """The status a POST of ``body`` gets."""
    host, port = srv.server_address[:2]
    conn = http.client.HTTPConnection(host, port, timeout=5)
    try:
        conn.request("POST", path, body=body,
                     headers={"Content-Type": "application/json"} if headers is None else headers)
        resp = conn.getresponse()
        resp.read()
        return resp.status
    finally:
        conn.close()


def marks(root):
    return json.loads((root / "marks.json").read_text())


class TestTheSave:
    def test_the_page_s_save_is_written_and_the_last_file_kept(self, served):
        srv, root = served
        new = {"e01r01": 0.5, "e01r02": "held"}
        status = post(srv, json.dumps(new), {"Content-Type": "application/json",
                                             "Origin": own_origin(srv)})
        assert status == 204
        assert marks(root) == new
        assert json.loads((root / "marks.json.bak").read_text()) == BEFORE
        # Written through a temporary file, which is gone.
        assert sorted(p.name for p in root.iterdir()) == [
            "index.json", "marks.json", "marks.json.bak"]

    def test_a_save_with_no_origin_is_written(self, served):
        # curl, or a script: no page sent it, so no other site's page did.
        srv, root = served
        assert post(srv, json.dumps({"e01r02": None})) == 204
        assert marks(root) == {"e01r02": None}

    def test_a_charset_on_the_type_is_fine(self, served):
        srv, root = served
        assert post(srv, "{}", {"Content-Type": "application/json; charset=utf-8"}) == 204
        assert marks(root) == {}

    def test_a_text_plain_post_is_refused(self, served):
        # What a page on another site can send without the browser asking first.
        srv, root = served
        assert post(srv, json.dumps({"e01r01": None}), {"Content-Type": "text/plain"}) == 415
        assert post(srv, json.dumps({"e01r01": None}), {}) == 415
        assert marks(root) == BEFORE

    def test_another_origin_is_refused(self, served):
        srv, root = served
        for origin in ("http://elsewhere.example", "null", own_origin(srv) + "0"):
            assert post(srv, "{}", {"Content-Type": "application/json", "Origin": origin}) == 403
        assert post(srv, "{}", {"Content-Type": "text/plain",
                                "Origin": "http://elsewhere.example"}) == 403
        assert marks(root) == BEFORE and not (root / "marks.json.bak").exists()

    def test_a_body_over_a_megabyte_is_refused_unread(self, served):
        srv, root = served
        host, port = srv.server_address[:2]
        conn = http.client.HTTPConnection(host, port, timeout=5)
        try:
            conn.putrequest("POST", "/save")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(mark_release.MAX_SAVE_BYTES + 1))
            conn.endheaders()
            assert conn.getresponse().status == 413
        finally:
            conn.close()
        assert marks(root) == BEFORE

    @pytest.mark.parametrize("body", ["not json", "[]", '"held"', '{"e09r09": 0.5}',
                                      '{"e01r01": "off"}', '{"e01r01": true}',
                                      '{"e01r01": [0.5]}', '{"e01r01": NaN}',
                                      '{"e01r01": Infinity}'])
    def test_a_body_that_is_not_marks_is_refused(self, served, body):
        srv, root = served
        assert post(srv, body) == 400
        assert marks(root) == BEFORE

    def test_only_save_takes_a_post(self, served):
        srv, root = served
        assert post(srv, "{}", path="/marks.json") == 404
        assert marks(root) == BEFORE

    def test_the_page_sends_json_and_says_when_a_save_failed(self):
        assert "headers:{'Content-Type':'application/json'}" in mark_release.PAGE
        assert "if(!r.ok)" in mark_release.PAGE


# Rochester's end cameras (B 11/18, rcc-b-1118-v3): each looks back at its own
# house from just past its hog line, so the one facing the thrower is ~16 m
# from the throwing tee, not ~40, and its picture stops just past the hog line.
END_CAM = {"rect": [6, 6, 950, 838], "tee_row": 409.26, "hog_row": 747.71, "d_m": 16.6985,
           "end_camera": True, "centre_col": 458.53, "lat_px_per_m_at_tee": 148.311,
           "centre_line": [467.202, -0.021179]}
# 10/20 Tuesday sheet 2's left view: one of Granite's long cameras.
LONG_CAM = {"rect": [0, 0, 810, 1080], "tee_row": 360.8, "hog_row": 433.0,
            "centre_col": 399.21, "lat_px_per_m_at_tee": 117.425,
            "centre_line": [394.038, 0.007471]}


class TestTheCamera:
    def test_an_end_camera_keeps_its_depth_and_its_kind(self):
        view = mark_release.side_view({"left": END_CAM}, "left")
        assert view.end_camera and view.d_m == pytest.approx(16.6985)
        assert view.rect == (6, 6, 950, 838)

    def test_it_is_the_view_the_pipeline_reads(self):
        from curling_score.game import clips
        for cal in (END_CAM, LONG_CAM):
            assert mark_release.side_view({"left": cal}, "left") == \
                clips.sideviews_from_calibration({"left": cal})["left"]

    def test_the_rock_is_placed_by_the_end_camera_s_own_depth(self):
        # Without d_m the view took the long cameras' ~40 m, and at 4 m past
        # the tee put the rock ~29 rows off.
        view = mark_release.side_view({"left": END_CAM}, "left")
        _col, row = view.to_image(0.0, 4.0)
        assert row == pytest.approx(view.row_for(4.0))
        from curling_score.geometry.sideview import CAMERA_TO_FAR_TEE_M
        import dataclasses
        far = dataclasses.replace(view, d_m=CAMERA_TO_FAR_TEE_M)
        assert abs(far.row_for(4.0) - row) > 20

    def test_a_camera_that_cannot_place_the_rock_is_refused(self):
        no_lateral = {k: v for k, v in END_CAM.items() if k != "lat_px_per_m_at_tee"}
        with pytest.raises(LookupError):
            mark_release.side_view({"left": no_lateral}, "left")
        with pytest.raises(LookupError):
            mark_release.side_view({"left": END_CAM}, "right")

    def test_the_camera_facing_the_thrower_is_the_pipelines(self):
        from curling_score.game import hogtime
        other = {"top": "bottom", "bottom": "top"}
        assert mark_release.CAMERA == {h: hogtime.CAMERA_FOR[other[h]] for h in ("top", "bottom")}


class TestTheEndCameraFrames:
    def test_a_long_camera_follows_the_whole_path(self):
        view = mark_release.side_view({"left": LONG_CAM}, "left")
        dl = path(until=3.0) + [[3.1, TEE_Y - 5.0, 0.15]]
        assert mark_release.followed(view, dl) == dl

    def test_an_end_camera_follows_the_path_to_its_furthest_point(self):
        # 4 of B 11/18's 93 paths turn back from the picture's bottom edge.
        view = mark_release.side_view({"left": END_CAM}, "left")
        dl = path(until=3.0)
        back = dl + [[3.1, TEE_Y - 5.9, 0.15], [3.2, TEE_Y - 5.5, 0.15]]
        assert mark_release.followed(view, back) == dl
        assert mark_release.followed(view, dl) == dl

    def test_only_an_end_camera_s_rock_leaves_the_picture(self):
        end = mark_release.side_view({"left": END_CAM}, "left")
        long = mark_release.side_view({"left": LONG_CAM}, "left")
        ppm = 300.0
        edge = 838 + mark_release.EDGE_M * ppm
        assert not mark_release.out_of_picture(end, edge - 1, ppm)
        assert mark_release.out_of_picture(end, edge + 1, ppm)
        assert not mark_release.out_of_picture(long, 5000, ppm)


def one_game_timeline(cal, house="bottom"):
    """Two ends, a rock without a delivery path among them."""
    def shot(n, color, delivered=True):
        return {"number": n, "color": color, "position": "lead", "label": f"rock {n}",
                "t_release_s": 100.0 + 30 * n,
                "line": {"delivery": path(speed=2.5, until=3.0)} if delivered else {}}
    return {"source": {"video_id": "vid", "sheet": "B"},
            "calibration": {"left": cal, "right": cal},
            "games": [{"teams": {"red": {"name": "Bauman"}, "yellow": {"name": "Ozarowsky"}},
                       "ends": [{"number": 1, "house": house,
                                 "shots": [shot(1, "red"), shot(2, "yellow", False)]},
                                {"number": 2, "house": house,
                                 "shots": [shot(1, "yellow"), shot(2, "red")]}]}]}


class TestChoosingRocks:
    def test_every_rock_with_a_delivery_path(self):
        assert mark_release.delivered(one_game_timeline(END_CAM)) == [(1, 1), (2, 1), (2, 2)]

    def test_the_seed_fixes_the_order(self):
        rocks = [(e, r) for e in range(1, 7) for r in range(1, 17)]
        a = mark_release.shuffled(rocks, 20261122)
        assert a == mark_release.shuffled(rocks, 20261122)
        assert sorted(a) == rocks and a != rocks
        assert a != mark_release.shuffled(rocks, 20261123)

    def args(self, **kw):
        import argparse
        base = dict(all=False, rocks=None, seed=None, chosen=None)
        return argparse.Namespace(**{**base, **kw})

    def test_all_is_random_and_seeded(self):
        tl = one_game_timeline(END_CAM)
        rocks, chosen, seed = mark_release.rocks_to_extract(self.args(all=True, seed=7), tl)
        assert sorted(rocks) == [(1, 1), (2, 1), (2, 2)] and chosen == "random" and seed == 7

    def test_all_needs_a_seed_and_not_rocks_too(self):
        tl = one_game_timeline(END_CAM)
        with pytest.raises(SystemExit):
            mark_release.rocks_to_extract(self.args(all=True), tl)
        with pytest.raises(SystemExit):
            mark_release.rocks_to_extract(self.args(all=True, seed=1, rocks="1:1"), tl)
        with pytest.raises(SystemExit):
            mark_release.rocks_to_extract(self.args(), tl)

    def test_rocks_keep_their_order_and_say_how_they_were_chosen(self):
        got = mark_release.rocks_to_extract(self.args(rocks="2:2,1:1", chosen="hard"), {})
        assert got == ([(2, 2), (1, 1)], "hard", None)

    def test_the_run_is_the_timeline_s_folder(self):
        assert mark_release.run_of("out/rcc-b-1118-v3/timeline.json") == "rcc-b-1118-v3"
        assert mark_release.run_of("/s/body/tl/s_0hx8wuVKeMmy4evaI.json") == "s_0hx8wuVKeMmy4evaI"

    def test_the_title_names_the_sheet_and_the_teams(self):
        assert mark_release.title_of(one_game_timeline(END_CAM)) == \
            "Sheet B, Bauman (red) v Ozarowsky (yellow)"
        assert mark_release.title_of({"games": [{}]}) is None


def fake_decode(cal):
    """`longview._decode_now`: one blank frame of the view's size per 1/30 s
    from ``t0`` (the same array each time, to spare the memory)."""
    import numpy as np
    _x, _y, w, h = cal["rect"]
    blank = np.zeros((h, w, 3), np.uint8)

    def decode(video, rect, t0, t1, fps, lead):
        n = int((t1 - t0) * fps) + 1
        return [blank] * n, [t0 + i / fps for i in range(n)]
    return decode


class TestExtract:
    def run(self, tmp_path, monkeypatch, cal):
        from curling_score.detect import longview
        monkeypatch.setattr(longview, "_decode_now", fake_decode(cal))
        monkeypatch.setattr(longview, "_lead", lambda video, t0: 0.0)
        tl_dir = tmp_path / "out" / "rcc-b-1118-v3"
        tl_dir.mkdir(parents=True)
        (tl_dir / "timeline.json").write_text(json.dumps(one_game_timeline(cal)))
        session = tmp_path / "session"
        mark_release.main(["--timeline", str(tl_dir / "timeline.json"), "--video", "v.mp4",
                           "--all", "--seed", "5", "--tag", "B1118", "--out", str(session),
                           "--extract-only"])
        return session, json.loads((session / "index.json").read_text())

    def test_every_rock_is_recorded_with_how_it_was_chosen_and_its_run(self, tmp_path, monkeypatch):
        session, index = self.run(tmp_path, monkeypatch, END_CAM)
        assert [d["id"] for d in index] == [
            f"B1118-e{e:02d}r{r:02d}"
            for e, r in mark_release.shuffled([(1, 1), (2, 1), (2, 2)], 5)]
        for d in index:
            assert (d["chosen"], d["seed"], d["run"], d["tag"]) == (
                "random", 5, "rcc-b-1118-v3", "B1118")
            assert d["title"] == "Sheet B, Bauman (red) v Ozarowsky (yellow)"
            assert d["camera"] == "left" and d["end_camera"] is True
            assert all((session / f["file"]).is_file() for f in d["frames"])
        assert json.loads((session / "marks.json").read_text()) == {}

    def test_an_end_camera_s_frames_stop_once_the_rock_has_left_the_picture(self, tmp_path,
                                                                            monkeypatch):
        _s, index = self.run(tmp_path, monkeypatch, END_CAM)
        view = mark_release.side_view({"left": END_CAM}, "left")
        for d in index:
            last = d["frames"][-1]
            # The path ends 7.5 m past the tee, at the picture's bottom edge.
            assert 7.5 < last["yp"] < 9.0
            assert last["o"] < 3.0 + mark_release.AFTER_PATH_S - 0.2
            for f in d["frames"]:
                ppm = view.lateral_px_per_m(view.row_for(f["yp"]))
                assert not mark_release.out_of_picture(view, view.row_for(f["yp"]), ppm)

    def test_a_long_camera_s_frames_run_past_the_path_as_they_did(self, tmp_path, monkeypatch):
        _s, index = self.run(tmp_path, monkeypatch, LONG_CAM)
        for d in index:
            assert d["end_camera"] is False
            assert d["frames"][-1]["o"] == pytest.approx(3.0 + mark_release.AFTER_PATH_S, abs=0.04)


# The page's own script, run in node under a stand-in browser
# (tests/js/mark_release_page.mjs): a mark key saves and opens the next rock
# at once, so a held or doubled key, or one pressed during a save, must not
# mark that rock too -- and a rock opens near where its release is.

PAGE_HARNESS = Path(__file__).resolve().parent / "js" / "mark_release_page.mjs"


def page_rock(rid, n=120):
    # 0.08 m a frame from a metre behind the tee, as B 11/18's rocks go at ~2.4 m/s.
    return {"id": rid, "tag": "B1118", "end": 1, "rock": int(rid[-2:]), "color": "red",
            "position": "lead",
            "frames": [{"file": f"{rid}_{i:03d}.jpg", "o": round(i / 30 - 0.5, 4),
                        "yp": round(0.08 * i - 1.0, 3)} for i in range(n)]}


PAGE_INDEX = [page_rock(f"B1118-e01r{r:02d}") for r in range(1, 5)]


@pytest.fixture(scope="module")
def seen():
    """What each of the harness's cases saw, from one node process."""
    import shutil
    import subprocess
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    script = mark_release.PAGE.split("<script>")[1].split("</script>")[0]
    got = subprocess.run(
        [node, str(PAGE_HARNESS)], capture_output=True, text=True, timeout=60, check=True,
        input=json.dumps({"script": script, "index": PAGE_INDEX,
                          "low_frame": 10, "ok_frame": 13, "mark_frame": 40}))
    return json.loads(got.stdout)


class TestThePageInNode:
    INDEX = PAGE_INDEX

    def frames(self):
        return self.INDEX[0]["frames"]

    def test_a_rock_opens_just_past_the_tee(self, seen):
        first = next(i for i, f in enumerate(self.frames()) if f["yp"] >= mark_release.OPEN_YP)
        assert seen["opens"] == first == 19

    def test_a_held_or_doubled_key_marks_one_rock(self, seen):
        d = seen["doubled"]
        assert d["after"]["di"] == 1
        assert d["saves"] == 1 and d["di"] == 1 and d["held_prevented"]
        assert d["marks"] == {self.INDEX[0]["id"]: self.frames()[60]["o"]}
        # Once the next rock has been open a moment, Enter marks it.
        assert d["later"] == {"saves": 2, "di": 2}

    def test_keys_during_a_save_are_not_marks(self, seen):
        assert seen["in_flight"] == {"saves": 1, "di": 1}

    def test_off_at_the_tee_is_refused_and_says_why(self, seen):
        t = seen["tee"]
        assert t["first"]["saves"] == 0 and t["first"]["di"] == 0
        assert "Not saved" in t["first"]["warn"]
        assert self.frames()[10]["yp"] < mark_release.MIN_OFF_YP <= self.frames()[13]["yp"]
        assert t["low"]["saves"] == 0 and "Not saved" in t["low"]["warn"]
        assert t["cleared"] == ""
        assert t["ok"] == {"saves": 1, "di": 1}

    def test_the_browser_s_own_keys_are_not_marks(self, seen):
        assert seen["modifiers"] == {"saves": 0, "prevented": False}

    def test_a_big_step_and_the_ends(self, seen):
        assert seen["steps"] == {"at": 19, "up": 49, "down": 0, "end": 119, "home": 0}

    def test_a_marked_rock_opens_at_its_mark(self, seen):
        b = seen["back"]
        assert b["opened"] == {"di": 3, "fi": 19}
        assert b["cant"] == {"di": 2, "fi": 19}
        assert b["held"] == {"di": 1, "fi": 119}
        assert b["off"] == {"di": 0, "fi": 40}

    def test_the_page_and_the_converter_refuse_the_same_marks(self):
        spec = importlib.util.spec_from_file_location(
            "marks_from_session",
            Path(__file__).resolve().parents[1] / "scripts/release/marks_from_session.py")
        conv = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(conv)
        assert conv.MIN_OFF_YP == mark_release.MIN_OFF_YP
        assert f"LOW_YP={mark_release.MIN_OFF_YP!r}" in mark_release.PAGE

    def test_the_header_names_the_new_keys(self):
        header = mark_release.PAGE.split("<header>")[1].split("</header>")[0]
        for key in ("&uarr;", "&darr;", "x30", "home", "end"):
            assert key in header


class TestThePageOnAPhone:
    def test_it_is_sized_for_the_phone(self):
        head = mark_release.PAGE.split("<style>")[0]
        assert 'name=viewport content="width=device-width,initial-scale=1"' in head
        assert "touch-action:manipulation" in mark_release.PAGE

    def test_the_key_hints_hide_without_a_keyboard(self):
        assert "@media (hover:none),(max-width:700px)" in mark_release.PAGE
        assert "header .hint{display:none}" in mark_release.PAGE
        header = mark_release.PAGE.split("<header>")[1].split("</header>")[0]
        assert "class=hint" in header

    def test_every_marking_button_waits_out_the_settle(self):
        buttons = mark_release.PAGE.split("<button")[1:]
        marking = [b for b in buttons if "mark()" in b or "save(" in b]
        assert len(marking) == 3
        assert all("settled(" in b for b in marking)
        assert "function settled(f){ if(!saving && Date.now()-opened>=SETTLE_MS) f(); }" \
            in mark_release.PAGE

    def test_five_frame_steps_for_a_thumb(self):
        assert 'onclick="step(-5)"' in mark_release.PAGE and 'onclick="step(5)"' in mark_release.PAGE
