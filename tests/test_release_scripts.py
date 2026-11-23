"""``scripts/release/cut.py`` and ``train.py``, loaded by path as
``test_mark_release.py`` loads its script. The release model is trained on
what these two make, so what they pin is that the crops come out of the
production crop code, the labels follow the hand marks to the frame, and the
trainer scores and saves the model the way the pipeline will load it.
"""
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from curling_score.detect import longview
from curling_score.game import linetime, releasetime

torch = pytest.importorskip("torch")

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "release"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"release_{name}", _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cut = _load("cut")
train = _load("train")
from_session = _load("marks_from_session")

TEE_Y = linetime.TEE_Y

# 10/20 Tuesday sheet 2's left view, as the timeline's calibration records it.
LEFT = {"rect": [0, 0, 810, 1080], "tee_row": 360.8, "hog_row": 433.0,
        "centre_col": 399.21, "lat_px_per_m_at_tee": 117.425,
        "centre_line": [394.038, 0.007471]}


class TestLabels:
    def test_off_is_zero_before_the_mark_one_from_it_and_two_frames_either_side_left_out(self):
        o = np.arange(60) / 30
        lab = cut.labels(o, "off", 1.0)
        assert lab.dtype == np.int8
        assert (lab[:28] == 0).all()
        assert (lab[28:33] == -1).all()
        assert (lab[33:] == 1).all()

    def test_a_mark_up_to_a_frame_before_the_true_frame_times(self):
        # mark_release labelled frames t0 + i/30 while the keeper keys the
        # source frame at or after t0, so a mark can sit a fraction of a
        # frame before the frame it names: two frames before it and the
        # frames within two after are left out, no more.
        o = np.arange(60) / 30
        lab = cut.labels(o, "off", 1.0 - 0.4 / 30)
        assert (lab[:28] == 0).all()
        assert (lab[28:32] == -1).all()
        assert (lab[32:] == 1).all()

    def test_held_is_all_on(self):
        lab = cut.labels(np.arange(30) / 30, "held")
        assert lab.dtype == np.int8 and (lab == 0).all() and len(lab) == 30

    def test_cant_tell_has_no_labels(self):
        with pytest.raises(ValueError):
            cut.labels(np.arange(30) / 30, None)


class TestTags:
    def test_a_tagged_file_keeps_its_tag(self):
        assert cut.tag_of({"source_id": "s_0hT4wgp2neSrsEmdi", "tag": "SL1"}) == "SL1"

    def test_the_1020_game_is_T1020_and_others_their_source_ids_start(self):
        assert cut.tag_of({"source_id": "s_1TH0dJNrbHeKLARuj"}) == "T1020"
        assert cut.tag_of({"source_id": "s_0abcdefghij"}) == "s_0abc"


# A throw from a metre behind the throwing tee to 3 m past it in 1.2 s,
# drifting a little to the thrower's right: `[t, y, x]` as line.delivery is.
DELIVERY = [[1.2 * i / 12, TEE_Y - (-1.0 + 4.0 * i / 12), 0.05 + 0.1 * i / 12]
            for i in range(13)]
# Off the 1/30 s grid, so the decode's labels and the source frames differ.
T_REL = 100.01


def timeline():
    """One game, one end played to the bottom house (so thrown from the top,
    the left camera facing the thrower), two rocks on DELIVERY."""
    shots = [{"number": n, "color": c, "position": "lead", "t_release_s": T_REL + 20 * n,
              "line": {"delivery": DELIVERY}} for n, c in ((1, "red"), (2, "yellow"), (3, "red"))]
    return {"calibration": {"left": LEFT},
            "games": [{"ends": [{"number": 1, "house": "bottom", "shots": shots}]}]}


def fake_decode(view):
    """`longview._decode_now` as ffmpeg answers it: the source frames from the
    first at or after ``t0``, labelled ``t0 + i/fps``, each the view's pixels
    with a bright dot at the rock's image point at the frame's true time."""
    def decode(video, rect, t0, t1, fps, lead):
        assert tuple(rect) == tuple(view.rect) and fps == 30.0
        first = math.ceil(t0 * 30 - 1e-6)
        idx = list(range(first, math.ceil(t1 * 30 - 1e-6)))
        _x, _y, w, h = rect
        frames = np.zeros((len(idx), h, w, 3), np.uint8)
        for i, k in enumerate(idx):
            for n in (1, 2, 3):
                at = releasetime.rock_at(DELIVERY, k / 30 - (T_REL + 20 * n))
                if at is not None:
                    col, row = view.to_image(-at[1], TEE_Y - at[0])
                    frames[i, round(row) - 1:round(row) + 2, round(col) - 1:round(col) + 2] = 255
        return frames, [t0 + i / fps for i in range(len(idx))]
    return decode


def frames_on_the_path(t_rel):
    """Source frame times in the cut's window whose rock is on the path and
    no further behind the tee than the crops start."""
    o_from = next(t for t, y, _x in DELIVERY if TEE_Y - y >= releasetime.FROM_M)
    t0, t1 = t_rel + o_from - cut.BEFORE_S, t_rel + DELIVERY[-1][0] + cut.AFTER_S
    out = []
    for k in range(math.ceil(t0 * 30 - 1e-6), math.ceil(t1 * 30 - 1e-6)):
        at = releasetime.rock_at(DELIVERY, k / 30 - t_rel)
        if at is not None and TEE_Y - at[0] >= releasetime.FROM_M:
            out.append(k / 30 - t_rel)
    return np.array(out)


class TestCut:
    @pytest.fixture
    def made(self, tmp_path, monkeypatch):
        from curling_score.game import clips
        view = clips.sideviews_from_calibration({"left": LEFT})["left"]
        monkeypatch.setattr(longview, "_decode_now", fake_decode(view))
        monkeypatch.setattr(longview, "_lead", lambda video, t0: 0.0)
        (tmp_path / "tl").mkdir()
        (tmp_path / "tl" / "s_0testgame1.json").write_text(json.dumps(timeline()))
        rocks = [
            {"id": "e01r01", "end": 1, "rock": 1, "color": "red", "position": "lead",
             "t_release_s": T_REL + 20, "chosen": "random", "mark": "off", "o": 0.6, "yp": 1.0},
            {"id": "e01r02", "end": 1, "rock": 2, "color": "yellow", "position": "lead",
             "t_release_s": T_REL + 40, "chosen": "hard", "mark": "held"},
            {"id": "e01r03", "end": 1, "rock": 3, "color": "red", "position": "lead",
             "t_release_s": T_REL + 60, "chosen": "random", "mark": None},
        ]
        marks = tmp_path / "s_0testgame1.json"
        marks.write_text(json.dumps({"source_id": "s_0testgame1", "video_id": "vid",
                                     "tag": "TG", "rocks": rocks}))
        cut.main([str(marks), "--timelines", str(tmp_path / "tl"),
                  "--videos", str(tmp_path / "videos"), "--out", str(tmp_path / "out")])
        return np.load(tmp_path / "out" / "TG.npz", allow_pickle=False)

    def test_the_npz_has_the_layout(self, made):
        assert set(made.files) == {"crops", "o", "yp", "label", "offs", "meta"}
        n = len(made["crops"])
        assert made["crops"].shape == (n, 107, 160) and made["crops"].dtype == np.uint8
        assert made["o"].shape == made["yp"].shape == (n,)
        assert made["o"].dtype == made["yp"].dtype == np.float32
        assert made["label"].shape == (n,) and made["label"].dtype == np.int8
        meta = json.loads(str(made["meta"]))
        assert [m["id"] for m in meta] == ["e01r01", "e01r02"]          # can't tell left out
        assert len(made["offs"]) == len(meta) + 1 and made["offs"][0] == 0 and made["offs"][-1] == n
        off, held = meta
        assert off["game"] == "TG" and off["color"] == "red" and off["position"] == "lead"
        assert off["mark"] == "off" and off["mark_o"] == pytest.approx(0.6)
        assert off["mark_yp"] == 1.0 and off["t_release_s"] == T_REL + 20
        assert off["delivery"] == DELIVERY
        assert held["mark"] == "held" and held["mark_o"] is None and held["mark_yp"] is None
        assert off["chosen"] == "random" and held["chosen"] == "hard"

    def test_each_rock_says_where_it_came_from_and_the_geometry_it_was_cut_with(self, made):
        for m in json.loads(str(made["meta"])):
            assert (m["source_id"], m["video_id"], m["camera"]) == ("s_0testgame1", "vid", "left")
            crop = m["crop"]
            assert tuple(crop["CROP_PX"]) == releasetime.CROP_PX
            assert (crop["CROP_ACROSS_M"], crop["CROP_UP_M"], crop["CROP_DOWN_M"]) == (
                releasetime.CROP_ACROSS_M, releasetime.CROP_UP_M, releasetime.CROP_DOWN_M)
            assert crop["FROM_M"] == releasetime.FROM_M
            assert tuple(crop["STACK_S"]) == releasetime.STACK_S
            assert crop["MARGIN_S"] == cut.MARGIN_S

    def test_the_trainer_takes_a_fresh_cut(self, made):
        assert cut.STAMPED == train.STAMPED
        train.check_stamp("TG.npz", json.loads(str(made["meta"])))

    def test_one_crop_per_source_frame_whose_rock_is_on_the_read_span(self, made):
        offs = made["offs"]
        for r, t_rel in enumerate((T_REL + 20, T_REL + 40)):
            want = frames_on_the_path(t_rel)
            got = made["o"][offs[r]:offs[r + 1]]
            assert len(got) == len(want)
            assert np.allclose(got, want, atol=1e-5)

    def test_the_crops_are_the_production_crops_centred_on_the_rock(self, made):
        for c in made["crops"]:
            row, col = np.unravel_index(c.argmax(), c.shape)
            assert abs(col - 80) <= 2 and abs(row - 88) <= 2

    def test_labels_follow_the_mark_and_held_is_all_on(self, made):
        offs = made["offs"]
        o_off, lab_off = made["o"][offs[0]:offs[1]], made["label"][offs[0]:offs[1]]
        assert (lab_off == cut.labels(o_off, "off", 0.6)).all()
        assert {0, 1, -1} <= set(lab_off.tolist())
        assert (made["label"][offs[1]:offs[2]] == 0).all()


def test_cut_skips_a_remarks_file_and_does_not_count_it(tmp_path, capsys):
    # datasets/releasemarks/*.json takes in remarks-*.json, which is no game's marks.
    remarks = tmp_path / "remarks-2026-10-21.json"
    remarks.write_text(json.dumps({"marked": "2026-10-21", "rocks": [{"id": "S3k-e02r13"}]}))
    cut.main([str(remarks), "--timelines", str(tmp_path), "--videos", str(tmp_path),
              "--out", str(tmp_path / "out")])
    assert list((tmp_path / "out").iterdir()) == []
    assert capsys.readouterr().out.splitlines()[-1] == "0 games, 0 rocks, 0 frames"


def test_training_stacks_are_the_frames_releasetime_stacks():
    # Training gathers each stack from frame indices rather than holding every
    # stack in memory; they have to be the frames production stacks, gaps and all.
    rng = np.random.default_rng(0)
    o = np.delete(np.arange(40) / 30, [7, 8, 20])
    crops = rng.integers(0, 256, (len(o), 6, 8), dtype=np.uint8)
    rows = train.stack_rows(o)
    assert rows.shape == (len(o), len(releasetime.STACK_S))
    gathered = (crops[rows] / 255.0).astype(np.float32)
    assert np.array_equal(gathered, releasetime.stacks(crops, o))


def synthetic_game(path, game, rng, frames=16, step=8, crop=None):
    """Two short rocks of noise crops, the hand coming off at frame ``step``:
    the first chosen at random, the second "hard". Stamped with today's
    geometry unless ``crop`` says otherwise (the crops are smaller than it
    says, to keep training fast)."""
    crop = cut.crop_stamp() if crop is None else crop
    crops, os_, yps, labs, meta, offs = [], [], [], [], [], [0]
    delivery = [[0.0, TEE_Y + 0.5, 0.0], [frames / 30, TEE_Y - 3.0, 0.0]]
    for r in range(2):
        o = np.arange(frames) / 30
        yp = TEE_Y - np.interp(o, [d[0] for d in delivery], [d[1] for d in delivery])
        crops.append(rng.integers(0, 256, (frames, 16, 24), dtype=np.uint8))
        os_.append(o)
        yps.append(yp)
        labs.append(cut.labels(o, "off", o[step]))
        meta.append({"id": f"{game}-e01r{r + 1:02d}", "game": game, "color": ("red", "yellow")[r],
                     "position": "lead", "chosen": ("random", "hard")[r], "mark": "off",
                     "mark_o": float(o[step]), "mark_yp": float(yp[step]),
                     "t_release_s": 100.0 + r, "delivery": delivery, "crop": crop})
        offs.append(offs[-1] + frames)
    np.savez_compressed(path, crops=np.concatenate(crops), o=np.concatenate(os_).astype(np.float32),
                        yp=np.concatenate(yps).astype(np.float32), label=np.concatenate(labs),
                        offs=np.array(offs), meta=json.dumps(meta))


def test_train_scores_each_held_out_game_and_saves_a_loadable_model(tmp_path, monkeypatch):
    from torchvision.models import resnet18

    from curling_score.detect import releasemodel

    # Held-out rocks are scored through releasemodel._load, which takes CUDA
    # when there is one; this test stays on the CPU.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    rng = np.random.default_rng(0)
    for game in ("GA", "GB"):
        synthetic_game(tmp_path / f"{game}.npz", game, rng)
    torch.manual_seed(0)
    torch.save(resnet18(weights=None).state_dict(), tmp_path / "imagenet.pth")
    out, saved = tmp_path / "out", tmp_path / "release.pt"
    train.main([str(tmp_path / "GA.npz"), str(tmp_path / "GB.npz"), "--out", str(out),
                "--init", str(tmp_path / "imagenet.pth"), "--epochs", "1", "--batch", "8",
                "--device", "cpu", "--save", str(saved)])

    results = json.loads((out / "results.json").read_text())
    assert sorted(r["id"] for r in results) == ["GA-e01r01", "GA-e01r02", "GB-e01r01", "GB-e01r02"]
    for r in results:
        assert r["fold"] == r["game"]
        assert {"color", "mark", "mark_yp", "pred_yp", "err", "p"} <= set(r)
        assert r["chosen"] == ("random" if r["id"].endswith("r01") else "hard")
        assert len(r["p"]) == 16
    # Each fold's model was scored as the weights file the pipeline would load.
    assert (out / "fold-GA.pt").exists() and (out / "fold-GB.pt").exists()

    state = torch.load(saved, map_location="cpu", weights_only=True)
    assert all(v.dtype == torch.float16 for v in state.values() if v.is_floating_point())
    model = releasemodel._load(str(saved))
    assert releasemodel.p_off(model, np.zeros((2, 3, 16, 24), np.float32)).shape == (2,)


def test_crops_cut_with_another_geometry_are_refused(tmp_path):
    rng = np.random.default_rng(2)
    synthetic_game(tmp_path / "GA.npz", "GA", rng)
    synthetic_game(tmp_path / "GB.npz", "GB", rng,
                   crop={**cut.crop_stamp(), "FROM_M": releasetime.FROM_M - 0.5})
    with pytest.raises(SystemExit, match="FROM_M"):
        train.main([str(tmp_path / "GA.npz"), str(tmp_path / "GB.npz"), "--out",
                    str(tmp_path / "out"), "--init", str(tmp_path / "none.pth"), "--device", "cpu"])


def test_crops_with_no_stamp_are_refused(tmp_path):
    rng = np.random.default_rng(3)
    synthetic_game(tmp_path / "GA.npz", "GA", rng, crop={})
    with pytest.raises(SystemExit, match="no crop stamp"):
        train.Data([tmp_path / "GA.npz"])


def row(err, chosen="random", color="red", mark="off"):
    """A results.json row: ``err`` None is a rock read as no release."""
    return {"chosen": chosen, "color": color, "mark": mark, "err": err,
            "pred_yp": None if err is None else 3.0 + err}


class TestScores:
    ROWS = [row(0.1), row(0.4, color="yellow"), row(None), row(2.0, chosen="hard")]

    def test_within_is_of_the_rocks_read_and_off_within_05_of_every_rock_marked_off(self):
        s = train.stats(self.ROWS)
        assert (s["off"], s["read"]) == (4, 3)
        assert s["within"][0.5] == pytest.approx(2 / 3)
        assert s["off_within_05"] == pytest.approx(2 / 4)
        assert s["over_1m"] == 1

    def test_a_hard_rock_is_scored_apart_from_the_random_ones(self):
        random_line, all_line = train.report("ALL", self.ROWS)
        assert random_line.startswith("ALL random:") and all_line.startswith("ALL all:")
        assert "2/3 read" in random_line and "over 1 m 0" in random_line
        assert "3/4 read" in all_line and "over 1 m 1" in all_line
        assert "within 0.5 m of all marked off 67%" in random_line
        assert "within 0.5 m of all marked off 50%" in all_line

    def test_no_random_rocks_says_so(self):
        assert train.report("fold X", [row(0.2, chosen="hard")])[0] == "fold X random: none"


def test_a_fold_naming_a_game_not_in_the_data_is_refused(tmp_path):
    rng = np.random.default_rng(1)
    synthetic_game(tmp_path / "GA.npz", "GA", rng)
    with pytest.raises(SystemExit):
        train.main([str(tmp_path / "GA.npz"), "--out", str(tmp_path / "out"),
                    "--init", str(tmp_path / "none.pth"), "--folds", "GA+SL9", "--device", "cpu"])


class TestTimelines:
    def test_a_flat_directory_of_source_ids(self, tmp_path):
        (tmp_path / "s_0abc.json").write_text("{}")
        assert cut.timeline_path(tmp_path, "s_0abc") == tmp_path / "s_0abc.json"

    def test_a_run_folder(self, tmp_path):
        # A Rochester marks file's source id is its run: out/<run>/timeline.json.
        (tmp_path / "rcc-b-1118-v3").mkdir()
        (tmp_path / "rcc-b-1118-v3" / "timeline.json").write_text("{}")
        assert cut.timeline_path(tmp_path, "rcc-b-1118-v3") == \
            tmp_path / "rcc-b-1118-v3" / "timeline.json"

    def test_neither_names_the_flat_file_it_looked_for(self, tmp_path):
        assert cut.timeline_path(tmp_path, "s_0abc") == tmp_path / "s_0abc.json"


class TestTrainingDevice:
    @pytest.fixture(autouse=True)
    def run_device(self, monkeypatch):
        """The run's device as `device.use` sets it, put back after each test:
        set straight into os.environ it would outlive the test, and put every
        later one's release model on the Apple GPU."""
        from curling_score.detect import device
        monkeypatch.setenv(device.ENV_VAR, "")
        monkeypatch.delenv(device.ENV_VAR)
        monkeypatch.setattr(device, "use", lambda d: d is not None and
                            monkeypatch.setenv(device.ENV_VAR, str(d)))

    def test_default_is_cuda_if_there_is_one_else_the_cpu(self, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        assert train.training_device(None) == "cuda"
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert train.training_device(None) == "cpu"

    def test_mps_becomes_the_run_s_device_so_scoring_reads_there_too(self, monkeypatch):
        from curling_score.detect import device, releasemodel
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        assert train.training_device("mps") == "mps"
        assert device.chosen() == "mps" and releasemodel.placement() == "mps"

    def test_mps_on_a_machine_without_one_is_refused(self, monkeypatch):
        from curling_score.detect import device
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
        with pytest.raises(SystemExit, match="Apple GPU"):
            train.training_device("mps")
        assert device.chosen() is None

    def test_the_cpu_leaves_the_run_s_device_alone(self, monkeypatch):
        from curling_score.detect import device
        assert train.training_device("cpu") == "cpu" and device.chosen() is None


# A mark_release.py session as it stands after marking: index.json's rocks
# (frames 1/30 s apart from the tee) and marks.json.

def session_rock(rid, end, rock, color, n=12, tag="B1118", yp0=3.0, chosen="random",
                 seed=20261122):
    return {"id": rid, "tag": tag, "video_id": "QU4XN1R19TA", "run": "rcc-b-1118-v3",
            "title": "Sheet B, Bauman (red) v Ozarowsky (yellow)", "end": end, "rock": rock,
            "color": color, "position": "lead", "label": f"{end}th end, lead's rock",
            "t_release_s": 300.0 + 40 * rock, "chosen": chosen, "seed": seed,
            "camera": "left", "end_camera": True,
            "frames": [{"file": f"{rid}_{i:03d}.jpg", "o": round(1.0 + i / 30, 4),
                        "yp": round(yp0 + 0.1 * i, 3)} for i in range(n)]}


INDEX = [session_rock("B1118-e02r03", 2, 3, "red"), session_rock("B1118-e01r02", 1, 2, "yellow"),
         session_rock("B1118-e01r01", 1, 1, "red"), session_rock("B1118-e03r04", 3, 4, "yellow")]
MARKS = {"B1118-e02r03": round(1.0 + 5 / 30, 4), "B1118-e01r02": "held",
         "B1118-e01r01": None}


class TestMarksFromSession:
    def doc(self, **kw):
        return from_session.convert(INDEX, MARKS, marked="2026-11-22", **kw)

    def test_the_game_is_named_as_the_marks_files_name_one(self):
        doc, unmarked = self.doc()
        assert unmarked == 1
        assert list(doc) == ["source_id", "video_id", "game", "title", "marked", "fps", "seed",
                             "tag", "definition", "rocks"]
        assert (doc["source_id"], doc["video_id"], doc["tag"], doc["seed"]) == (
            "rcc-b-1118-v3", "QU4XN1R19TA", "B1118", 20261122)
        assert doc["fps"] == 30 and doc["game"] == 0 and doc["marked"] == "2026-11-22"

    def test_rocks_are_in_throwing_order_and_unmarked_ones_left_out(self):
        doc, _ = self.doc()
        assert [r["id"] for r in doc["rocks"]] == ["B1118-e01r01", "B1118-e01r02", "B1118-e02r03"]

    def test_an_off_mark_is_its_frame_and_the_frame_before(self):
        off = self.doc()[0]["rocks"][2]
        assert off["mark"] == "off" and off["frame"] == 5
        assert off["o"] == pytest.approx(1.0 + 5 / 30, abs=1e-4)
        assert (off["yp"], off["yp_prev"]) == (3.5, 3.4)
        assert off["chosen"] == "random" and off["t_release_s"] == 300.0 + 40 * 3

    def test_held_and_cant_tell_carry_no_frame(self):
        rocks = self.doc()[0]["rocks"]
        assert rocks[0] == {**{k: rocks[0][k] for k in ("id", "end", "rock", "color", "position",
                                                         "label", "t_release_s", "chosen")},
                            "mark": None}
        assert rocks[1]["mark"] == "held" and "o" not in rocks[1] and "frame" not in rocks[1]

    def test_off_on_the_first_frame_is_refused(self):
        # A doubled Enter saved the next rock off at the frame it opened on.
        with pytest.raises(ValueError, match="off at frame 1"):
            from_session.convert(INDEX, {"B1118-e01r01": 1.0}, marked=None)

    def test_off_at_the_tee_is_refused(self):
        near = [session_rock("B1118-e01r01", 1, 1, "red", yp0=-0.5)]
        with pytest.raises(ValueError, match="nobody lets go"):
            from_session.convert(near, {"B1118-e01r01": round(1.0 + 3 / 30, 4)}, marked=None)
        # Half a metre past the tee, in the house, is taken: some leads let go there.
        doc, _ = from_session.convert(near, {"B1118-e01r01": round(1.0 + 10 / 30, 4)},
                                      marked=None)
        assert doc["rocks"][0]["yp"] == pytest.approx(0.5)

    def test_main_says_which_rock_to_mark_again(self, tmp_path):
        session = tmp_path / "session"
        session.mkdir()
        (session / "index.json").write_text(json.dumps(INDEX))
        (session / "marks.json").write_text(json.dumps({"B1118-e01r01": 1.0}))
        with pytest.raises(SystemExit, match="B1118-e01r01.*mark it again"):
            from_session.main([str(session), "--out", str(tmp_path / "x.json")])

    def test_rocks_added_by_hand_take_the_shuffle_s_seed(self):
        # mark_release.py --rocks 3:8 --chosen hard --append: no seed.
        hard = INDEX + [session_rock("B1118-e03r08", 3, 8, "red", chosen="hard", seed=None)]
        doc, _ = from_session.convert(hard, {**MARKS, "B1118-e03r08": "held"}, marked=None)
        assert doc["seed"] == 20261122
        assert [r["chosen"] for r in doc["rocks"]].count("hard") == 1

    def test_a_session_of_hand_picked_rocks_has_no_seed(self):
        hard = [session_rock("B1118-e03r08", 3, 8, "red", chosen="hard", seed=None)]
        assert from_session.convert(hard, {}, marked=None)[0]["seed"] is None

    def test_two_shuffles_in_one_game_name_no_option_that_is_not_there(self):
        two = INDEX + [session_rock("B1118-e04r01", 4, 1, "red", seed=7)]
        with pytest.raises(SystemExit) as got:
            from_session.convert(two, MARKS, marked=None)
        assert "values of seed" in str(got.value) and "--seed" not in str(got.value)

    def test_every_option_an_error_names_is_one_main_takes(self, capsys):
        import re
        one = session_rock("B1118-e01r01", 1, 1, "red")

        def other(**kw):
            return {**session_rock("B1118-e01r02", 1, 2, "red"), **kw}
        named = set()
        for rocks in ([one, other(run="r2")], [one, other(video_id="v2")],
                      [one, other(title="t2")], [one, other(seed=7)]):
            with pytest.raises(SystemExit) as got:
                from_session.convert(rocks, {}, marked=None)
            named |= set(re.findall(r"--[a-z-]+", str(got.value)))
        assert named == {"--source-id", "--tag", "--title"}
        with pytest.raises(SystemExit):
            from_session.main(["--help"])
        usage = capsys.readouterr().out
        assert all(flag in usage for flag in named)

    def test_marks_for_rocks_the_session_lacks_are_refused(self):
        with pytest.raises(SystemExit, match="does not have"):
            from_session.convert(INDEX, {"B1118-e09r09": None}, marked=None)

    def test_a_session_of_two_games_is_written_one_at_a_time(self):
        two = INDEX + [session_rock("S2-e01r01", 1, 1, "red", tag="S2")]
        with pytest.raises(SystemExit, match="--tag"):
            from_session.convert(two, MARKS, marked=None)
        doc, unmarked = from_session.convert(two, MARKS, tag="B1118", marked=None)
        assert doc["tag"] == "B1118" and len(doc["rocks"]) == 3 and unmarked == 1

    def test_main_writes_the_file_and_cut_reads_it(self, tmp_path, capsys):
        session = tmp_path / "session"
        session.mkdir()
        (session / "index.json").write_text(json.dumps(INDEX))
        (session / "marks.json").write_text(json.dumps(MARKS))
        out = tmp_path / "rcc-b-1118-v3.json"
        assert from_session.main([str(session), "--out", str(out), "--marked", "2026-11-22"]) == 0
        assert "3 rocks (1 off, 1 held, 1 can't tell), 1 not marked yet" in capsys.readouterr().out
        doc = json.loads(out.read_text())
        assert cut.tag_of(doc) == "B1118"
        # The mark's time in the video, as cut_game takes it.
        off = doc["rocks"][2]
        assert off["t_release_s"] + off["o"] == pytest.approx(420.0 + 1.0 + 5 / 30, abs=1e-4)
