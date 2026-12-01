import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from curling_score import weights  # noqa: E402
from curling_score.detect import releasemodel  # noqa: E402


def _save(model, path):
    torch.save({k: v.half() if v.is_floating_point() else v
                for k, v in model.state_dict().items()}, path)


@pytest.fixture(autouse=True)
def no_run_device(monkeypatch):
    """No run's device from the shell: an Apple GPU is only ever asked for,
    and faked, by the tests below that say so."""
    from curling_score.detect import device
    monkeypatch.setenv(device.ENV_VAR, "")
    monkeypatch.delenv(device.ENV_VAR)


@pytest.fixture
def saved(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "r.pt"
    _save(releasemodel.build(), path)
    return path


def test_importing_it_does_not_import_torch():
    code = ("import sys; import curling_score.detect.releasemodel; "
            "sys.exit(1 if 'torch' in sys.modules else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_build_is_a_resnet18_with_one_output():
    m = releasemodel.build()
    assert m.fc.in_features == 512 and m.fc.out_features == 1
    assert m(torch.zeros(1, 3, 214, 320)).shape == (1, 1)


def test_prepare_upsamples_two_fold_and_normalises():
    out = releasemodel.prepare(torch.full((2, 3, 107, 160), 0.45))
    assert out.shape == (2, 3, 214, 320)
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)
    one = releasemodel.prepare(torch.ones(1, 3, 107, 160))
    assert torch.allclose(one, torch.full_like(one, (1 - 0.45) / 0.225), atol=1e-5)


def test_a_saved_model_loads_and_gives_probabilities(saved):
    stacks = np.random.default_rng(0).random((5, 3, 107, 160), dtype="float32")
    p = releasemodel.p_off(releasemodel._load(str(saved)), stacks)
    assert p.shape == (5,) and p.dtype.kind == "f"
    assert ((0 <= p) & (p <= 1)).all()


def test_the_loaded_model_is_in_eval_mode_and_the_models_dtype(saved):
    model = releasemodel._load(str(saved))
    assert not model.training
    want = torch.float16 if torch.cuda.is_available() else torch.float32
    assert next(model.parameters()).dtype == want


def test_p_off_does_not_depend_on_the_batch_size(saved, monkeypatch):
    model = releasemodel._load(str(saved))
    stacks = np.random.default_rng(1).random((5, 3, 107, 160), dtype="float32")
    whole = releasemodel.p_off(model, stacks)
    monkeypatch.setattr(releasemodel, "BATCH", 2)
    assert np.allclose(releasemodel.p_off(model, stacks), whole, atol=2e-3)


def test_p_off_of_nothing_is_empty(saved):
    p = releasemodel.p_off(releasemodel._load(str(saved)),
                           np.zeros((0, 3, 107, 160), dtype="float32"))
    assert p.shape == (0,)


def test_no_weights_means_no_model(monkeypatch):
    monkeypatch.setattr(weights, "release_path", lambda: None)
    assert releasemodel.default_model() is None


def test_default_model_loads_the_configured_weights(saved, monkeypatch):
    # Asked for on the CPU too, so this runs on a box with no GPU.
    monkeypatch.setenv(releasemodel.CPU_ENV_VAR, "1")
    monkeypatch.setattr(weights, "release_path", lambda: saved)
    model = releasemodel.default_model()
    assert model is not None and not model.training


def test_without_a_gpu_the_read_is_off_and_says_so(saved, monkeypatch, caplog):
    # ~1.85 s a rock on the CPU: a worker that lost its GPU would add half
    # again to a live end's time.
    monkeypatch.delenv(releasemodel.CPU_ENV_VAR, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(weights, "release_path", lambda: saved)
    with caplog.at_level("WARNING", logger=releasemodel.log.name):
        assert releasemodel.default_model() is None
    said = [r for r in caplog.records if r.name == releasemodel.log.name]
    assert len(said) == 1 and said[0].levelname == "WARNING"
    assert "GPU" in said[0].getMessage() and "CURLING_SCORE_RELEASE_CPU=1" in said[0].getMessage()


def test_without_a_gpu_it_can_be_asked_for_on_the_cpu(saved, monkeypatch):
    monkeypatch.setenv(releasemodel.CPU_ENV_VAR, "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(weights, "release_path", lambda: saved)
    model = releasemodel.default_model()
    assert model is not None
    assert next(model.parameters()).device.type == "cpu"


def test_no_weights_says_nothing_about_the_gpu(monkeypatch, caplog):
    monkeypatch.delenv(releasemodel.CPU_ENV_VAR, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(weights, "release_path", lambda: None)
    with caplog.at_level("WARNING", logger=releasemodel.log.name):
        assert releasemodel.default_model() is None
    assert not [r for r in caplog.records if r.name == releasemodel.log.name]


def test_without_cuda_it_runs_in_float32_on_the_cpu(saved, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = releasemodel._load(str(saved))
    p = next(model.parameters())
    assert p.dtype == torch.float32 and p.device.type == "cpu"
    out = releasemodel.p_off(model, np.zeros((2, 3, 107, 160), dtype="float32"))
    assert out.shape == (2,)


# An Apple GPU, when the run asks for one (--device mps). Nothing here runs on
# one: MPS is faked, and so is moving a model there.

@pytest.fixture
def no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def mps(monkeypatch, *, asked, there=True):
    from curling_score.detect import device
    monkeypatch.setenv(device.ENV_VAR, asked or "")
    if asked is None:
        monkeypatch.delenv(device.ENV_VAR)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: there)


@pytest.mark.parametrize("asked, want", [("mps", True), ("mps:0", True), ("MPS", True),
                                         ("cpu", False), ("0", False), ("cuda", False),
                                         (None, False)])
def test_asked_for_mps_reads_the_run_s_device(monkeypatch, asked, want):
    mps(monkeypatch, asked=asked)
    assert releasemodel.asked_for_mps() is want


def test_cuda_wins_whatever_was_asked(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    mps(monkeypatch, asked="mps")
    assert releasemodel.placement() == "cuda"


def test_an_apple_gpu_asked_for_and_there(monkeypatch, no_cuda):
    mps(monkeypatch, asked="mps")
    assert releasemodel.placement() == "mps"
    assert releasemodel.runs_here()


def test_an_apple_gpu_not_asked_for_is_not_taken(monkeypatch, no_cuda):
    mps(monkeypatch, asked=None)
    monkeypatch.delenv(releasemodel.CPU_ENV_VAR, raising=False)
    assert releasemodel.placement() == "cpu"
    assert not releasemodel.runs_here()


def test_asked_for_but_not_there_is_the_cpu_and_its_opt_in(monkeypatch, no_cuda):
    mps(monkeypatch, asked="mps", there=False)
    monkeypatch.delenv(releasemodel.CPU_ENV_VAR, raising=False)
    assert releasemodel.placement() == "cpu" and not releasemodel.runs_here()
    monkeypatch.setenv(releasemodel.CPU_ENV_VAR, "1")
    assert releasemodel.runs_here()


def test_on_an_apple_gpu_it_loads_in_float32(saved, monkeypatch):
    moved = []

    def to(self, *args, **kw):
        moved.append(args[0] if args else kw.get("device"))
        return self
    monkeypatch.setattr(torch.nn.Module, "to", to)
    model = releasemodel._load.__wrapped__(str(saved), "mps")
    assert moved == ["mps"]
    assert next(model.parameters()).dtype == torch.float32 and not model.training


def test_default_model_loads_where_the_run_asked(saved, monkeypatch, no_cuda):
    mps(monkeypatch, asked="mps")
    monkeypatch.delenv(releasemodel.CPU_ENV_VAR, raising=False)
    monkeypatch.setattr(weights, "release_path", lambda: saved)
    calls = []
    monkeypatch.setattr(releasemodel, "_load", lambda path, where=None: calls.append((path, where)))
    releasemodel.default_model()
    assert calls == [(str(saved), "mps")]


def test_without_a_gpu_the_warning_names_the_apple_gpu_too(saved, monkeypatch, no_cuda, caplog):
    mps(monkeypatch, asked=None)
    monkeypatch.delenv(releasemodel.CPU_ENV_VAR, raising=False)
    monkeypatch.setattr(weights, "release_path", lambda: saved)
    with caplog.at_level("WARNING", logger=releasemodel.log.name):
        assert releasemodel.default_model() is None
    assert "--device mps" in caplog.records[-1].getMessage()


def test_on_cuda_it_still_loads_in_half_precision(saved, monkeypatch):
    calls = []

    def cuda(self, *a, **kw):
        calls.append("cuda")
        return self
    monkeypatch.setattr(torch.nn.Module, "cuda", cuda)
    model = releasemodel._load.__wrapped__(str(saved), "cuda")
    assert calls == ["cuda"] and next(model.parameters()).dtype == torch.float16


class TestTheClubNamesItsReleaseModel:
    """Rochester's profile names release-rcc1 (`Club.release_model`), so its
    runs read releases on their end cameras with no environment variable."""

    def test_rochester_names_release_rcc1_on_every_sheet(self):
        from curling_score import clubs
        for name in ("rochester", "rochester-b", "rochester-c", "rochester-d", "rochester-bd"):
            assert clubs.CLUBS[name].release_model == "release-rcc1.pt"

    def test_the_club_s_model_is_the_release_path_and_reads_end_cameras(self, monkeypatch):
        from types import SimpleNamespace
        from curling_score import clubs, weights
        from curling_score.game import releasetime
        monkeypatch.delenv(weights.RELEASE_ENV_VAR, raising=False)
        end = SimpleNamespace(end_camera=True)
        with weights.use_club(clubs.CLUBS["rochester"]):
            assert weights.release_path().name == "release-rcc1.pt"
            assert releasetime.model_fits(end)
        # Outside a Rochester run: release1, and no end camera is read.
        assert weights.release_path().name == "release1.pt"
        assert not releasetime.model_fits(end)

    def test_the_variable_still_wins(self, monkeypatch):
        from types import SimpleNamespace
        from curling_score import clubs, weights
        from curling_score.game import releasetime
        monkeypatch.setenv(weights.RELEASE_ENV_VAR, "none")
        with weights.use_club(clubs.CLUBS["rochester"]):
            assert weights.release_path() is None
            assert not releasetime.model_fits(SimpleNamespace(end_camera=True))
