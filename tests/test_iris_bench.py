"""Unit tests: shapes, determinism, no-leakage, loader strictness, metrics. Run: pytest -q tests"""
import numpy as np
import pandas as pd
import pytest

from iris_bench import datasets as D
from iris_bench import protocol as P
from iris_bench.features import build_extractor
from iris_bench.features.meemd import imf_stats, memd
from iris_bench.models import make_classifier, make_pipeline, select_and_fit, pipe_scores
from iris_bench.synthetic import make_synthetic

RNG = np.random.default_rng(0)
IMG = (RNG.random((64, 64)) * 255).astype(np.uint8)

CLASSICAL = {
    "meemd_flat": {"type": "meemd", "signal": "flat", "trials": 2, "max_imf": 5},
    "meemd_flat32": {"type": "meemd", "signal": "flat32", "trials": 2, "max_imf": 5},
    "meemd_meanrow": {"type": "meemd", "signal": "meanrow", "trials": 2, "max_imf": 5},
    "meemd_rows": {"type": "meemd", "signal": "rowwise", "trials": 1, "max_imf": 5, "row_step": 16},
    "meemd_memd": {"type": "meemd", "signal": "memd", "trials": 0, "max_imf": 5, "channels": 4, "n_dirs": 8},
    "emd": {"type": "meemd", "signal": "flat32", "trials": 0, "max_imf": 5},
    "lbp": {"type": "lbp"}, "hog": {"type": "hog"}, "gabor": {"type": "gabor"}, "loggabor": {"type": "loggabor"}, "dwt": {"type": "dwt"},
}


@pytest.mark.parametrize("name,cfg", CLASSICAL.items())
def test_feature_shape_and_determinism(name, cfg):
    e = build_extractor(cfg, 64, 7)
    a, b = e.extract(IMG), e.extract(IMG)
    assert a.shape == (e.dim,) and a.dtype == np.float32 and np.isfinite(a).all()
    assert np.array_equal(a, b), "same image + same seed must give identical features"
    assert np.array_equal(a, build_extractor(cfg, 64, 7).extract(IMG)), "fresh extractor must agree"


def test_meemd_dims_match_paper():
    assert build_extractor({"type": "meemd", "signal": "flat", "trials": 10, "max_imf": 5}, 64).dim == 45
    assert build_extractor({"type": "lbp"}, 64).dim == 10


def test_memd_reconstruction():
    X = RNG.standard_normal((4, 128))
    imfs = memd(X, n_dirs=8, max_imf=4)
    assert np.allclose(imfs.sum(0), X), "IMFs + residue must reconstruct the signal"


def test_imf_stats_padding():
    assert imf_stats(np.zeros((2, 10)), 5).shape == (45,)


def test_meemd_describe_is_honest():
    assert "MEEMD-style" in build_extractor(CLASSICAL["meemd_flat"], 64).describe()
    assert "true multivariate" in build_extractor(CLASSICAL["meemd_memd"], 64).describe()


# ---------------------------------------------------------------- protocol / leakage
def test_split_disjoint_and_covers_classes():
    y = np.repeat(np.arange(10), 6)
    tr, te = P.split_per_class(y, 3)
    P.assert_disjoint(tr, te, len(y))
    assert set(y[tr]) == set(y[te]) == set(range(10))
    assert np.array_equal(tr, P.split_per_class(y, 3)[0]), "split must be deterministic"
    assert not np.array_equal(tr, P.split_per_class(y, 4)[0])


def test_split_rejects_singletons():
    with pytest.raises(ValueError):
        P.split_per_class(np.array([0, 0, 1]), 0)


def test_overlap_is_detected():
    with pytest.raises(AssertionError):
        P.assert_disjoint(np.array([0, 1, 2]), np.array([2, 3]), 10)


def test_scaler_and_pca_fit_on_train_only():
    F = RNG.standard_normal((120, 30)).astype(np.float32)
    F[100:] += 50                                       # make "test" rows very different
    y = np.repeat(np.arange(10), 12)
    tr = np.arange(100)
    est, _ = make_classifier("logreg", 0)
    pipe = make_pipeline(est, 0.9, 0).fit(F[tr], y[tr] % 10)
    assert np.allclose(pipe.named_steps["scaler"].mean_, F[tr].mean(0), atol=1e-4), "scaler saw test rows"
    assert not np.allclose(pipe.named_steps["scaler"].mean_, F.mean(0), atol=1e-2)


def test_shuffled_labels_give_chance():
    K = 10
    y = np.repeat(np.arange(K), 20)
    F = RNG.standard_normal((len(y), 20)) + np.eye(K)[y].repeat(2, 1)[:, :20] * 2
    tr, te = P.split_per_class(y, 0)
    pipe, _ = select_and_fit(F[tr], RNG.permutation(y[tr]), ["logreg"], 0, 0.9, 3)
    acc = np.mean(pipe.classes_[np.argmax(pipe_scores(pipe, F[te]), 1)] == y[te])
    assert acc < 0.3


def test_metrics_perfect_and_chance():
    y = np.repeat(np.arange(5), 4)
    S = np.eye(5)[y] + 1e-3 * RNG.random((20, 5))
    m, _, _ = P.recognition_metrics(S, np.arange(5), y)
    assert m["rank1"] == 1 and m["eer"] == 0 and m["auc"] == 1
    m2, _, _ = P.recognition_metrics(RNG.random((400, 20)), np.arange(20), RNG.integers(0, 20, 400))
    assert 0.35 < m2["eer"] < 0.65 and 0.4 < m2["auc"] < 0.6


def test_mcnemar():
    a = np.array([1] * 30 + [0] * 10, bool)
    assert P.mcnemar_exact(a, a)["p"] == 1.0
    assert P.mcnemar_exact(np.ones(40, bool), np.r_[np.ones(20, bool), np.zeros(20, bool)])["p"] < 0.01


# ---------------------------------------------------------------- datasets
def test_synthetic_loader_roundtrip(tmp_path):
    df = make_synthetic(tmp_path, n_subjects=3, imgs_per_eye=4)
    assert list(df.columns) == D.COLUMNS and df.label.nunique() == 6
    out = D.load_by_layout(tmp_path, r"^(?P<subject>\d+)/(?P<eye>[LR])/[^/]+$")
    assert len(out) == len(df) and set(out.label) == set(df.label)


def test_loader_fails_loudly_on_wrong_layout(tmp_path):
    make_synthetic(tmp_path, n_subjects=2, imgs_per_eye=2)
    with pytest.raises(D.DatasetLayoutError) as ei:
        D.load_by_layout(tmp_path, r"^(?P<subject>\d+)/(?P<eye>left|right)/[^/]+$")
    assert "Real structure" in str(ei.value)
    with pytest.raises(D.DatasetLayoutError):
        D.load_by_layout(tmp_path / "nope", r".*")


def test_label_modes():
    df = pd.DataFrame({"path": list("abcd"), "subject": ["1", "1", "2", "2"], "eye": ["L", "R", "L", "R"], "session": ["NA"] * 4})
    assert D.make_labels(df, "eye").label.tolist() == ["1_L", "1_R", "2_L", "2_R"]
    assert D.make_labels(df, "subject").label.tolist() == ["1", "1", "2", "2"]


def test_casia_layout_regex_matches_user_screenshot():
    import re, yaml
    from pathlib import Path
    lay = yaml.safe_load(open(Path(__file__).parent.parent / "iris_bench" / "config.yaml"))["layouts"]["casia"]
    m = re.match(lay, "001/L/S1001L01.jpg")
    assert m and m["subject"] == "001" and m["eye"] == "L"


def test_vgg16_macs_and_params_known_values():
    pytest.importorskip("tensorflow")
    from iris_bench.features.cnn import _build, count_macs
    m, _ = _build("vgg16", 224, "gap", None)
    assert abs(count_macs(m) / 1e9 - 15.35) < 0.1          # VGG16 conv trunk @224x224 ~ 15.35 GMACs
    assert m.count_params() == 14_714_688


def test_numpy_lbp_fallback_matches_skimage():
    from skimage.feature import local_binary_pattern
    from iris_bench.features.lbp import lbp_uniform_numpy
    assert np.array_equal(local_binary_pattern(IMG, 8, 1, method="uniform").astype(int), lbp_uniform_numpy(IMG))
