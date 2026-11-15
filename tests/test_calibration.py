import numpy as np
import pytest

from config import GazeConfig
from eye_sim import collect, sim_vec
from gaze.calibration import (DEFAULT_ROWS_Y, VALIDATION_TARGETS, Calibration, CalibrationSession, region_of)

W, H = 1920, 1080
SCALE = np.array([W, H])


def true_error(cal, seed=9, n=500):
    rng = np.random.default_rng(seed)
    pts = rng.uniform([0.03, 0.03], [0.97, 0.97], size=(n, 2))
    F = np.array([sim_vec(x, y, rng) for x, y in pts])
    err = np.linalg.norm((cal.predict_many(F, use_offset=False) - pts) * SCALE, axis=1)
    top = np.array([y < 0.25 for _, y in pts])
    return float(np.sqrt(np.mean(err ** 2))), float(np.sqrt(np.mean(err[top] ** 2)))


def test_default_session_layout_is_dense_at_the_top_and_has_validation_dots():
    s = CalibrationSession()
    assert s.n_cal == 30 and len(s.targets) == 40 and s.stage == "calibrate"
    cal_pts = s.targets[: s.n_cal]
    ys = sorted({round(y, 2) for _, y in cal_pts})
    assert ys == sorted(DEFAULT_ROWS_Y) and min(ys) <= 0.06 and max(ys) >= 0.94
    gaps = np.diff(ys)
    assert gaps[0] < gaps[-1] + 0.05 and len([y for y in ys if y < 0.45]) >= 3         # more rows near the top
    assert all(0.0 < x < 1.0 and 0.0 < y < 1.0 for x, y in s.targets)
    val = s.targets[s.n_cal:]
    assert val == VALIDATION_TARGETS and not set(map(tuple, np.round(val, 3))) & set(map(tuple, np.round(cal_pts, 3)))
    assert sum(1 for _, y in val if y < 0.25) >= 3                                       # several validation dots up top
    assert len(CalibrationSession(grid=(3, 3), n_validation=0).targets) == 9
    assert len(CalibrationSession(grid=(7, 5)).targets) == 35 + 10


def test_stage_changes_after_the_calibration_dots():
    cfg = GazeConfig()
    s = CalibrationSession(grid=(3, 3), n_validation=3, settle_s=0.2, collect_s=0.5, min_samples=5)
    rng = np.random.default_rng(0)
    t, stages = 0.0, []
    while not s.done:
        stages.append(s.stage)
        s.add_sample(t, sim_vec(*s.target, rng))
        t += 0.02
    assert stages[0] == "calibrate" and stages[-1] == "validate"
    assert stages.index("validate") > 0 and stages.count("validate") > 20
    interim = s.interim_fit(W, H)
    assert isinstance(interim, Calibration) and s.interim_fit(W, H) is interim            # cached


def test_new_calibration_is_much_more_accurate_than_the_old_9_dot_fit_on_simulated_eyes():
    old = collect(CalibrationSession(grid=(3, 3), n_validation=0, margin=0.08), np.random.default_rng(1))
    old_cal = Calibration.fit(np.array(old._X), np.array(old._Y), W, H, alpha=0.05, degree=2)
    new_cal = collect(CalibrationSession(), np.random.default_rng(1)).fit(W, H)
    (old_all, old_top), (new_all, new_top) = true_error(old_cal), true_error(new_cal)
    assert new_all < 0.6 * old_all and new_top < 0.6 * old_top
    assert new_cal.degree == 3                                                           # chose the richer model itself


def test_validation_reports_honest_accuracy_per_region():
    cal = collect(CalibrationSession(), np.random.default_rng(2)).fit(W, H)
    assert cal.val_rmse_px is not None and 5 < cal.val_rmse_px < 200
    assert {"top", "bottom", "left", "right", "center"} <= set(cal.region_errors)
    assert len(cal.val_points) == len(VALIDATION_TARGETS) and all(e >= 0 for _, _, e in cal.val_points)
    assert cal.cv_rmse_px > 0 and cal.train_rmse_px > 0
    assert region_of(0.5, 0.1) == "top" and region_of(0.1, 0.5) == "left" and region_of(0.5, 0.5) == "center"


def test_fit_is_fast_and_robust_to_constant_head_features():
    import time
    s = collect(CalibrationSession(), np.random.default_rng(3))
    t0 = time.time()
    cal = s.fit(W, H)
    assert time.time() - t0 < 3.0
    X = np.array(s._X)
    X[:, [3, 4, 5, 6, 8]] = X[:, [3, 4, 5, 6, 8]].mean(axis=0)                         # a perfectly still head
    Y = np.array(s._Y)
    c2 = Calibration.fit(X, Y, W, H)
    pred = c2.predict_many(X[:50])
    assert np.all(np.isfinite(pred)) and np.abs(pred).max() < 3


def test_save_load_roundtrip_and_old_formats_are_rejected(tmp_path):
    cal = collect(CalibrationSession(), np.random.default_rng(4)).fit(W, H)
    cal.recenter([sim_vec(0.5, 0.5, np.random.default_rng(0))] * 5, (0.5, 0.5))
    path = tmp_path / "c.json"
    cal.save(path)
    again = Calibration.load(path)
    v = sim_vec(0.3, 0.2, np.random.default_rng(5))
    assert np.allclose(cal.predict(v), again.predict(v)) and again.degree == cal.degree
    assert again.val_rmse_px == pytest.approx(cal.val_rmse_px) and again.region_errors == cal.region_errors
    import json
    d = json.loads(path.read_text())
    d["version"] = 1
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        Calibration.load(path)                                   # saved by an older version -> recalibrate
    d["version"], d["mu"] = 2, d["mu"][:-1]
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        Calibration.load(path)
    with pytest.raises(ValueError):
        Calibration.fit(np.zeros((5, 9)), np.zeros((5, 2)), W, H)           # too few samples
