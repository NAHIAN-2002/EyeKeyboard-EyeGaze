import numpy as np
import pytest

from config import GazeConfig, UIConfig, UserSettings
from gaze import GazeTracker, MockGazeSource, make_stabilizer
from gaze.filters import OneEuroFilter
from gaze.stabilizer import LEVELS
from sim_gaze import evaluate
from test_gaze import fake_vec, make_feats, run_calibration
from test_ui import Driver, make_app
from ui import KeyboardApp, LayoutContext, PhraseBook, build_layout
from ui.layout import KEY_SIZES

DT = 1 / 30


class OldFilter:
    """The pointer filter used before v1.2."""
    def __init__(self):
        self.fx, self.fy = OneEuroFilter(0.8, 0.01, 1.0), OneEuroFilter(0.8, 0.01, 1.0)

    def __call__(self, x, y, t):
        return self.fx(x, t), self.fy(y, t)


class New:
    def __init__(self, level):
        self.s = make_stabilizer(level, 1920)

    def __call__(self, x, y, t):
        return self.s(x, y, t)


# ---------------------------------------------------------------- pointer stabiliser
def test_new_filter_is_much_steadier_and_still_responsive_on_noisy_gaze():
    old = evaluate(OldFilter)
    l2, l3 = evaluate(lambda: New(2)), evaluate(lambda: New(3))
    assert l2["jitter"] < 0.45 * old["jitter"] and l2["lag"] < 0.25            # smooth AND quick
    assert l2["worst"] < 0.25 * old["worst"]                                   # single bad frames no longer fling the pointer
    assert l3["jitter"] < 0.2 * old["jitter"] and l3["jitter"] < 9


def test_levels_trade_steadiness_for_speed_in_order():
    r = {lv: evaluate(lambda lv=lv: New(lv), seeds=(0, 1)) for lv in range(1, 6)}
    assert r[1]["jitter"] > r[2]["jitter"] > r[3]["jitter"] * 1.5
    assert r[1]["lag"] < r[3]["lag"] < r[5]["lag"] + 0.02
    assert make_stabilizer(0, 1920).p == LEVELS[1] and make_stabilizer(99, 1920).p == LEVELS[5]


def test_pointer_follows_a_real_move_without_overshoot_and_ignores_a_glitch():
    f = New(2)
    rng = np.random.default_rng(0)
    t, out = 0.0, []
    for _ in range(40):
        out.append(f(500 + rng.normal(0, 30), 400 + rng.normal(0, 30), t)); t += DT
    steady = np.array(out[15:])
    assert steady.std(axis=0).max() < 20
    out2 = []
    for _ in range(40):                                              # the user looks 600 px to the right
        out2.append(f(1100 + rng.normal(0, 30), 400 + rng.normal(0, 30), t)); t += DT
    arr = np.array(out2)
    assert np.linalg.norm(arr[-1] - [1100, 400]) < 60
    assert arr[:, 0].max() < 1100 + 60                               # no overshoot
    reached = next(i for i, p in enumerate(arr) if abs(p[0] - 1100) < 80)
    assert reached * DT < 0.5                                        # quick
    before = np.array(out2[-1])
    glitch = np.array(f(1100 + 450, 400 - 350, t))                   # one bad frame
    assert np.linalg.norm(glitch - before) < 40


def test_hold_releases_when_the_gaze_really_moves_and_reset_clears_state():
    f = New(3)
    t = 0.0
    for _ in range(30):
        f(300, 300, t); t += DT
    held = f(300, 300, t)
    for _ in range(30):
        out = f(900, 600, t); t += DT
    assert np.linalg.norm(np.array(out) - [900, 600]) < 30
    f.s.reset()
    assert f.s._center is None and len(f.s._hx) == 0


# ---------------------------------------------------------------- tracker integration
def _tracker():
    cfg = GazeConfig(screen_width=1280, screen_height=720)
    tr = GazeTracker(cfg, landmarker=object())
    tr.set_calibration(run_calibration(cfg))
    return tr, cfg


def test_tracker_smoothing_levels_and_noise():
    rng = np.random.default_rng(3)
    spreads = {}
    for level in (1, 5):
        tr, cfg = _tracker()
        assert tr.set_smoothing(level) == level
        t, xs = 0.0, []
        for i in range(120):
            v = fake_vec(0.5, 0.5, rng)
            v[0] += rng.normal(0, 0.012)                              # noisy iris reading
            f = make_feats(0.5, 0.5)
            f.vector[:] = v
            s = tr.update(t, f); t += DT
            if i > 40:
                xs.append(s.x)
        spreads[level] = np.std(xs)
    assert spreads[5] < 0.5 * spreads[1]
    assert _tracker()[0].set_smoothing(99) == 5 and _tracker()[0].set_smoothing(-3) == 1


def test_half_closed_eyes_do_not_move_the_pointer():
    tr, cfg = _tracker()
    t = 0.0
    for _ in range(60):
        s = tr.update(t, make_feats(0.5, 0.5)); t += DT
    held = (s.x, s.y)
    f = make_feats(0.9, 0.1)                                          # a wildly different iris reading ...
    f.ear = 0.19                                                      # ... while the eye is only half open (open ~0.30)
    f.vector[2] = 0.19
    for _ in range(6):
        s = tr.update(t, f); t += DT
    assert (s.x, s.y) == held and not s.blink and s.input_enabled


def test_mock_source_supports_smoothing_levels():
    src = MockGazeSource(GazeConfig(screen_width=1280, screen_height=720), lambda: (100, 100), fps=500)
    assert src.set_smoothing(4) == 4 and src.set_smoothing(10) == 5
    s = src.read()
    assert 0 <= s.x < 1280


# ---------------------------------------------------------------- bigger keys
def keyboard_geometry(size, W=1280, H=720):
    ctx = LayoutContext("letters", UIConfig(key_size=size), ["a", "b", "c", "d", "e"], [], 0)
    return build_layout(W, H, ctx)


def test_each_key_size_is_bigger_than_the_last():
    L = {s: keyboard_geometry(s) for s in KEY_SIZES}
    h = {s: L[s].get("c97").rect[3] - L[s].get("c97").rect[1] for s in KEY_SIZES}
    w = {s: L[s].get("c97").rect[2] - L[s].get("c97").rect[0] for s in KEY_SIZES}
    assert h["normal"] < h["large"] < h["xlarge"] and w["normal"] < w["large"] <= w["xlarge"]
    assert h["large"] >= 1.15 * h["normal"] and h["xlarge"] >= 1.25 * h["normal"]
    assert h["large"] > 0.85 * w["large"]                              # keys are nearly square, never flat
    assert len([k for k in L["xlarge"].keys if k.id[0] == "s" and k.id[1:].isdigit()]) == 3
    assert len([k for k in L["large"].keys if k.id[0] == "s" and k.id[1:].isdigit()]) == 5
    assert L["xlarge"].text_lines == 1 and L["large"].text_lines == 2
    assert UIConfig().key_size == "large"


@pytest.mark.parametrize("size", KEY_SIZES)
@pytest.mark.parametrize("mode", ["letters", "symbols", "phrases", "voices", "rest", "alert"])
def test_layouts_stay_valid_for_every_size(size, mode):
    ctx = LayoutContext(mode, UIConfig(key_size=size), ["the", "to", "and"], [f"p{i}" for i in range(14)], 0,
                        voices=[(f"v{i}", i == 0) for i in range(5)])
    for W, H in ((1280, 720), (1920, 1080), (1366, 768)):
        L = build_layout(W, H, ctx)
        for i, a in enumerate(L.keys):
            x0, y0, x1, y1 = a.rect
            assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
            for b in L.keys[i + 1:]:
                assert a.rect[2] <= b.rect[0] or b.rect[2] <= a.rect[0] or a.rect[3] <= b.rect[1] or b.rect[3] <= a.rect[1]


def test_gaze_in_a_gap_or_just_above_the_keys_counts_for_the_nearest_key():
    L = keyboard_geometry("large")
    a, s = L.get("c97"), L.get("c115")                                # 'a' and 's' side by side
    gap_x = (a.rect[2] + s.rect[0]) // 2
    cy = (a.rect[1] + a.rect[3]) // 2
    assert L.hit(gap_x, cy) is None                                    # a dead zone without snapping
    assert L.hit(gap_x, cy, snap=0.3) in (a, s)
    q = L.get("c113")
    assert L.hit(q.center[0], q.rect[1] - 3, snap=0.3) is not None       # just above the top letter row
    assert L.hit(5, 5, snap=0.3) is None                               # far from every key: nothing


def test_dwelling_in_a_gap_still_selects_a_key():
    app, svc = make_app()
    d = Driver(app)
    a, s = app.layout.get("c97"), app.layout.get("c115")
    gap_x = (a.rect[2] + s.rect[0]) // 2
    d.look(gap_x, a.center[1], 2.0)
    assert app.state.text in ("A", "S")


def test_key_size_can_be_changed_while_running_and_settings_persist(tmp_path):
    app, svc = make_app()
    d = Driver(app)
    d.look(5, 5, 0.1)
    h0 = app.layout.get("c97").rect[3] - app.layout.get("c97").rect[1]
    assert app.cycle_key_size() == "xlarge"
    assert app.layout.get("c97").rect[3] - app.layout.get("c97").rect[1] > h0
    assert app.toast[0] == "Key size: xlarge"
    assert app.set_key_size("gigantic") == "xlarge"                    # unknown sizes are ignored
    assert app.cycle_key_size() == "normal" and app.cycle_key_size() == "large"
    path = tmp_path / "s.json"
    UserSettings(4, "xlarge").save(path)
    assert UserSettings.load(path) == UserSettings(4, "xlarge")
    path.write_text('{"smoothing": 99, "key_size": "huge"}')
    assert UserSettings.load(path) == UserSettings(5, "large")
    path.write_text("garbage")
    assert UserSettings.load(path) == UserSettings()
    assert UserSettings.load(tmp_path / "none.json") == UserSettings()
