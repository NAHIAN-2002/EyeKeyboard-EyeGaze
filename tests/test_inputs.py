import numpy as np
import pytest

from config import GazeConfig, UIConfig
from gaze import MockGazeSource
from gaze.tracker import GazeSample
from inputs import BlinkDetector, ClickEvent, Scanner, group_rows
from ui import KeyboardApp, LayoutContext, PhraseBook, build_layout

from test_ui import FakeServices

DT = 1 / 30
CFG = GazeConfig(screen_width=1280, screen_height=720)


# ---------------------------------------------------------------- blink detector
def feed(det, pattern, start=0.0):
    """pattern: list of (duration_s, ear). Returns list of events."""
    t, events = start, []
    for dur, ear in pattern:
        end = t + dur
        while t < end - 1e-9:
            ev = det.update(t, ear)
            if ev:
                events.append(ev)
            t += DT
    return events


def test_natural_blinks_are_ignored_and_long_blink_clicks():
    d = BlinkDetector(GazeConfig())
    assert feed(d, [(1.0, 0.3), (0.2, 0.05), (1.0, 0.3), (0.3, 0.05), (1.0, 0.3)]) == []
    ev = feed(d, [(1.0, 0.3), (0.7, 0.05), (1.0, 0.3)], start=10.0)
    assert len(ev) == 1 and ev[0].source == "blink" and ev[0].kind == "select"
    assert ev[0].t_start == pytest.approx(11.0, abs=DT) and ev[0].t > ev[0].t_start + 0.6


def test_too_long_closure_and_face_loss_do_not_click():
    d = BlinkDetector(GazeConfig())
    assert feed(d, [(1.0, 0.3), (1.6, 0.05), (1.0, 0.3)]) == []            # resting
    assert feed(d, [(1.0, 0.3), (0.3, 0.05), (0.3, None), (0.2, 0.05), (1.0, 0.3)], start=20.0) == []
    assert len(feed(d, [(1.0, 0.3), (0.55, 0.14), (1.0, 0.3)], start=40.0)) == 1   # 0.14 < 0.17: eyes count as closed
    assert feed(d, [(1.0, 0.3), (0.8, 0.19), (1.0, 0.3)], start=60.0) == []        # squinting above the threshold: no click


def test_double_blink_style():
    cfg = GazeConfig(blink_style="double")
    d = BlinkDetector(cfg)
    ev = feed(d, [(1.0, 0.3), (0.15, 0.05), (0.3, 0.3), (0.15, 0.05), (1.0, 0.3)])
    assert len(ev) == 1 and ev[0].t_start == pytest.approx(1.0, abs=DT)
    d = BlinkDetector(cfg)
    assert feed(d, [(1.0, 0.3), (0.15, 0.05), (1.2, 0.3), (0.15, 0.05), (1.0, 0.3)]) == []   # too far apart
    d = BlinkDetector(cfg)
    assert feed(d, [(1.0, 0.3), (0.7, 0.05), (1.0, 0.3)]) == []                              # long blink isn't a click here
    both = BlinkDetector(GazeConfig(blink_style="both"))
    assert len(feed(both, [(1.0, 0.3), (0.7, 0.05), (1.0, 0.3)])) == 1


# ---------------------------------------------------------------- scanner
def letters_layout(sugg=("the", "to")):
    return build_layout(1280, 720, LayoutContext("letters", UIConfig(), list(sugg), [], 0), sig="L")


def run_scan(sc, layout, seconds, t, clicks=(), step=DT):
    """Advance virtual time; clicks are (time, ClickEvent) delivered when due. Returns (t, [chosen keys])."""
    chosen, pending = [], sorted(clicks, key=lambda c: c[0])
    end = t + seconds
    while t < end:
        due = [c for tt, c in pending if tt <= t]
        pending = [(tt, c) for tt, c in pending if tt > t]
        k = sc.update(t, layout, due)
        if k is not None:
            chosen.append(k)
        t += step
    return t, chosen


def test_group_rows_reading_order():
    rows = group_rows(letters_layout().keys)
    assert [len(r) for r in rows] == [2, 10, 10, 10, 3, 6]
    assert [k.id for k in rows[1]][:3] == ["c113", "c119", "c101"]          # q w e
    assert rows[0][0].id == "s0" and rows[-1][-1].id == "sos"
    assert all(rows[i][0].rect[1] < rows[i + 1][0].rect[1] for i in range(len(rows) - 1))


def test_scan_rows_then_keys_then_select():
    ui = UIConfig(scan_interval_s=1.0, scan_first_hold_s=0.0, scan_pause_after_select_s=0.5)
    sc, layout = Scanner(ui), letters_layout()
    sc.update(0.0, layout)                         # starts in 'pause', then enters row scanning
    t, _ = run_scan(sc, layout, 0.6, 0.03)
    assert sc.level == "row" and sc.row == 0
    t, _ = run_scan(sc, layout, 2.0, t)            # two steps later
    assert sc.row == 2
    t, got = run_scan(sc, layout, 0.3, t, clicks=[(t + 0.1, ClickEvent(t + 0.1))])
    assert sc.level == "key" and sc.row == 2 and got == []
    row_keys = group_rows(layout.keys)[2]
    t, _ = run_scan(sc, layout, 2.1, t)            # keys advance: index 2 now
    assert sc.key == 2
    t, got = run_scan(sc, layout, 0.3, t, clicks=[(t + 0.05, ClickEvent(t + 0.05))])
    assert [k.id for k in got] == [row_keys[2].id]
    assert sc.level == "pause" and sc.view().level == "idle"
    t, _ = run_scan(sc, layout, 1.0, t)            # after the pause scanning restarts from the first row
    assert sc.level == "row" and sc.row == 0


def test_blink_click_uses_the_moment_the_eyes_closed():
    ui = UIConfig(scan_interval_s=1.0, scan_first_hold_s=0.0)
    sc, layout = Scanner(ui), letters_layout()
    sc.update(0.0, layout)
    t, _ = run_scan(sc, layout, 3.2, 0.03)         # now showing row index 3 (stepped at ~1.03, 2.03, 3.03)
    cur = sc.row
    assert cur == 3
    # blink started at t-0.9 (when row 2 was lit), recognised only now
    sc.update(t, layout, [ClickEvent(t, "select", "blink", t_start=t - 1.0)])
    assert sc.level == "key" and sc.row == 2


def test_single_key_rows_activate_directly_but_safety_keys_need_confirmation():
    ui = UIConfig(scan_interval_s=1.0, scan_first_hold_s=0.0, scan_confirm_s=2.0)
    rest = build_layout(1280, 720, LayoutContext("rest", ui), sig="R")
    sc = Scanner(ui)
    sc.update(0.0, rest)
    t, _ = run_scan(sc, rest, 0.5, 0.03)
    assert sc.view().row_rect is not None and sc.row == 0                   # WAKE row
    t, got = run_scan(sc, rest, 0.3, t, clicks=[(t + 0.05, ClickEvent(t + 0.05))])
    assert got == [] and sc.level == "confirm" and sc.view().key_id == "wake"
    t, got = run_scan(sc, rest, 0.6, t, clicks=[(t + 0.2, ClickEvent(t + 0.2))])
    assert [k.id for k in got] == ["wake"]
    # timeout cancels
    sc2 = Scanner(ui); sc2.update(0.0, rest)
    t, _ = run_scan(sc2, rest, 0.5, 0.03)
    t, got = run_scan(sc2, rest, 0.3, t, clicks=[(t + 0.05, ClickEvent(t + 0.05))])
    assert sc2.level == "confirm"
    t, got = run_scan(sc2, rest, 2.6, t)
    assert got == [] and sc2.level != "confirm"


def test_debounce_sleep_wake_and_key_cycles():
    ui = UIConfig(scan_interval_s=0.5, scan_first_hold_s=0.0, scan_sleep_cycles=2, scan_key_cycles=1,
                  select_debounce_s=0.35)
    sc, layout = Scanner(ui), letters_layout()
    sc.update(0.0, layout)
    t, _ = run_scan(sc, layout, 0.6, 0.03)
    # two clicks 0.2 s apart count once
    t0 = t
    t, got = run_scan(sc, layout, 0.5, t, clicks=[(t0 + 0.05, ClickEvent(t0 + 0.05)), (t0 + 0.25, ClickEvent(t0 + 0.25))])
    assert sc.level == "key" and got == []
    # nothing pressed: one pass through the row returns to row scanning
    t, _ = run_scan(sc, layout, 0.5 * 12, t)
    assert sc.level in ("row", "pause") or sc.sleeping
    # idle for long: scanning goes to sleep, a click only wakes it
    t, _ = run_scan(sc, layout, 0.5 * 6 * 4, t)
    assert sc.sleeping and sc.view().sleeping
    t, got = run_scan(sc, layout, 0.2, t, clicks=[(t + 0.05, ClickEvent(t + 0.05))])
    assert not sc.sleeping and got == [] and sc.level == "row"


def test_step_scanning_needs_next_clicks():
    ui = UIConfig(scan_auto=False, scan_first_hold_s=0.0, scan_interval_s=0.5, scan_pause_after_select_s=0.2)
    sc, layout = Scanner(ui), letters_layout()
    sc.update(0.0, layout)
    t, _ = run_scan(sc, layout, 0.5, 0.03)
    assert sc.level == "row"
    t, _ = run_scan(sc, layout, 5.0, t)                   # time alone never advances it
    assert sc.row == 0 and not sc.sleeping
    t, _ = run_scan(sc, layout, 0.2, t, clicks=[(t + 0.05, ClickEvent(t + 0.05, "next"))])
    assert sc.row == 1


def test_layout_change_keeps_row_or_restarts():
    ui = UIConfig(scan_interval_s=1.0, scan_first_hold_s=0.0)
    sc = Scanner(ui)
    a = letters_layout()
    sc.update(0.0, a)
    t, _ = run_scan(sc, a, 2.5, 0.03)
    row_ids = [k.id for k in group_rows(a.keys)[sc.row]]
    b = build_layout(1280, 720, LayoutContext("letters", UIConfig(), ["the", "to"], [], 0, speaking=True), sig="L2")
    sc.update(t, b)                                       # SPEAK -> STOP: same rows, position kept
    assert [k.id for k in group_rows(b.keys)[sc.row]] == row_ids and sc.level == "row"
    c = build_layout(1280, 720, LayoutContext("phrases", UIConfig(), [], ["a"] * 4, 0), sig="P")
    sc.update(t + 0.1, c)
    assert sc.level == "pause"


def test_scan_interval_adjust_is_clamped():
    sc = Scanner(UIConfig())
    for _ in range(30):
        sc.adjust(+0.5)
    assert sc.interval == 4.0
    for _ in range(60):
        sc.adjust(-0.5)
    assert sc.interval == 0.4


# ---------------------------------------------------------------- full app in scanning mode
def sample(t, ear=0.3, x=640, y=360):
    return GazeSample(t, x, y, x, y, True, ear < CFG.ear_closed, True, "ok", True, ear)


class ScanUser:
    """Simulates a person who clicks (switch or blink) when the highlight reaches their target."""
    def __init__(self, app, ui, via="switch"):
        self.app, self.t, self.via = app, 0.0, via
        self.blink_until = -1.0
        self.last_click = -10.0

    def tick(self, click=False):
        ear = 0.05 if self.t < self.blink_until else 0.3
        if click:
            self.last_click = self.t
        if click and self.via == "switch":
            self.app.switch("select", self.t)
        elif click and self.via == "blink":
            self.blink_until = self.t + 0.6
        self.app.update(sample(self.t, ear))
        self.t += DT

    def wait(self, seconds):
        end = self.t + seconds
        while self.t < end:
            self.tick()

    def click_when(self, cond, timeout=40.0):
        end = self.t + timeout
        while self.t < end:
            if cond(self.app.scanner.view()) and self.t - self.last_click >= 0.45:     # human reaction time
                self.tick(click=True)
                if self.via == "blink":                       # let the blink finish before the next step
                    self.wait(0.8)
                return True
            self.tick()
        return False

    def pick(self, key_id):
        layout = self.app.layout
        key = layout.get(key_id)
        assert key is not None, key_id
        row_ok = lambda v: v.level == "row" and v.row_rect and v.row_rect[1] <= key.rect[1] and v.row_rect[3] >= key.rect[3]
        assert self.click_when(row_ok), f"row for {key_id}"
        assert self.click_when(lambda v: v.level == "key" and v.key_id == key_id), f"key {key_id}"


def make_app(via="switch", **kw):
    svc = FakeServices()
    ui = UIConfig(input_mode="scan", scan_interval_s=0.6, scan_first_hold_s=0.2, scan_pause_after_select_s=0.4, **kw)
    app = KeyboardApp(CFG, ui, services=svc, phrases=PhraseBook())
    return app, svc, ScanUser(app, ui, via)


@pytest.mark.parametrize("via", ["switch", "blink"])
def test_type_and_speak_by_scanning(via):
    app, svc, user = make_app(via)
    user.wait(0.5)
    user.pick("c104")              # h
    user.pick("c105")              # i
    assert app.state.text == "Hi"
    user.pick("speak")
    assert svc.spoken == ["Hi"]
    assert "scan_select" in svc.events


def test_sos_by_scanning_requires_confirmation():
    app, svc, user = make_app()
    user.wait(0.5)
    key = app.layout.get("sos")
    row_ok = lambda v: v.level == "row" and v.row_rect and v.row_rect[1] <= key.rect[1] <= v.row_rect[3]
    assert user.click_when(row_ok)
    assert user.click_when(lambda v: v.level == "key" and v.key_id == "sos")
    assert svc.sos_on == 0 and app.scanner.level == "confirm"          # one click is not enough
    user.wait(3.4)                                                      # no second click -> cancelled
    assert svc.sos_on == 0 and app.state.mode == "letters"
    user.wait(0.7)
    assert user.click_when(row_ok) and user.click_when(lambda v: v.level == "key" and v.key_id == "sos")
    assert user.click_when(lambda v: v.level == "confirm")
    assert svc.sos_on == 1 and app.state.mode == "alert"
    cancel = app.layout.get("cancel_alert")
    assert user.click_when(lambda v: v.level == "row")                  # single-key row ...
    assert user.click_when(lambda v: v.level == "confirm")             # ... then confirm
    assert svc.sos_off == 1 and app.state.mode == "letters"


def test_input_key_switches_modes_and_double_press_starts_scanning():
    app, svc, user = make_app()
    user.wait(0.5)
    user.pick("phrases")
    assert app.state.mode == "phrases" and app.layout.get("input").label == "GAZE"
    row_ok = lambda v: v.level == "row" and v.row_rect and v.row_rect[1] <= app.layout.get("input").rect[1] <= v.row_rect[3]
    assert user.click_when(row_ok) and user.click_when(lambda v: v.level == "key" and v.key_id == "input")
    assert user.click_when(lambda v: v.level == "confirm")
    assert app.input_mode == "dwell" and app.layout.get("input").label == "SCAN"
    # gaze mode: blinks and single switch presses do nothing; two quick presses start scanning
    t = user.t
    app.update(sample(t, 0.05)); app.update(sample(t + 0.8, 0.3))
    app.switch("select", t + 1.0); app.update(sample(t + 1.0))
    assert app.input_mode == "dwell" and app.toast[0].startswith("Press twice")
    app.switch("select", t + 1.5); app.update(sample(t + 1.5))
    assert app.input_mode == "scan"


def test_blink_in_gaze_mode_never_clicks_and_hover_hidden_in_scan_mode():
    ui = UIConfig()
    app = KeyboardApp(CFG, ui, services=FakeServices(), phrases=PhraseBook())
    k = app.layout.get("c97")
    t = 0.0
    for _ in range(20):
        app.update(sample(t, 0.05, 5, 5)); t += DT              # a deliberate-length blink, gaze on nothing
    for _ in range(10):
        app.update(sample(t, 0.3, 5, 5)); t += DT
    assert app.state.text == "" and app.input_mode == "dwell"
    app.update(sample(t, 0.3, *k.center)); t += DT
    assert app.dwell_view.active_id == "c97"                    # gaze mode: hovering a key is tracked
    app.set_input_mode("scan", t)
    app.update(sample(t, 0.3, *k.center))
    assert app.dwell_view.active_id is None                     # scan mode: no hover/dwell


def test_scan_mode_renders_highlights():
    app, svc, user = make_app()
    user.wait(1.0)
    row_img = app.render().copy()
    assert user.click_when(lambda v: v.level == "row")           # picks a row -> its first key is lit
    user.wait(0.1)
    assert app.scanner.view().level == "key"
    key_img = app.render()
    assert row_img.shape == key_img.shape == (720, 1280, 3) and not np.array_equal(row_img, key_img)
    v = app.scanner.view()
    x0, y0, x1, y1 = app.layout.get(v.key_id).rect
    amber = key_img[(y0 + y1) // 2, x0 + 3]
    assert amber[2] > amber[0]                                          # amber/orange tint on the lit key


def test_scan_step_adjust_via_caregiver_keys():
    app, svc, user = make_app()
    before = app.scanner.interval
    app.adjust_dwell(+0.1)
    assert app.scanner.interval == pytest.approx(before + 0.5)
    assert app.state.dwell_scale == 1.0                                 # dwell scale untouched


def test_mock_source_can_simulate_a_blink():
    import time
    src = MockGazeSource(CFG, lambda: (10, 10), fps=200)
    assert src.read().ear == 0.30
    src.blink(0.05)
    s = src.read()
    assert s.ear < CFG.ear_closed and s.blink
    time.sleep(0.08)
    assert src.read().ear == 0.30
