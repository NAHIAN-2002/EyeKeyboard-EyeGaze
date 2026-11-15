import numpy as np
import pytest

from config import GazeConfig, UIConfig
from gaze.tracker import GazeSample
from ui import (AlarmSound, BasicSuggester, DwellSelector, KeyboardApp, KeyboardState, LayoutContext,
                PhraseBook, build_layout)
from ui.layout import PHRASES_PER_PAGE, page_count
from ui.render import wrap_text

DT = 1 / 30
CFG = GazeConfig(screen_width=1280, screen_height=720)


class FakeServices:
    def __init__(self):
        self.spoken, self.sos_on, self.sos_off, self.events = [], 0, 0, []
        self.alarm = None

    def speak(self, text): self.spoken.append(text)
    def sos_start(self): self.sos_on += 1
    def sos_stop(self): self.sos_off += 1
    def on_event(self, name, data): self.events.append(name)


def sample(t, x, y, enabled=True, reason="ok"):
    return GazeSample(t, x, y, x, y, True, False, enabled, reason, True)


class Driver:
    """Feeds gaze samples to the app at 30 fps."""
    def __init__(self, app):
        self.app, self.t = app, 0.0

    def look(self, x, y, seconds, enabled=True, reason="ok"):
        end = self.t + seconds
        while self.t < end:
            self.app.update(sample(self.t, x, y, enabled, reason))
            self.t += DT

    def dwell(self, key_id, extra=0.15):
        k = self.app.layout.get(key_id)
        assert k is not None, f"no key {key_id} in mode {self.app.state.mode}"
        need = self.app.dwell.required(k, self.app.state.dwell_scale)
        self.look(*k.center, need + extra)
        self.look(5, 5, 0.5)                       # look away between selections
        return k


def make_app(**ui_kw):
    svc = FakeServices()
    return KeyboardApp(CFG, UIConfig(**ui_kw), services=svc, phrases=PhraseBook()), svc


# ---------------------------------------------------------------- layouts
@pytest.mark.parametrize("mode", ["letters", "symbols", "phrases", "rest", "alert"])
def test_layout_keys_inside_screen_unique_and_not_overlapping(mode):
    ctx = LayoutContext(mode, UIConfig(), ["the", "to", "and"], [f"phrase {i}" for i in range(20)], 0)
    for W, H in ((1280, 720), (1920, 1080), (800, 480)):
        L = build_layout(W, H, ctx)
        ids = [k.id for k in L.keys]
        assert len(ids) == len(set(ids))
        for k in L.keys:
            x0, y0, x1, y1 = k.rect
            assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
        for i, a in enumerate(L.keys):
            for b in L.keys[i + 1:]:
                assert a.rect[2] <= b.rect[0] or b.rect[2] <= a.rect[0] or a.rect[3] <= b.rect[1] or b.rect[3] <= a.rect[1], (a.id, b.id)


def test_safety_keys_always_reachable_and_deliberate():
    ui = UIConfig()
    for mode in ("letters", "symbols", "phrases", "rest"):
        L = build_layout(1280, 720, LayoutContext(mode, ui, [], ["a"] * 3, 0))
        assert L.get("sos").min_dwell_s >= ui.sos_dwell_s
    assert build_layout(1280, 720, LayoutContext("rest", ui)).get("wake").min_dwell_s >= ui.wake_dwell_s


def test_phrase_pages():
    ui = UIConfig()
    assert page_count(16) == 2 and page_count(12) == 1 and page_count(0) == 1
    L2 = build_layout(1280, 720, LayoutContext("phrases", ui, phrases=[f"p{i}" for i in range(16)], page=1))
    assert len([k for k in L2.keys if k.id.startswith("p") and k.id[1:].isdigit()]) == 4
    assert L2.get("prev") is not None and L2.get("next") is None
    assert L2.get("p0").action == f"phrase:{PHRASES_PER_PAGE}"


# ---------------------------------------------------------------- state
def test_state_typing_rules():
    s = KeyboardState(BasicSuggester(), UIConfig())
    for c in "hi":
        s.type_char(c)
    assert s.text == "Hi"                               # auto-capital at start
    s.space(); s.space()
    assert s.text == "Hi "                              # no double space
    s.type_char("."); assert s.text == "Hi. "            # punctuation hugs the word
    s.type_char("a"); assert s.text == "Hi. A"           # capital after sentence end
    s.backspace(); assert s.text == "Hi. "
    s.backspace(); assert s.text == "Hi"                  # '. ' removed as a unit
    s.type_char("."); assert s.text == "Hi. "
    s.clear(); assert s.text == ""
    s.undo(); assert s.text == "Hi. "


def test_state_delete_word_and_suggestions():
    s = KeyboardState(BasicSuggester(), UIConfig())
    for c in "need wat":
        s.type_char(c) if c != " " else s.space()
    assert s.text == "Need wat" and "water" in s.suggestions
    s.accept_suggestion(s.suggestions.index("water"))
    assert s.text == "Need water "
    s.delete_word(); assert s.text == "Need "
    s.delete_word(); assert s.text == ""
    s.type_char("."); assert s.text == ""               # never starts with punctuation


def test_suggester_learns_from_spoken_text():
    sg = BasicSuggester()
    base = sg.suggest("w", 5)
    sg.learn("wobble wobble")
    assert sg.suggest("wo", 5)[0] == "wobble" and "wobble" not in base


# ---------------------------------------------------------------- dwell
def test_dwell_fires_once_and_needs_full_time():
    app, _ = make_app()
    d = Driver(app)
    k = app.layout.get("c97")                           # 'a'
    d.look(*k.center, 0.8)
    assert app.state.text == ""
    d.look(*k.center, 0.5)
    assert app.state.text == "A"
    d.look(*k.center, 3.0)                              # staying does not repeat
    assert app.state.text == "A"


def test_dwell_ignores_short_glance_but_switches_on_real_move():
    app, _ = make_app()
    d = Driver(app)
    a, b = app.layout.get("c97"), app.layout.get("c115")
    d.look(*a.center, 0.6)
    d.look(*b.center, 0.15)                             # short glance away (< grace)
    d.look(*a.center, 0.6)                              # progress was kept -> fires
    assert app.state.text == "A"
    d.look(*b.center, 0.5)                              # real move: progress restarts
    assert app.state.text == "A"
    d.look(*b.center, 0.8)
    assert app.state.text == "As"


def test_dwell_resets_when_input_paused():
    app, _ = make_app()
    d = Driver(app)
    k = app.layout.get("c97")
    d.look(*k.center, 0.8)
    d.look(*k.center, 2.0, enabled=False, reason="off_screen")
    d.look(*k.center, 0.5)
    assert app.state.text == ""                         # nothing fired while paused, progress restarted


def test_backspace_repeats_while_held():
    app, _ = make_app()
    d = Driver(app)
    for ch in "abcd":
        d.dwell(f"c{ord(ch)}")
    assert app.state.text == "Abcd"
    k = app.layout.get("back")
    d.look(*k.center, 1.0 + 0.1 + 2 * 0.6 + 0.05)       # first fire + two repeats
    assert len(app.state.text) <= 1


def test_selector_unit_scale_and_min_dwell():
    sel = DwellSelector(UIConfig())
    L = build_layout(1280, 720, LayoutContext("letters", UIConfig()))
    assert sel.required(L.get("c97"), 0.5) == pytest.approx(0.5)
    assert sel.required(L.get("sos"), 0.5) >= 2.5       # "faster" setting cannot shorten SOS


# ---------------------------------------------------------------- app flows
def test_type_and_speak():
    app, svc = make_app()
    d = Driver(app)
    for ch in "hi":
        d.dwell(f"c{ord(ch)}")
    d.dwell("speak")
    assert svc.spoken == ["Hi"] and app.state.text == "Hi"
    app2, svc2 = make_app()
    Driver(app2).dwell("speak")
    assert svc2.spoken == []                            # nothing typed -> nothing spoken


def test_suggestion_slot_and_symbols_mode():
    app, _ = make_app()
    d = Driver(app)
    d.dwell("c116")                                     # 't'
    assert app.state.suggestions
    word = app.state.suggestions[0]
    d.dwell("s0")
    assert app.state.text == word.capitalize() + " " or app.state.text.startswith("T")
    d.dwell("toggle")
    assert app.state.mode == "symbols"
    d.dwell("c49")                                      # '1'
    assert app.state.text.rstrip().endswith("1")
    d.dwell("toggle")
    assert app.state.mode == "letters"


def test_quick_phrases_speak_and_paging():
    app, svc = make_app()
    d = Driver(app)
    d.dwell("phrases")
    assert app.state.mode == "phrases"
    d.dwell("p4")                                       # "Help me" is index 4
    assert svc.spoken == ["Help me"]
    d.dwell("next")
    assert app.state.page == 1
    d.dwell("p0")
    assert svc.spoken[-1] == "Please adjust my position"
    d.dwell("back_kb")
    assert app.state.mode == "letters"


def test_rest_mode_blocks_typing_until_wake():
    app, svc = make_app()
    d = Driver(app)
    d.dwell("rest")
    assert app.state.mode == "rest"
    d.look(640, 100, 2.0)                               # looking around does nothing
    assert app.state.text == "" and app.state.mode == "rest"
    wk = app.layout.get("wake")
    d.look(*wk.center, 2.0)
    assert app.state.mode == "rest"                     # 3 s needed
    d.look(*wk.center, 1.2)
    assert app.state.mode == "letters"


def test_sos_alert_and_cancel():
    app, svc = make_app()
    d = Driver(app)
    sos = app.layout.get("sos")
    d.look(*sos.center, 1.5)
    assert svc.sos_on == 0                              # too short: no accidental alarm
    d.look(5, 5, 0.5)
    d.look(*sos.center, 2.8)
    assert svc.sos_on == 1 and app.state.mode == "alert"
    cancel = app.layout.get("cancel_alert")
    d.look(*cancel.center, 2.3)
    assert svc.sos_off == 1 and app.state.mode == "letters"
    assert "sos" in svc.events and "sos_cancel" in svc.events


def test_sos_reachable_from_rest():
    app, svc = make_app()
    d = Driver(app)
    d.dwell("rest")
    d.look(*app.layout.get("sos").center, 2.8)
    assert svc.sos_on == 1


def test_auto_rest_after_inactivity():
    app, _ = make_app(auto_rest_s=5.0)
    d = Driver(app)
    d.look(5, 5, 4.0)
    assert app.state.mode == "letters"
    d.look(5, 5, 2.0)
    assert app.state.mode == "rest"


def test_dwell_speed_adjustment_is_clamped():
    app, _ = make_app()
    for _ in range(50):
        app.adjust_dwell(+0.5)
    assert app.state.dwell_scale == 3.0
    for _ in range(50):
        app.adjust_dwell(-0.5)
    assert app.state.dwell_scale == 0.5


# ---------------------------------------------------------------- rendering / misc
def test_render_every_mode_and_paused_overlay():
    app, _ = make_app()
    d = Driver(app)
    for mode in ("letters", "symbols", "phrases", "rest", "alert"):
        app.state.set_mode(mode)
        d.look(300, 300, 0.3)
        img = app.render()
        assert img.shape == (720, 1280, 3) and img.dtype == np.uint8 and img.std() > 5
    app.state.set_mode("letters")
    d.look(300, 300, 0.1)
    normal = app.render()
    d.look(300, 300, 0.1, enabled=False, reason="off_screen")
    paused = app.render()
    assert paused.mean() < normal.mean()                # dimmed overlay while paused


def test_render_shows_dwell_progress():
    app, _ = make_app()
    d = Driver(app)
    k = app.layout.get("c97")
    d.look(*k.center, 0.1)
    before = app.render().copy()
    d.look(*k.center, 0.5)
    after = app.render()
    x0, y0, x1, y1 = k.rect
    assert not np.array_equal(before[y0:y1, x0:x1], after[y0:y1, x0:x1])


def test_wrap_text():
    lines = wrap_text("one two three four five six seven", 200, 1.0, 2)
    assert len(lines) > 1 and " ".join(lines) == "one two three four five six seven"


def test_phrasebook_roundtrip_and_bad_file(tmp_path):
    pb = PhraseBook(["a", "b"])
    pb.add("c"); pb.add("c"); pb.remove("a")
    path = tmp_path / "p.json"
    pb.save(path)
    assert PhraseBook.load(path).phrases == ["b", "c"]
    path.write_text("{not json")
    assert len(PhraseBook.load(path)) > 5               # falls back to defaults
    assert len(PhraseBook.load(tmp_path / "missing.json")) > 5


def test_alarm_sound_start_stop():
    import time
    beeps = []
    a = AlarmSound(beep=lambda: beeps.append(1), interval=0.01)
    a.start(); time.sleep(0.12); a.stop()
    n = len(beeps)
    assert n >= 3 and not a.running
    time.sleep(0.05)
    assert len(beeps) == n
