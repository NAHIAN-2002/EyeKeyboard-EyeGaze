import json

import pytest

from config import GazeConfig, UIConfig
from evaluation import (EventLogger, StudySession, aggregate, compute_metrics, error_rate, export_csv,
                        format_summary, list_sessions, load_events, msd, wpm)
from evaluation.study import STUDY_PHRASES, load_phrases
from gaze.tracker import GazeSample
from ui import KeyboardApp, KeyboardState, PhraseBook, BasicSuggester

from test_ui import Driver, FakeServices

CFG = GazeConfig(screen_width=1280, screen_height=720)


def ev(name, t, **kw):
    return {"event": name, "t": t, **kw}


def key(t, action, **kw):
    return ev("key", t, id="x", action=action, **kw)


# ---------------------------------------------------------------- basic measures
def test_msd_error_rate_and_wpm():
    assert msd("kitten", "sitting") == 3 and msd("", "abc") == 3 and msd("abc", "abc") == 0
    assert error_rate("hello", "hello") == 0 and error_rate("abc", "xyz") == 1.0 and error_rate("", "") == 0
    assert error_rate("abcd", "abxd") == pytest.approx(0.25)
    assert wpm(31, 60) == pytest.approx(6.0)                  # (31-1)/5 words in a minute
    assert wpm(1, 10) is None and wpm(10, 0) is None


def test_pronoun_i_is_capitalised_when_the_word_is_finished():
    s = KeyboardState(BasicSuggester(), UIConfig())
    for c in "can":
        s.type_char(c)
    s.space(); s.type_char("i"); s.space()
    assert s.text == "Can I "
    s.type_char("i"); s.type_char("'"); s.type_char("m"); s.type_char(".")
    assert s.text == "Can I I'm. "
    s.clear()
    for c in "bring":
        s.type_char(c)
    s.space(); s.type_char("i"); assert s.text == "Bring i"        # not finished yet


# ---------------------------------------------------------------- metrics from synthetic logs
def synthetic_session():
    return [
        ev("session_start", 100.0, input_mode="dwell"),
        ev("tracking", 101.0, enabled=False, reason="off_screen"), ev("tracking", 103.0, enabled=True, reason="ok"),
        # sentence 1: "Hi there" (8 chars) typed with 7 key presses incl. one suggestion pick and one correction
        key(110.0, "char:h"), key(112.0, "char:i"), key(114.0, "space"), key(116.0, "char:x"), key(118.0, "back"),
        key(120.0, "suggest:0"), ev("suggestion", 120.0, kind="word", chars=5),
        key(122.0, "char:z"),
        ev("speak", 130.0, source="typed", chars=8), key(130.0, "speak"),
        # an abandoned line
        key(135.0, "char:q"), key(136.0, "char:w"), key(137.0, "clear"),
        # a quick phrase and a repeat
        key(140.0, "mode:phrases"), ev("speak", 142.0, source="phrase", chars=7), key(142.0, "phrase:3"),
        ev("speak", 144.0, source="repeat", chars=7), key(144.0, "repeat"),
        # rest for 20 s
        ev("rest", 150.0), ev("wake", 170.0),
        ev("input_mode", 175.0, mode="scan"), ev("scan_select", 176.0, id="c104"),
        ev("sos", 180.0), ev("speech_error", 181.0, error="boom"),
        ev("session_end", 200.0),
    ]


def test_compute_metrics_from_synthetic_events():
    m = compute_metrics(synthetic_session())
    s = m["session"]
    assert s["duration_s"] == 100 and s["rest_s"] == 20 and s["active_s"] == 80
    assert s["gaze_paused_s"] == 2 and s["gaze_availability"] == pytest.approx(0.975)
    assert s["mode_seconds"] == {"dwell": 75.0, "scan": 25.0}
    t = m["typing"]
    assert t["sentences"] == 1 and t["chars"] == 8 and t["key_presses"] == 7
    assert t["wpm"] == pytest.approx(((8 - 1) / 5) / (20 / 60), abs=0.01)         # 20 s from first key to SPEAK
    assert t["kspc"] == pytest.approx(7 / 8, abs=1e-3) and t["ksr"] == pytest.approx(1 / 8, abs=1e-3)
    assert t["correction_rate"] == pytest.approx(1 / 7, abs=1e-3)
    u = m["usage"]
    assert u["quick_phrase_uses"] == 1 and u["quick_phrase_chars"] == 7 and u["repeats"] == 1
    assert u["abandoned_lines"] == 1 and u["wasted_key_presses"] == 3
    assert u["suggestion_picks"]["word"] == 1 and u["scan_selects"] == 1 and u["sos_alarms"] == 1
    assert u["speech_errors"] == 1 and u["key_presses"]["char"] == 6 and u["key_presses"]["back"] == 1
    assert m["sentences"][0]["picks"] == 1
    text = format_summary(m)
    assert "WPM" in text and "keystrokes saved: 12%" in text and "Quick phrases: 1" in text


def test_metrics_handle_empty_and_open_intervals():
    assert compute_metrics([]) == {"empty": True}
    assert compute_metrics([{"bad": 1}]) == {"empty": True}
    m = compute_metrics([ev("session_start", 0.0), ev("rest", 10.0), ev("tracking", 20.0, enabled=False),
                         ev("session_end", 50.0)])
    assert m["session"]["rest_s"] == 40 and m["session"]["gaze_paused_s"] == 30       # still open at the end
    assert m["typing"] == {"sentences": 0} and "none yet" in format_summary(m)


def test_study_metrics_and_aggregate():
    items = [ev("study_item", 10.0, chars=10, typed_chars=10, msd=0, denominator=10, seconds=30.0, ks=14),
             ev("study_item", 50.0, chars=10, typed_chars=9, msd=2, denominator=10, seconds=30.0, ks=12)]
    a = compute_metrics([ev("session_start", 0.0)] + items + [ev("session_end", 60.0)])
    st = a["study"]
    assert st["items"] == 2 and st["error_rate"] == pytest.approx(0.1) and st["kspc"] == pytest.approx(1.3)
    assert st["wpm"] == pytest.approx(((20 - 2) / 5) / 1.0, abs=0.01)
    both = aggregate([a, compute_metrics(synthetic_session())])
    assert both["sessions"] == 2 and both["study"]["items"] == 2 and both["typing"]["sentences"] == 1
    assert aggregate([{"empty": True}]) == {"empty": True}


def test_export_csv(tmp_path):
    out = tmp_path / "r.csv"
    export_csv(out, [("s1", compute_metrics(synthetic_session()))])
    rows = out.read_text().splitlines()
    assert rows[0].startswith("session,type,chars") and rows[1].startswith("s1,sentence,8,7,1,1,20.0")


# ---------------------------------------------------------------- logger
def test_logger_writes_events_without_text_by_default(tmp_path):
    lg = EventLogger(tmp_path, label="p1", header={"input_mode": "dwell"}, mono=lambda: 5.0)
    lg.log("speak", {"t": 1.0, "source": "typed", "text": "my secret sentence"})
    lg.log("study_item", {"t": 2.0, "target": "abc", "typed": "abd", "msd": 1})
    lg.log("key", {"t": 3.0, "action": "char:a", "nested": {"a": 1}})
    lg.log("speech_error", {"error": "x" * 500})
    lg.close()
    lines = [json.loads(l) for l in lg.path.read_text().splitlines()]
    assert [l["event"] for l in lines] == ["session_start", "speak", "study_item", "key", "speech_error", "session_end"]
    assert lines[0]["label"] == "p1" and lines[0]["log_text"] is False and lines[0]["input_mode"] == "dwell"
    assert lines[1]["chars"] == 18 and "text" not in lines[1] and "secret" not in lg.path.read_text()
    assert lines[2]["target_chars"] == 3 and lines[2]["typed_chars"] == 3 and "typed" not in lines[2]
    assert isinstance(lines[3]["nested"], str) and len(lines[4]["error"]) == 120
    assert lines[4]["t"] == 5.0                                   # missing t -> now


def test_logger_can_keep_text_when_asked_and_prunes_old_sessions(tmp_path):
    lg = EventLogger(tmp_path, log_text=True)
    lg.log("speak", {"source": "typed", "text": "hello"})
    lg.close()
    assert "hello" in lg.path.read_text()
    for i in range(5):
        (tmp_path / f"session_2020010{i}_000000.jsonl").write_text("")
    EventLogger(tmp_path, keep_sessions=3).close()
    assert len(list_sessions(tmp_path)) == 3


def test_logger_survives_disk_problems_and_bad_files(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    lg = EventLogger(blocked / "sub")                             # cannot create the folder
    lg.log("key", {"t": 1.0}); lg.close()
    assert lg.failed
    good = EventLogger(tmp_path / "ok")
    good._f.close()
    good.log("key", {"t": 1.0})                                   # write to a closed file: no exception
    assert good.failed
    p = tmp_path / "bad.jsonl"
    p.write_text('{"event":"a","t":1}\nnot json\n{"event":"b"}\n{"event":"c","t":3}\n')
    assert [e["event"] for e in load_events(p)] == ["a", "c"]
    assert load_events(tmp_path / "missing.jsonl") == []


# ---------------------------------------------------------------- study session
def test_study_session_scoring_and_order(tmp_path):
    a = StudySession(count=5, seed=1)
    b = StudySession(count=5, seed=1)
    assert a.phrases == b.phrases and len(a.phrases) == 5 and set(a.phrases) <= set(STUDY_PHRASES)
    s = StudySession(["Hi.", "No."], count=9, shuffle=False)
    assert s.phrases == ["Hi.", "No."] and s.banner() == "Type (1/2): Hi."
    s.start(0.0); s.note_key(10.0); s.note_key(12.0)
    r = s.submit("Hi.", 25.0, keystrokes=3)
    assert r["msd"] == 0 and r["seconds"] == 15.0 and r["ks"] == 3 and s.current == "No."
    s.note_key(30.0)
    r = s.submit("Np.", 40.0, 4)
    assert r["msd"] == 1 and r["error_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert s.finished and "complete" in s.banner() and s.done == 2
    with pytest.raises(RuntimeError):
        s.submit("x", 50.0, 1)
    f = tmp_path / "p.txt"
    f.write_text("One.\n\n  Two.  \n")
    assert load_phrases(f) == ["One.", "Two."]
    f.write_text("\n \n")
    with pytest.raises(ValueError):
        load_phrases(f)


# ---------------------------------------------------------------- keyboard + logger together
def sample(t, enabled=True):
    return GazeSample(t, 5, 5, 5, 5, True, False, enabled, "ok" if enabled else "off_screen", True, 0.3)


def make_app(tmp_path, **kw):
    app = KeyboardApp(CFG, UIConfig(), services=FakeServices(), phrases=PhraseBook(), **kw)
    lg = EventLogger(tmp_path, mono=lambda: 0.0)
    app.add_observer(lg.log)
    return app, lg, Driver(app)


def test_keyboard_session_produces_metrics(tmp_path):
    app, lg, d = make_app(tmp_path)
    for ch in "hi":
        d.dwell(f"c{ord(ch)}")
    d.dwell("speak")
    d.dwell("phrases"); d.dwell("p0"); d.dwell("repeat")
    app.update(sample(d.t, enabled=False)); app.update(sample(d.t + 2.0, enabled=True))
    lg.close()
    m = compute_metrics(load_events(lg.path))
    t = m["typing"]
    assert t["sentences"] == 1 and t["chars"] == 2 and t["key_presses"] == 2 and t["ksr"] == pytest.approx(0.0)
    assert m["usage"]["quick_phrase_uses"] == 1 and m["usage"]["repeats"] == 1
    assert m["session"]["gaze_paused_s"] >= 1.9
    assert "secret" not in lg.path.read_text() and '"text"' not in lg.path.read_text()


def test_study_mode_in_the_keyboard(tmp_path):
    app, lg, d = make_app(tmp_path)
    app.start_study(StudySession(["Hi.", "No."], count=2, shuffle=False), now=d.t)
    assert app.state.banner == "Type (1/2): Hi."
    d.dwell("speak")                                              # nothing typed yet
    assert app.toast[0].startswith("Type the phrase first") and app.services.spoken == []
    for ch in "hi.":
        d.dwell(f"c{ord(ch)}")
    d.dwell("speak")
    assert app.state.text == "" and app.state.banner == "Type (2/2): No." and app.services.spoken == []
    for ch in "np.":
        d.dwell(f"c{ord(ch)}")
    d.dwell("speak")
    assert app.study.finished and app.state.banner.startswith("Study complete")
    r = app.study.results
    assert r[0]["msd"] == 0 and r[0]["ks"] == 3 and r[1]["msd"] == 1
    lg.close()
    m = compute_metrics(load_events(lg.path))
    assert m["study"]["items"] == 2 and m["study"]["error_rate"] == pytest.approx(1 / 6, abs=1e-3)
    assert "Hi." not in lg.path.read_text()                       # target text is not logged by default


def test_study_banner_is_drawn():
    app = KeyboardApp(CFG, UIConfig(), services=FakeServices(), phrases=PhraseBook())
    d = Driver(app)
    d.look(5, 5, 0.1)
    plain = app.render().copy()
    app.start_study(StudySession(["Hello there."], shuffle=False), now=d.t)
    d.look(5, 5, 0.1)
    with_banner = app.render()
    x0, y0, x1, y1 = app.layout.text_rect
    assert not (plain[y0:y1, x0:x1] == with_banner[y0:y1, x0:x1]).all()


def test_speech_errors_reach_the_logger_through_services(tmp_path):
    from speech import SpeechServices, SpeechSettings
    from test_speech import FakeBackend, wait_for
    svc = SpeechServices([FakeBackend("system", fail=True)], SpeechSettings())
    app = KeyboardApp(CFG, UIConfig(), services=svc, phrases=PhraseBook())
    seen = []
    app.add_observer(lambda n, data: seen.append(n))
    try:
        svc.speak("hello")
        assert wait_for(lambda: "speech_error" in seen)
        app._emit("rest", t=1.0)
        assert seen.count("rest") == 1                            # no duplicates when services forward events
    finally:
        app.close()
