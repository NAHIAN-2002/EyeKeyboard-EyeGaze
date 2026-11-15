import threading
import time
import wave

import numpy as np
import pytest

from common import Voice
from config import GazeConfig, UIConfig
from speech import (PREVIEW_TEXT, Pyttsx3Backend, SpeechServices, SpeechSettings, VoiceStore, XTTSBackend)
from speech.audio import (load_audio, prepare_reference_audio, resample, trim_silence, write_wav)
from ui import KeyboardApp, PhraseBook

from test_ui import Driver, sample


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.005)
    return False


def speechlike(seconds, sr, pad=0.5):
    """Voiced-looking test signal: harmonics with syllable-like amplitude modulation, silence padded."""
    t = np.arange(int(seconds * sr)) / sr
    env = 0.5 * (1 + np.sin(2 * np.pi * 3.0 * t))
    x = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 6)) * env * 0.3
    z = np.zeros(int(pad * sr))
    return np.concatenate([z, x, z]).astype(np.float32)


def write_pcm(path, x, sr, width=2, channels=1):
    x = np.clip(x, -1, 1)
    if width == 2:
        raw = (x * 32767).astype("<i2")
    elif width == 3:
        v = (x * 8388607).astype(np.int32)
        raw = np.stack([(v & 0xFF), (v >> 8) & 0xFF, (v >> 16) & 0xFF], axis=1).astype(np.uint8)
    raw = np.repeat(raw[:, None], channels, axis=1) if channels > 1 else raw[:, None]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels); w.setsampwidth(width); w.setframerate(sr)
        w.writeframes(raw.tobytes())


# ---------------------------------------------------------------- audio helpers
def test_load_audio_formats(tmp_path):
    x = speechlike(1.0, 16000)
    for width, ch in ((2, 1), (2, 2), (3, 1)):
        p = tmp_path / f"a{width}{ch}.wav"
        write_pcm(p, x, 16000, width, ch)
        y, sr = load_audio(p)
        assert sr == 16000 and y.ndim == 1 and len(y) == len(x)
        assert np.max(np.abs(y - x)) < 1e-3
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "missing.wav")
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not audio")
    with pytest.raises(RuntimeError):
        load_audio(bad)


def test_resample_and_trim():
    x = speechlike(1.0, 44100)
    y = resample(x, 44100, 24000)
    assert abs(len(y) - len(x) * 24000 / 44100) < 3
    assert resample(x, 44100, 44100) is x or np.array_equal(resample(x, 44100, 44100), x)
    t = trim_silence(speechlike(1.0, 24000, pad=1.0), 24000)
    assert 1.0 * 24000 <= len(t) <= 1.4 * 24000          # padding mostly removed (keeps a short margin)
    assert len(trim_silence(np.zeros(24000, np.float32), 24000)) == 0


def test_prepare_reference_audio(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    write_pcm(a, speechlike(5.0, 44100), 44100, 2, 2)
    write_pcm(b, speechlike(4.0, 16000), 16000)
    out = tmp_path / "out"; out.mkdir()
    names, total = prepare_reference_audio([a, b], out)
    assert len(names) == 2 and 8.5 < total < 10.5
    y, sr = load_audio(out / names[0])
    assert sr == 24000 and np.max(np.abs(y)) > 0.9
    with pytest.raises(ValueError, match="at least"):
        prepare_reference_audio([b], out)                   # only ~4 s
    silent = tmp_path / "s.wav"; write_pcm(silent, np.zeros(48000, np.float32), 16000)
    with pytest.raises(ValueError, match="No usable"):
        prepare_reference_audio([silent, tmp_path / "nope.wav"], out)


# ---------------------------------------------------------------- voice profiles
def make_wav(tmp_path, name="rec.wav", seconds=8.0, sr=16000):
    p = tmp_path / name
    write_pcm(p, speechlike(seconds, sr), sr)
    return p


def test_voice_store_lifecycle_and_consent(tmp_path):
    store = VoiceStore(tmp_path / "voices")
    rec = make_wav(tmp_path)
    with pytest.raises(PermissionError):
        store.create("Dad", [rec])
    assert store.list() == []
    p = store.create("My Voice!", [rec], consent_confirmed=True, consent_note="own voice")
    assert p.id == "my-voice" and p.consent["confirmed"] and p.ref_seconds > 6
    assert all(f.exists() for f in store.ref_paths(p))
    p2 = store.create("My Voice!", [rec], consent_confirmed=True)
    assert p2.id == "my-voice-2"
    assert [x.id for x in store.list()] == ["my-voice", "my-voice-2"]
    assert store.get("my-voice").name == "My Voice!"
    assert store.get("../etc") is None and store.get("") is None and store.get("nope") is None
    assert store.delete("my-voice") and not store.delete("my-voice") and not store.delete("../x")
    assert [x.id for x in store.list()] == ["my-voice-2"]


def test_voice_store_failures_leave_nothing_behind(tmp_path):
    store = VoiceStore(tmp_path / "voices")
    short = make_wav(tmp_path, seconds=2.0)
    with pytest.raises(ValueError):
        store.create("x", [short], consent_confirmed=True)
    with pytest.raises(ValueError):
        store.create("x", [make_wav(tmp_path)], language="not a lang!", consent_confirmed=True)
    with pytest.raises(ValueError):
        store.create("  ", [short], consent_confirmed=True)
    assert store.list() == [] and not [p for p in (tmp_path / "voices").iterdir()]


def test_settings_roundtrip_and_corruption(tmp_path):
    path = tmp_path / "s.json"
    SpeechSettings("clone:x", 200).save(path)
    s = SpeechSettings.load(path)
    assert (s.voice_id, s.rate_wpm) == ("clone:x", 200)
    path.write_text('{"rate_wpm": 9999}')
    assert SpeechSettings.load(path).rate_wpm == 300
    path.write_text("garbage")
    assert SpeechSettings.load(path) == SpeechSettings()
    assert SpeechSettings.load(tmp_path / "none.json") == SpeechSettings()


def test_voice_short_names():
    assert Voice("1", "Microsoft David Desktop - English (United States)").short_name == "David"
    assert Voice("2", "Alex").short_name == "Alex"
    assert Voice("3", "Dad", kind="cloned").short_name == "Dad (my voice)"


# ---------------------------------------------------------------- system backend (worker processes)
import json as _json
import sys as _sys
from pathlib import Path as _Path

FAKE = str(_Path(__file__).with_name("fake_say_worker.py"))


def fake_backend(*args, **kw):
    return Pyttsx3Backend(worker_cmd=[_sys.executable, FAKE, *args], **kw)


def test_system_backend_lists_voices_and_uses_a_fresh_worker_per_utterance(tmp_path):
    log = tmp_path / "spoken.jsonl"
    b = fake_backend("--speak-seconds", "0.1", "--log", str(log))
    try:
        voices = b.list_voices()
        assert [v.id for v in voices] == ["sys:v1", "sys:v2"] and voices[0].language == "en"
        assert voices[1].short_name == "Zira"
        notes = []
        for text in ("one", "two", "three"):
            b.speak(text, "sys:v2", 150, threading.Event(), notes.append)
        rows = [_json.loads(l) for l in log.read_text(encoding="utf-8").splitlines()]
        assert [r["text"] for r in rows] == ["one", "two", "three"]
        assert all(r["voice"] == "v2" and r["rate"] == 150 for r in rows)
        assert len({r["pid"] for r in rows}) == 3              # every sentence used a brand-new process
        assert notes == ["speaking"] * 3
        assert b.spawned == 4                                  # 3 used + 1 warm spare
    finally:
        b.close()


def test_system_backend_handles_non_ascii_text(tmp_path):
    log = tmp_path / "s.jsonl"
    b = fake_backend("--speak-seconds", "0.05", "--log", str(log))
    try:
        b.speak("caf\u00e9 \u00f1 \u4f60\u597d \u0986\u09ae\u09bf", None, 170, threading.Event())
        assert _json.loads(log.read_text(encoding="utf-8").splitlines()[0])["text"] == "caf\u00e9 \u00f1 \u4f60\u597d \u0986\u09ae\u09bf"
    finally:
        b.close()


def test_system_backend_stop_is_instant_from_another_thread():
    b = fake_backend("--speak-seconds", "20")
    try:
        cancel = threading.Event()
        t0 = time.time()
        done = threading.Thread(target=lambda: b.speak("a very long sentence", None, 170, cancel))
        done.start()
        time.sleep(0.8)                                        # let it start speaking
        b.stop()
        cancel.set()
        done.join(3)
        assert not done.is_alive() and time.time() - t0 < 5
    finally:
        b.close()


def test_system_backend_cancel_event_stops_speech_and_next_speech_still_works(tmp_path):
    log = tmp_path / "s.jsonl"
    b = fake_backend("--speak-seconds", "20", "--log", str(log))
    try:
        cancel = threading.Event()
        th = threading.Thread(target=lambda: b.speak("long one", None, 170, cancel))
        th.start()
        time.sleep(0.8)
        cancel.set()
        th.join(3)
        assert not th.is_alive()
        fast = fake_backend("--speak-seconds", "0.05", "--log", str(log))
        try:
            fast.speak("next one", None, 170, threading.Event())
        finally:
            fast.close()
        assert "next one" in log.read_text(encoding="utf-8")
    finally:
        b.close()


def test_system_backend_errors_are_reported_clearly():
    b = fake_backend("--fail")
    try:
        with pytest.raises(RuntimeError, match="voice exploded"):
            b.speak("hello", None, 170, threading.Event())
    finally:
        b.close()
    b = fake_backend("--startup-error")
    try:
        with pytest.raises(RuntimeError, match="no engine"):
            b.speak("hello", None, 170, threading.Event())
    finally:
        b.close()
    b = fake_backend("--no-ready", ready_timeout=0.6)
    try:
        with pytest.raises(RuntimeError, match="did not start"):
            b.speak("hello", None, 170, threading.Event())
    finally:
        b.close()
    b = fake_backend("--speak-seconds", "20", base_timeout=0.3)
    try:
        t0 = time.time()
        with pytest.raises(RuntimeError, match="timed out"):
            b.speak("hi", None, 170, threading.Event())
        assert time.time() - t0 < 5
    finally:
        b.close()


def test_system_backend_close_kills_the_spare_worker():
    b = fake_backend()
    b.list_voices()
    warm = b._warm
    assert warm is not None and warm.alive()
    b.close()
    assert not warm.alive()


def test_service_recovers_after_a_failed_utterance(tmp_path):
    """The bug seen on Windows: after the first utterance, later speech and the SPEAK button stopped working."""
    log = tmp_path / "s.jsonl"
    b = fake_backend("--speak-seconds", "0.1", "--log", str(log))
    svc = SpeechServices([b], SpeechSettings(), tmp_path / "set.json", error_log=tmp_path / "err.log")
    try:
        for text in ("first", "second", "third"):
            svc.speak(text)
            assert wait_for(lambda: svc.is_speaking(), 1.0)
            assert wait_for(lambda: not svc.is_speaking(), 5.0)
        assert [_json.loads(l)["text"] for l in log.read_text(encoding="utf-8").splitlines()] == ["first", "second", "third"]
        assert svc.pop_error() == ""
    finally:
        svc.close()
    bad = fake_backend("--fail")
    svc = SpeechServices([bad], SpeechSettings(), tmp_path / "set2.json", error_log=tmp_path / "err.log")
    try:
        svc.speak("x")
        assert wait_for(lambda: not svc.is_speaking() and svc._last_error, 5.0)
        assert "voice exploded" in (tmp_path / "err.log").read_text() and "x" not in (tmp_path / "err.log").read_text().split("voice")[0][-3:]
    finally:
        svc.close()


def test_real_worker_lists_voices_and_speaks_if_pyttsx3_is_installed():
    b = Pyttsx3Backend()
    if not b.available():
        pytest.skip("pyttsx3 not installed")
    try:
        try:
            voices = b.list_voices()
        except Exception:
            pytest.skip("no system speech engine on this machine")
        assert voices and all(v.id.startswith("sys:") for v in voices)
        for _ in range(3):                                      # repeated speech must keep working
            b.speak("hi", voices[0].id, 200, threading.Event())
    finally:
        b.close()


# ---------------------------------------------------------------- cloned backend (fake model)
class FakePlayer:
    def __init__(self): self.played, self.stops = [], 0
    def play(self, samples, sr, cancel): self.played.append((len(samples), sr))
    def stop(self): self.stops += 1


def make_clone(tmp_path):
    store = VoiceStore(tmp_path / "voices")
    prof = store.create("Dad", [make_wav(tmp_path)], consent_confirmed=True)
    calls = []
    def gen(text, refs, lang, speed):
        calls.append((text, lang, speed, [r.name for r in refs]))
        return np.full(2400, 0.1, np.float32), 24000
    return store, prof, calls, XTTSBackend(store, player=FakePlayer(), generate_fn=gen)


def test_clone_backend_speaks_and_caches_only_quick_phrases(tmp_path):
    store, prof, calls, b = make_clone(tmp_path)
    vid = f"clone:{prof.id}"
    assert [v.id for v in b.list_voices()] == [vid] and b.available()
    notes = []
    b.speak("private sentence", vid, 170, threading.Event(), notes.append)
    assert notes == ["preparing", "speaking"] and b.player.played == [(2400, 24000)]
    b.speak("private sentence", vid, 170, threading.Event())
    assert len(calls) == 2                                   # typed text is regenerated, never cached
    assert not list(store.cache_dir(prof.id).glob("*.wav"))  # nothing written to disk

    b._cacheable.add("Help me")
    b.speak("Help me", vid, 170, threading.Event())
    n = len(calls)
    notes.clear()
    b.speak("Help me", vid, 170, threading.Event(), notes.append)
    assert len(calls) == n and notes == ["speaking"]         # served from cache, instantly
    assert len(list(store.cache_dir(prof.id).glob("*.wav"))) == 1
    assert calls[0][1] == "en" and calls[0][3][0] == "ref_1.wav"


def test_clone_backend_prewarm_cancel_and_errors(tmp_path):
    store, prof, calls, b = make_clone(tmp_path)
    vid = f"clone:{prof.id}"
    th = b.prewarm(vid, ["Yes", "No", "Help me"], 170)
    th.join(3)
    assert [c[0] for c in calls] == ["Yes", "No", "Help me"]
    assert b.prewarm("clone:missing", ["x"]) is None
    with pytest.raises(LookupError):
        b.speak("hi", "clone:missing", 170, threading.Event())
    cancel = threading.Event(); cancel.set()
    b.player.played.clear()
    b.speak("Yes", vid, 170, cancel)
    assert b.player.played == []                             # cancelled before playback
    assert XTTSBackend(store).available() in (True, False)   # real backend: gated by licence marker/packages
    assert not XTTSBackend(store, license_marker=tmp_path / "none").available()


# ---------------------------------------------------------------- SpeechServices (fake backends)
class FakeBackend:
    def __init__(self, name, voices=(), fail=False, block=False, states=()):
        self.name, self.voices, self.fail, self.block, self.states = name, list(voices), fail, block, states
        self.spoken, self.stops = [], 0
        self.started, self.release = threading.Event(), threading.Event()

    def available(self): return True
    def list_voices(self): return self.voices
    def stop(self): self.stops += 1

    def speak(self, text, voice_id, rate, cancel, notify=None):
        if self.fail:
            raise RuntimeError("boom")
        for s in self.states:
            notify(s)
        self.spoken.append((text, voice_id, rate))
        self.started.set()
        while self.block and not (cancel.is_set() or self.release.is_set()):
            time.sleep(0.002)


def make_service(tmp_path, **kw):
    sysb = FakeBackend("system", [Voice("sys:a", "Alpha"), Voice("sys:b", "Beta")], **kw.get("sys", {}))
    clone = FakeBackend("clone", [Voice("clone:dad", "Dad", "cloned")], **kw.get("clone", {}))
    svc = SpeechServices([sysb, clone], SpeechSettings(), tmp_path / "set.json", phrases=["Yes", "No"])
    return svc, sysb, clone


def test_service_speaks_routes_and_reports_state(tmp_path):
    svc, sysb, clone = make_service(tmp_path)
    try:
        assert [v.id for v in svc.list_voices()] == ["sys:a", "sys:b", "clone:dad"]
        svc.speak("hello")
        assert wait_for(lambda: sysb.spoken and not svc.is_speaking())
        assert sysb.spoken == [("hello", None, 170)] and svc.status() == "idle"
        svc.set_voice("clone:dad")
        svc.speak("  hi dad  ")
        assert wait_for(lambda: clone.spoken)
        assert clone.spoken == [("hi dad", "clone:dad", 170)]
        svc.speak("   ")                                     # blank: ignored
        time.sleep(0.05)
        assert len(clone.spoken) == 1
        assert SpeechSettings.load(tmp_path / "set.json").voice_id == "clone:dad"   # persisted
        with pytest.raises(ValueError):
            svc.set_voice("sys:nonexistent")
    finally:
        svc.close()


def test_service_new_speech_interrupts_old_and_stop_works(tmp_path):
    svc, sysb, _ = make_service(tmp_path, sys=dict(block=True))
    try:
        svc.speak("first")
        assert sysb.started.wait(2) and svc.is_speaking()
        sysb.started.clear()
        svc.speak("second")                                  # interrupts "first"
        assert sysb.started.wait(2)
        assert [s[0] for s in sysb.spoken] == ["first", "second"] and sysb.stops >= 1
        svc.stop_speech()
        assert wait_for(lambda: not svc.is_speaking())
        svc.speak("third")                                   # still usable after stop
        sysb.started.clear()
        assert wait_for(lambda: len(sysb.spoken) == 3)
        sysb.release.set()
        assert wait_for(lambda: not svc.is_speaking())
    finally:
        svc.close()


def test_service_falls_back_to_system_voice_and_reports_error(tmp_path):
    svc, sysb, clone = make_service(tmp_path, clone=dict(fail=True))
    try:
        svc.set_voice("clone:dad")
        svc.speak("help")
        assert wait_for(lambda: sysb.spoken and not svc.is_speaking())
        assert sysb.spoken[0][0] == "help"
        err = svc.pop_error()
        assert "boom" in err and svc.pop_error() == ""
        assert any(n == "speech_error" for n, _ in svc.events)
    finally:
        svc.close()


def test_service_preparing_state_and_rate(tmp_path):
    svc, sysb, clone = make_service(tmp_path, clone=dict(block=True, states=("preparing",)))
    try:
        svc.set_voice("clone:dad")
        svc.speak("slow one")
        assert wait_for(lambda: svc.status() == "preparing")
        clone.release.set()
        assert wait_for(lambda: svc.status() == "idle")
        for _ in range(20):
            svc.adjust_rate(+1)
        assert svc.rate_wpm == 300
        for _ in range(40):
            svc.adjust_rate(-1)
        assert svc.rate_wpm == 80 and SpeechSettings.load(tmp_path / "set.json").rate_wpm == 80
    finally:
        svc.close()


def test_service_survives_backend_that_cannot_list_voices(tmp_path):
    class Broken(FakeBackend):
        def list_voices(self): raise RuntimeError("no engine")
    svc = SpeechServices([Broken("system")], SpeechSettings())
    try:
        assert svc.list_voices() == [] and "no engine" in svc.pop_error()
    finally:
        svc.close()


# ---------------------------------------------------------------- keyboard integration
CFG = GazeConfig(screen_width=1280, screen_height=720)


def make_app(tmp_path, **kw):
    svc, sysb, clone = make_service(tmp_path, **kw)
    app = KeyboardApp(CFG, UIConfig(), services=svc, phrases=PhraseBook())
    return app, svc, sysb, clone


def test_speak_key_becomes_stop_while_speaking(tmp_path):
    app, svc, sysb, _ = make_app(tmp_path, sys=dict(block=True))
    try:
        d = Driver(app)
        for ch in "hi":
            d.dwell(f"c{ord(ch)}")
        assert app.layout.get("speak").label == "SPEAK"
        d.dwell("speak")
        assert sysb.started.wait(2) and svc.is_speaking()
        assert app.layout.get("speak").label == "STOP"
        d.dwell("speak")                                     # now it stops the speech
        assert wait_for(lambda: not svc.is_speaking())
        assert app.layout.get("speak").label == "SPEAK" and sysb.stops >= 1
    finally:
        app.close()


def test_repeat_last_spoken(tmp_path):
    app, svc, sysb, _ = make_app(tmp_path)
    try:
        d = Driver(app)
        d.dwell("phrases")
        d.dwell("repeat")
        assert app.toast[0].startswith("Nothing spoken")
        d.dwell("p4")                                        # "Help me"
        assert wait_for(lambda: len(sysb.spoken) == 1)
        d.dwell("repeat")
        assert wait_for(lambda: len(sysb.spoken) == 2)
        assert [s[0] for s in sysb.spoken] == ["Help me", "Help me"]
    finally:
        app.close()


def test_voice_picker_flow(tmp_path):
    app, svc, sysb, clone = make_app(tmp_path)
    try:
        d = Driver(app)
        d.dwell("phrases")
        d.dwell("voice")
        assert app.state.mode == "voices"
        labels = [k.label for k in app.layout.keys if k.id.startswith("v") and k.id[1:].isdigit()]
        assert labels == ["Alpha", "Beta", "Dad (my voice)"]
        d.dwell("v2")                                        # pick the cloned voice
        assert svc.voice_id() == "clone:dad"
        assert wait_for(lambda: clone.spoken and clone.spoken[-1][0] == PREVIEW_TEXT)
        assert app.layout.get("v2").label.startswith("* ")  # active voice marked
        d.dwell("faster")
        assert svc.rate_wpm == 185
        assert wait_for(lambda: clone.spoken[-1][2] == 185)
        d.dwell("back_ph")
        assert app.state.mode == "phrases"
    finally:
        app.close()


def test_preparing_voice_message_and_error_toast(tmp_path):
    app, svc, sysb, clone = make_app(tmp_path, clone=dict(block=True, states=("preparing",)))
    try:
        d = Driver(app)
        svc.set_voice("clone:dad")
        svc.speak("hello")
        assert wait_for(lambda: svc.status() == "preparing")
        d.look(5, 5, 0.1)
        assert app.toast[0] == "Preparing voice..."
        clone.release.set()
        svc2, _, clone2 = make_service(tmp_path, clone=dict(fail=True))
        app2 = KeyboardApp(CFG, UIConfig(), services=svc2, phrases=PhraseBook())
        svc2.set_voice("clone:dad"); svc2.speak("x")
        assert wait_for(lambda: svc2._last_error)
        Driver(app2).look(5, 5, 0.1)
        assert app2.toast[0].startswith("Speech problem")
        app2.close()
    finally:
        app.close()


def test_voice_screens_render(tmp_path):
    app, svc, _, _ = make_app(tmp_path)
    try:
        d = Driver(app)
        d.dwell("phrases"); d.look(5, 5, 0.1)
        assert app.render().std() > 5
        d.dwell("voice"); d.look(5, 5, 0.1)
        img = app.render()
        assert img.shape == (720, 1280, 3) and img.std() > 5
    finally:
        app.close()
