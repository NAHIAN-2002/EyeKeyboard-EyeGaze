"""Calibrated tracker + keyboard app working together on synthetic features."""
from config import GazeConfig, UIConfig
from gaze import GazeTracker
from ui import KeyboardApp, PhraseBook

from test_gaze import fake_vec, make_feats, run_calibration
from test_ui import FakeServices

DT = 1 / 30


def test_gaze_to_keypress_pipeline():
    cfg = GazeConfig(screen_width=1280, screen_height=720)
    tracker = GazeTracker(cfg, landmarker=object())
    tracker.set_calibration(run_calibration(cfg))
    svc = FakeServices()
    app = KeyboardApp(cfg, UIConfig(), services=svc, phrases=PhraseBook())

    def look_at_key(key_id, seconds, t):
        cx, cy = app.layout.get(key_id).center
        for _ in range(int(seconds / DT)):
            app.update(tracker.update(t, make_feats(cx / cfg.screen_width, cy / cfg.screen_height)))
            t += DT
        return t

    t = look_at_key("c103", 1.5, 0.0)          # 'g'
    assert app.state.text == "G"
    t = look_at_key("speak", 2.6, t + 0.5)           # the smoothed pointer needs ~0.3 s to arrive
    assert svc.spoken == ["G"]

    # looking off-screen pauses input: nothing is typed while "away"
    for _ in range(60):
        app.update(tracker.update(t, make_feats(2.0, 0.5))); t += DT
    assert not app.last_sample.input_enabled
    typed_before = app.state.text
    t = look_at_key("c104", 0.5, t)            # glance back; still inside the resume delay
    assert app.state.text == typed_before
