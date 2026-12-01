# EyeKeyboard - progress tracker
(Upload this file or the whole zip at the start of a new chat and say "continue EyeKeyboard".)

## Decisions (from the user)
Python, webcam gaze typing for paralyzed users. Must include: dwell keyboard, Speak (TTS) button,
shortcut/quick-phrase buttons, selectable voice, voice cloning from old recordings (local, consented),
rest mode, auto-pause when eyes are off-screen, adaptive word/sentence suggestions that keep learning,
fallback input mode (scanning + blink/switch), drift correction, SOS alert, fully offline/private,
evaluation logging (WPM, error rate, keystrokes saved). No other extras.

## Modules
- [x] 1. gaze/      landmarks, features, calibration, drift correction, smoothing, off-screen/presence pause, mock source, demo (`main.py`)
- [x] 2. ui/        dwell keyboard, quick phrases, rest mode, SOS alarm, suggestion slots, caregiver keys (`keyboard_app.py`)
- [x] 3. speech/    pyttsx3 system voices, voice picker + speed, Speak/Stop/Repeat, voice cloning (XTTS-v2, optional) with consent + quick-phrase cache, `voice_tool.py`
- [x] 4. prediction/ hierarchical n-gram model, recency decay + time-of-day, sentence memory, forget/privacy filter, `prediction_tool.py`, `simulate_typing()`
- [x] 5. inputs/    blink detector (long / double), row-column scanner (auto + step), switch input, confirm-for-safety keys, mode switching (`m`, SCAN/GAZE key, double-press)
- [x] 6. evaluation/ event log (no typed text by default), metrics (WPM, KSPC/KSR, correction rate, gaze availability), copy-typing study with MSD error rate, `eval_tool.py`; launchers `start.sh`/`start.bat`; clean-install check; README + HARDWARE_TEST_CHECKLIST.md

## v1.2 changes (after the user's real-webcam test: shaky pointer, keys too small, 40-point calibration worse than 9, top of screen inaccurate)
- Calibration back to the simple 'classic' model (quadratic on iris position + head features, now with scale floors on the head columns so a small head
  shift after calibration cannot move the pointer). Default 12 dots (3x3 + an upper row at y=0.27), `--calib 9` = old 9 dots, 20/30 optional.
  The dense 40-dot + auto-model design is kept only as `--calib-model auto` (it looked better only in my simulation, not on real eyes).
- The ACCURACY TEST now corrects drift: 9 check dots measure the remaining error; a Correction (offset / per-axis gain / vertical quadratic) is chosen by
  leave-one-dot-out CV and applied only if it helps by >=8%. Key `a` re-runs it any time (no recalibration). Calibration file format v3.
- Pointer: new GazeStabilizer (median-of-N spike rejection + retuned One-Euro + fixation hold with easing), 5 levels, default 2; `[` `]` change it live;
  half-closed eyes no longer move the pointer; camera default 1280x720 (sharper iris). Simulation: wobble 39 px -> 12 px (level 2) / 5 px (level 3),
  single-bad-frame error 392 -> 46 px, lag 0.04 -> 0.16 s. REAL-WORLD effect still unverified.
- Keys: size presets normal/large(default)/xlarge (+21% / +38% key area at the same screen size), nearest-key snapping, bigger hover stickiness; `k` cycles,
  settings persisted in data/user_settings.json. Windowed mode (1280x720) keys are ~1/3 smaller than fullscreen on 1080p.
- Next idea if keys are still too small: a 7-column alphabetical layout or a two-sided QWERTY (fewer, wider keys).

## v1.1 changes (after the user's first Windows run)
- Speech: each utterance now runs in a fresh worker process (`speech/say_worker.py`, `speech/system_tts.py`); fixes silence after the first sentence
  and slow stop on Windows (one reused pyttsx3 engine in a thread is unreliable). Warm spare worker keeps latency low. Errors logged to data/speech_errors.log.
- Calibration: default 30 dots (denser at top) + 10 validation dots, auto model selection (degree 2/3, ridge alpha by leave-one-dot-out), two new features
  (lid-relative vertical position, eye width), measured accuracy per region shown after calibration; "get ready" screen with position checks. In the
  simulation harness (tests/eye_sim.py) error fell from ~136 px (old 9-dot fit) to ~59 px. Old calibration files are rejected and redone automatically.
- Camera window (gaze/overlay.py): live tracking overlay, positioning hints, mini gaze map; `v` toggles, `--no-camera-window`.
- Windows: start.bat rewritten (CRLF line endings, no parenthesised blocks, pauses on errors, uses .venv python directly); check_setup.bat/.py; camera opening
  tries DirectShow first and rejects black frames; run_mock.bat.
- Still unverified on hardware: everything in HARDWARE_TEST_CHECKLIST.md.

## STATUS: version 1.0 complete (all 6 modules built, 117 automated tests, clean-venv install verified on Python 3.12/Linux).
Next: run HARDWARE_TEST_CHECKLIST.md on real hardware and report what failed. Package/folder names: gaze/, ui/, speech/, prediction/, inputs/, evaluation/.
Upload this zip (or PROGRESS.md) in a new chat and say "continue EyeKeyboard" with your test results.

## Ideas not built (candidates for v1.1)
Bangla/other scripts (Pillow or Qt renderer + vocabulary + TTS engine), caregiver notification for SOS (local network / messaging app),
adaptive per-user blink threshold, multiple user profiles, on-screen settings panel (dwell speed), Piper neural voices, faster scanning layouts
(frequency-ordered rows), PyInstaller .exe packaging, GPU-accelerated cloning check, automatic gaze-quality warnings.

## Notes for next session
- Module 2 interfaces to plug into: `ui/services.py` (`speak`, `stop_speech`, `sos_start`, `sos_stop`, `on_event`) for module 3 speech
  and module 6 logging; `ui/suggest.py` (`suggest(text, n)`, `learn(sentence)`) for module 4; dwell lives in `ui/dwell.py`
  (module 5 adds scanning/blink input modes next to it).
- Renderer (`ui/render.py`) uses cv2 fonts = ASCII only. Bangla/other scripts need a Pillow/Qt renderer (only that file changes).
- SOS = local alarm only. Caregiver notification (SMS/push) is NOT built (needs an offline-friendly design: local network ping / Telegram?).
- Module 3 notes: all TTS calls run on ONE worker thread (`speech/service.py`); stop = cancel event (pyttsx3 stops at next word).
  `SpeechServices` implements the `ui.ConsoleServices` API (speak, stop_speech, is_speaking, status, list_voices, voice_id, set_voice,
  adjust_rate, pop_error). Only quick phrases are cached on disk for cloned voices (privacy). XTTS needs `data/xtts_license_accepted`
  (created by `voice_tool.py setup-clone`) - otherwise it stays disabled so the UI never blocks on a licence prompt.
- NOT verified on real hardware: audio playback, XTTS generation (no model/network in my sandbox), Windows SAPI5 stop behaviour.
  If stop-speech misbehaves on Windows, consider running pyttsx3 in a subprocess per utterance.
- Module 4 notes: `PersonalSuggester` (prediction/model.py) returns `common.Suggestion` objects (str subclass with `.kind`
  'word'|'sentence' and `.replace_from`); `KeyboardState.accept_suggestion` applies them. `accepted(suggestion, text_before)` and
  `learn(sentence)` are called by the app. UI events already emitted for module 6: key, speak, suggestion, mode, rest, wake, sos,
  sos_cancel, voice, stop_speech. `prediction.simulate_typing()` gives keystrokes-saved numbers for the evaluation module.
- Suggestions are English-only (wordfreq vocabulary or the built-in list). Half-life, smoothing, time-of-day strength are in `ModelParams`.
- Module 5 notes: package is `inputs/` (not `input/`). `KeyboardApp.switch(kind)` receives switch presses (runner maps Space/Enter,
  n/Tab); blink clicks come from `GazeSample.ear` via `BlinkDetector`. Scanner is `inputs/scanning.py` (state machine with injected time, history so
  late blink clicks hit the item lit when the eyes closed). Keys with `min_dwell_s >= scan_confirm_min_dwell` need a 2nd click. Eval events added:
  input_mode, scan_select. No automatic fallback by design (looking away is normal).
- Not verified on a real webcam: blink thresholds (fixed `ear_closed`; adaptive per-user threshold would help), real switch hardware.
- Ideas if scanning proves too slow: frequency-ordered rows, suggestion row first, scan groups (e.g. vowels) - not built.
- Possible later additions: Piper neural voices (lighter than XTTS, many languages), pitch control, Bangla TTS engine.
- requirements pin mediapipe==0.10.21 (newer mediapipe removed the bundled face-mesh API). Python 3.9-3.12 only.
- GazeTracker.update(t, feats) is camera-independent; MockGazeSource has the same read() interface.
- Samples carry `input_enabled`: every UI/input module must ignore samples when it is False.
- Needs real-webcam testing by the user: accuracy, EAR threshold (`ear_closed`), yaw limit, calibration quality.
- Next up: module 2 (ui/) built on MockGazeSource first, then real tracker.
