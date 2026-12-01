# EyeKeyboard

Type and speak with your eyes. A Python program that turns an ordinary webcam into an eye-controlled keyboard
for people who cannot use their hands. It works fully offline and keeps everything on your computer.

**Status: version 1.2 - all six modules are built and automatically tested (180+ tests), but it has not yet been
tried by me on a real webcam, sound card or user.** Please work through `HARDWARE_TEST_CHECKLIST.md`.

## Quick start
Needs Python 3.10, 3.11 or 3.12 (MediaPipe has no build for 3.13+), a webcam, and internet for the first install.

**Windows:** unzip the folder (somewhere short such as `C:\EyeKeyboard`), then double-click
* `run_mock.bat` - try it with the mouse acting as the eyes (no webcam needed),
* `start.bat` - real eye tracking (calibration runs on first start),
* `check_setup.bat` - checks Python, packages, camera, face tracking and speech and writes `setup_report.txt`
  (run this first if anything does not work, and send the report to whoever is helping you).

**Linux / macOS:** `./start.sh --mock` (or `bash start.sh --mock`), then `./start.sh`.

The launcher creates its own Python environment and installs the requirements the first time (several minutes).
Options go after the name, e.g. `start.bat --windowed --camera 1`. Manual setup: `python -m venv .venv`, activate it,
`pip install -r requirements.txt`, `python keyboard_app.py`. Linux also needs `sudo apt install espeak-ng` for speech.

## Using it
**Gaze mode (default).** Look at a key for about one second and a ring fills; when it completes the key is
pressed. Look away to re-arm it. If the dot drifts later, press `d` (look at the centre dot).

**Calibration (first start, or `c`).** A "get ready" screen checks your position (distance, light, face centred) and starts
by itself after 4 s of good positioning (or press Space). Then **12 calibration dots** (the classic 3x3 grid plus one extra
row in the upper part of the screen, where gaze is hardest to measure) and **9 accuracy-check dots** appear, about a minute
in all. The accuracy check is not just a test: it measures the error left after calibration (drift since you calibrated,
and the typical compression near the top of the screen) and fits a small **correction** (a shift, a per-axis scale, or a
vertical curve) that is applied only if it helps in a cross-validated test. At the end you see the error before and after, per
screen region. Shorter: `--calib 9` (the classic 9 dots) or `--quick-calib` (9 dots, no accuracy check); more: `--calib 20` / `30`.

**Accuracy re-check (`a`).** If the pointer drifts later (you moved, or the top of the screen is off), press `a`: look at 9
dots for about 20 seconds and the correction is rebuilt, without recalibrating. `d` is the quicker one-dot version.

**Steadier pointer (`[` and `]`).** The pointer is smoothed in three steps: bad frames are rejected, noise is filtered, and
the pointer is held still while you look at one spot and released as soon as your gaze really moves. Level 2 (default) is
smooth and responsive; `]` = steadier (levels 3-5), `[` = more direct (level 1). Your choice is remembered
(`data/user_settings.json`, or `--smooth N`). A sharper camera picture also reduces jitter: the default is 1280x720
(`--resolution 640x480` if your computer is slow).

**Key size (`k`).** Keys come in three sizes: `normal`, `large` (default) and `xlarge`; `k` cycles through them (or `--keys xlarge`).
Use the fullscreen mode for real use: `--windowed` is 1280x720 and the keys are about a third smaller than on a full HD screen.
A gaze point in a gap between keys, or just outside the keys, counts for the nearest key.

**Camera window.** A second window shows what the tracker sees: the camera picture with eye outlines, iris circles, eye
openness, head turn, whether input is active or paused, positioning hints ("Move closer", "Too dark"...) and a mini screen
map with your predicted gaze point (and the target dot while calibrating). It stays on top of the keyboard; press `v` to
hide / show it, or start with `--no-camera-window`.

**On screen:** the typed text, five suggestion slots, a QWERTY keyboard (123 for symbols), then
SPEAK (becomes STOP while speaking), PHRASES, CLEAR, UNDO, REST and SOS. DEL repeats while you keep looking at it.
* **PHRASES:** 16 quick phrases that are spoken at once (edit them in `data/phrases.json`), REPEAT, VOICE
  (choose a voice, SLOWER / FASTER) and SCAN / GAZE (change input mode).
* **Suggestions:** completions, next words and whole sentences that learn what you say (see Privacy).
* **Safety:** input pauses automatically when your face is not visible, your eyes stay closed over a second,
  you look away from the screen, or you turn your head. It resumes after 0.8 s of steady gaze.
  REST dims the screen (wake: look at WAKE for 3 s). SOS sounds an alarm after a 2.5 s look; cancel it by
  looking at CANCEL ALARM for 2 s. SOS and REST are reachable everywhere.

**Scanning fallback (when gaze is unreliable).** Rows light up one after another; click to pick a row, click again
for the key. The click is a deliberate blink (hold 0.5-1 s; `--blink-style double` = two quick blinks) or a switch
(any device that sends Space or Enter). SOS, CLEAR, REST and WAKE need a second click to confirm. Start with
`--input scan`, or switch on screen (PHRASES > SCAN / GAZE), with `m`, or by pressing Space twice in gaze mode.
`--scan-step` = step scanning with two switches (`n` moves, Space selects).

**Caregiver keys (physical keyboard):** `q`/Esc quit, `c` recalibrate, `d` drift fix, `r` rest/wake,
`a` accuracy re-check, `k` key size, `[` `]` pointer smoothing,
`m` gaze/scan, `v` camera window, `+`/`-` slower/faster (dwell time, or scan step in scan mode), Space/Enter = switch, `n`/Tab = next.
Mock mode only: `o` simulate looking away, `b` simulate a blink.

Useful options: `--dwell 1.3`, `--keys xlarge`, `--smooth 3`, `--calib 9|12|20|30`, `--resolution 640x480`, `--scan-interval 1.5`,
`--auto-rest 120`, `--windowed`, `--silent` (print speech instead of speaking), `--help` for the rest.

## Voices
System voices work out of the box. Check them with `python voice_tool.py list` / `say "Hello"`.
**Cloned voice from old recordings** (optional; own voice or with the owner's permission):
```bash
pip install -r requirements-voice.txt          # PyTorch + Coqui XTTS-v2: several GB
python voice_tool.py setup-clone               # accept the model licence; downloads ~1.8 GB once
python voice_tool.py clone --name "My voice" --audio old1.mp3 old2.wav --language en
```
Restart the keyboard and pick it under PHRASES > VOICE. Use clean recordings of one speaker (no music or other voices),
10-30 s in total (6 s minimum). Generation happens on your computer: a few seconds per sentence on a CPU, so quick
phrases are pre-generated in the background. `python voice_tool.py delete <id>` removes a voice and its recordings.
XTTS-v2 supports en, es, fr, de, it, pt, pl, tr, ru, nl, cs, ar, zh-cn, ja, hu, ko, hi (**not Bangla**) and is licensed
for non-commercial use only.

## Suggestions that learn - and your privacy
Suggestions start from common English plus everyday-needs words (water, toilet, nurse...) and adapt: frequent words and
sentences rise, old habits fade (45-day half-life), time of day matters, and a sentence said a few times appears after
two letters. Manage them with `python prediction_tool.py` (`stats`, `train messages.txt`, `forget WORD`, `reset`,
`simulate`). Numbers, e-mail addresses, links and password-like text are never learned.

Everything stays in the `data/` folder. Camera images are processed in memory and never saved.

| File | What it holds |
|---|---|
| `calibration.json` | the gaze calibration numbers |
| `phrases.json` | your quick phrases |
| `speech_settings.json` | chosen voice and speed |
| `personal_model.json` | **words and sentences you spoke** (switch off with `--no-learning`, wipe with `prediction_tool.py reset`) |
| `voices/` | cloned-voice recordings and the consent record |
| `logs/` | session logs: timings and counts only, **not** typed text unless you use `--log-text` |
| `xtts_license_accepted` | marks that the voice-model licence was accepted |

Nothing is sent anywhere. The only internet use is installing packages and the one-time voice-model download.

## Evaluation
Each session writes a log (`--no-log` to disable). `python eval_tool.py summary` shows speed (WPM), key presses per
character, keystrokes saved by prediction, correction rate, gaze availability and scanning use; `summary --all`,
`export results.csv --all`, `list`, `prune --days 30`, `delete --all` are also available.
**Copy-typing study:** `python keyboard_app.py --study 10 --label P1` shows 10 phrases one by one (SPEAK submits,
nothing is spoken) and prints speed and error rate at the end (`--study-file` for your own phrases).

## Tuning (`config.py`)
`GazeConfig`: `ear_closed` (blink threshold; raise for narrow eyes), `yaw_limit`, the `*_grace_s` pause delays,
`smoothing_level`, `calib_points`, `frame_width/height`, `blink_*`. `UIConfig`: `dwell_s`, `key_size`, `snap`, safety dwell times,
`scan_*`, `suggestions`. Suggestion model: `prediction/model.py` `ModelParams`.

## Troubleshooting
* **start.bat closes at once or shows an error:** it now pauses so you can read it. Run `check_setup.bat`. The most common
  causes are Python 3.13 or newer (install 3.12) and no internet during the first install.
* **Speech stops after the first sentence / SPEAK or phrases silent:** every sentence now runs in its own process, so this
  should not happen. If it does, look at `data/speech_errors.log` and run `check_setup.bat`.
* **Cannot open the camera:** close other apps using it, try `--camera 1`.
* **"Face not detected":** more even light on the face (no window behind you), camera at eye level, 50-70 cm away.
* **Dot is inaccurate:** watch the camera window, recalibrate (`c`) or press `a` for a quick accuracy re-check, keep your head still, and read the error shown at the end of calibration. If only the TOP of the screen is off, tilt the screen back or lower it a little so you look slightly DOWN at the middle: looking up makes the upper eyelid cover the iris.
* **Pointer shaky:** press `]` for a steadier pointer, use fullscreen, make sure the room is evenly lit, and keep the camera at eye level.
* **No sound / no voices:** Linux needs `espeak-ng`; test with `voice_tool.py say "Hello"`. Cloned voices need `libportaudio2` on Linux.
* **Fullscreen problems:** use `--windowed`.
* **Blink clicks fire by accident or never:** adjust `ear_closed` and `blink_select_min_s` in `config.py`.

## Project layout
`gaze/` camera, landmarks, calibration, drift, smoothing, off-screen pause, camera overlay window | `ui/` keyboard, layouts, dwell, renderer, app
| `speech/` voices, cloning, playback | `prediction/` learning suggestions | `inputs/` blink detector, scanning |
`evaluation/` logging, metrics, study | tools: `keyboard_app.py`, `main.py` (gaze demo), `check_setup.py`, `voice_tool.py`,
`prediction_tool.py`, `eval_tool.py` | `tests/` (run `python -m pytest -q`; no camera or sound card needed).

## Known limits
* Webcam gaze is typically 1-3 cm accurate: keys are large for that reason. Real accuracy is untested.
* English only on screen and in suggestions (OpenCV fonts cannot draw Bangla; XTTS has no Bangla voice).
* SOS sounds an alarm on this computer only; there is no caregiver notification yet.
* Real audio, cloned-voice generation, Windows speech/camera behaviour and blink detection are unverified on hardware.
* Third-party: MediaPipe (Apache-2.0), Coqui XTTS-v2 model (non-commercial CPML), wordfreq (word list data CC BY-SA).
