# EyeKeyboard

**Type and speak with your eyes, using only an ordinary webcam.**
EyeKeyboard is a free, offline, open-source eye-gaze typing and speech system for people who cannot use their hands or
speak. It runs in Python, needs no special hardware, and keeps every word and every camera frame on your own computer.

![Python](https://img.shields.io/badge/python-3.10%20%E2%80%93%203.12-blue)
![Platforms](https://img.shields.io/badge/platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey)
![Tests](https://img.shields.io/badge/tests-137-brightgreen)
![Status](https://img.shields.io/badge/status-alpha-orange)

> **Project status: alpha.** All parts are implemented and covered by 137 automated tests (simulated eyes, fake cameras
> and fake speech engines). It has **not yet been validated with real users or across webcams and sound cards**, so please
> test it carefully before relying on it. It is not a medical device, and its SOS button only sounds an alarm on the
> computer; it does not contact anyone. See [`HARDWARE_TEST_CHECKLIST.md`](HARDWARE_TEST_CHECKLIST.md).

| Typing | Quick phrases and voices | Scanning fallback |
|:---:|:---:|:---:|
| ![Typing screen](docs/images/keyboard.png) | ![Quick phrases](docs/images/phrases.png) | ![Scanning mode](docs/images/scanning.png) |

*Screens rendered by the built-in interface. The amber ring is the dwell progress; in scanning mode the lit row and key follow the scan.*

## Features

**Eye tracking**
- Webcam gaze tracking with MediaPipe face-mesh iris landmarks, nine gaze features and a per-user calibrated regression model
- Guided calibration: about 30 dots (denser at the top of the screen, where gaze is hardest to measure) plus 10 accuracy-check dots; the model picks its own complexity by cross-validation and reports **measured accuracy per screen region**
- One-Euro smoothing, blink hold, one-key drift correction
- Separate **camera window** that shows what the tracker sees (eye and iris overlay, status, positioning hints, mini gaze map)
- Automatic pause when the face is lost, the eyes stay closed, the gaze leaves the screen or the head turns away

**Typing and speech**
- Large-key dwell keyboard (QWERTY and symbols) with progress ring, hold-to-repeat delete, undo, clear and auto-capitalisation
- Text-to-speech with **Speak / Stop / Repeat**, 16 editable quick phrases, a voice picker and speed control
- Optional **voice cloning from old recordings** (local, with a recorded consent confirmation)
- **Word and sentence prediction that learns**: personal n-gram model with recency decay and time-of-day weighting; it never learns numbers, e-mail addresses, links or password-like text

**When tracking is unreliable**
- **Scanning fallback**: row-column scanning driven by one deliberate blink or an external switch (Space / Enter), including step scanning for two switches
- Safety keys (SOS, CLEAR, REST, WAKE) need a second click to confirm in scanning mode; **rest mode**; **SOS alarm** that needs a deliberate look

**Privacy and evaluation**
- Fully offline after installation; camera frames are never saved
- Session logging without typed text, metrics (WPM, keystrokes per character, keystroke saving, correction rate, gaze availability) and a **copy-typing study mode** that measures error rate

## How it works

```mermaid
flowchart LR
  CAM[Webcam] --> LM[MediaPipe face mesh<br/>+ iris landmarks]
  LM --> FE[Gaze features] --> CAL[Calibrated regression<br/>+ smoothing]
  CAL --> PM[Presence monitor<br/>pause when looking away]
  PM --> DW[Dwell selection]
  LM --> BL[Blink detector] --> SC[Scanner]
  SW[Switch: Space / Enter] --> SC
  DW --> APP[Keyboard app]
  SC --> APP
  APP --> PRED[Word and sentence<br/>prediction]
  APP --> TTS[Speech: system voices<br/>or cloned voice]
  APP --> LOG[Event log and metrics]
```

## Quick start

You need **Python 3.10, 3.11 or 3.12** (MediaPipe has no build for 3.13 or newer), a webcam, and internet for the first install.

**Windows** — download or clone the repository, then double-click:

| File | What it does |
|---|---|
| `run_mock.bat` | Try it with the mouse acting as the eyes (no webcam needed) |
| `start.bat` | Real eye tracking (calibrates on first start) |
| `check_setup.bat` | Checks Python, packages, camera, face tracking and speech; writes `setup_report.txt` |

**Linux / macOS**

```bash
./start.sh --mock     # mouse as the eyes (or: bash start.sh --mock)
./start.sh            # real eye tracking
```

The launchers create a private `.venv` and install `requirements.txt` the first time (several minutes). Options go after the
command, e.g. `start.bat --windowed --camera 1`. Linux also needs `sudo apt install espeak-ng` for speech.

**Manual install**

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python keyboard_app.py --mock      # or without --mock for real gaze
```

## Using it

**Gaze mode.** Look at a key for about one second; a ring fills and the key is pressed. Look away to re-arm it.

**Calibration** (first start, or press `c`). A "get ready" screen checks your distance, light and face position and starts
after 4 seconds of good positioning (or press Space). Look at each dot with your head still; the whole run takes about
two minutes. At the end the **measured accuracy** is shown for the top, bottom, left, right and centre of the screen.
Use `--quick-calib` for a 9-dot version or `--grid 7x5` for even more dots.

**On screen:** the text, five suggestion slots, the keyboard, then SPEAK (turns into STOP while speaking), PHRASES, CLEAR, UNDO,
REST and SOS. The PHRASES panel also holds REPEAT, VOICE (voice and speed) and SCAN / GAZE (switch input mode).

**Scanning mode.** Rows light up one after another; click to pick a row, click again for the key. A click is a deliberate blink
(hold it about 0.5–1 s; natural blinks are ignored) or the switch. Start with `--input scan`, or switch on screen, with `m`, or
by pressing Space twice quickly in gaze mode.

**Keyboard controls**

| Key | Action |
|---|---|
| Space / Enter | The switch ("select") |
| `n` / Tab | "Next" (step scanning, with `--scan-step`) |
| `m` | Switch between gaze and scanning |
| `c` / `d` | Recalibrate / drift correction (look at the centre dot) |
| `v` | Show or hide the camera window |
| `r` | Rest / wake |
| `+` / `-` | Slower / faster (dwell time, or scan step in scanning mode) |
| `q` / Esc | Quit |
| `o` / `b` | Mock mode only: simulate looking away / a deliberate blink |

Useful options: `--dwell 1.3`, `--scan-interval 1.5`, `--auto-rest 120`, `--windowed`, `--silent` (print speech instead of
speaking), `--no-camera-window`, `--no-learning`, `--no-log`, `--help`.

## Voices

System voices work out of the box (Windows SAPI5, macOS, Linux eSpeak). Each sentence is spoken by its own short-lived
process, which keeps speech reliable and lets STOP end it instantly. Check them with:

```bash
python voice_tool.py list
python voice_tool.py say "Hello"
```

**Cloned voice from old recordings** (optional; only your own voice or with the owner's permission):

```bash
pip install -r requirements-voice.txt          # PyTorch + Coqui XTTS-v2: a large download
python voice_tool.py setup-clone               # accept the model licence, one-time ~1.8 GB download
python voice_tool.py clone --name "My voice" --audio old1.mp3 old2.wav --language en
```

Restart the keyboard and choose the voice under **PHRASES > VOICE**. Use clean recordings of one speaker, 10–30 seconds in
total (6 seconds minimum). Quick phrases are pre-generated in the background; typed sentences are never saved to disk.
XTTS-v2 supports en, es, fr, de, it, pt, pl, tr, ru, nl, cs, ar, zh-cn, ja, hu, ko and hi (**not Bangla**) and is licensed
for **non-commercial use only**.

## Suggestions and your data

Suggestions start from common English plus everyday-needs words (water, toilet, nurse…) and adapt to the user. Manage them with
`python prediction_tool.py` (`stats`, `train messages.txt`, `forget WORD`, `reset`, `simulate`).

Everything is stored in the `data/` folder, on your computer:

| File | What it holds |
|---|---|
| `calibration.json` | the gaze calibration numbers |
| `phrases.json` | your quick phrases |
| `speech_settings.json` | chosen voice and speed |
| `personal_model.json` | **words and sentences you spoke** (off with `--no-learning`, wipe with `prediction_tool.py reset`) |
| `voices/` | cloned-voice recordings and the consent record |
| `logs/` | session logs: timings and counts only, **not** typed text unless you use `--log-text` |

Nothing is sent anywhere. The only internet use is installing packages and the one-time voice-model download.

## Evaluation

Each session writes a log. `python eval_tool.py summary` prints speed (WPM), key presses per character, keystrokes saved by
prediction, correction rate, gaze availability and scanning use; `summary --all`, `export results.csv --all`, `list`,
`prune --days 30` and `delete --all` are also available.

**Copy-typing study:** `python keyboard_app.py --study 10 --label P1` shows 10 phrases one by one (SPEAK submits, nothing is
spoken) and prints speed and error rate (minimum string distance) at the end. Use `--study-file` for your own phrases.

## Configuration

Settings live in [`config.py`](config.py): `GazeConfig` (blink threshold `ear_closed`, pause delays, smoothing, calibration
layout, blink and scanning timing) and `UIConfig` (dwell times, safety dwell times, scan settings, suggestion slots). The
suggestion model's parameters are in `prediction/model.py` (`ModelParams`).

## Project structure

```
keyboard_app.py          the keyboard (main program)         main.py            gaze-only demo and shared screens
voice_tool.py            list / test / clone voices          prediction_tool.py manage learned suggestions
eval_tool.py             session metrics and export          check_setup.py     self-check for a new computer
start.bat / start.sh     launchers                           config.py          all settings
gaze/         camera, landmarks, features, calibration, drift, smoothing, presence (pause), camera overlay
ui/           keyboard layouts, dwell selection, renderer, app logic
speech/       system voices (worker process), cloned voices (XTTS-v2), playback
prediction/   learning word and sentence suggestions
inputs/       blink detector and row-column scanner
evaluation/   event log, metrics, copy-typing study
tests/        137 tests (no camera or sound card needed)
```

## Development

```bash
pip install -r requirements.txt
python -m pytest -q          # one test needs scikit-image and is skipped without it
```

The tests use a simulated eye, fake webcams and fake speech workers, so they run on any machine. Real-world behaviour
(calibration accuracy, blink thresholds, audio, voice cloning) must be checked on hardware; see the checklist.

## Troubleshooting

- **`start.bat` closes or shows an error:** it pauses so you can read the message. Run `check_setup.bat`. The usual causes are Python 3.13 or newer (install 3.12) or no internet during the first install.
- **Cannot open the camera:** close Zoom, Teams and the Camera app, allow camera access (Windows: Settings → Privacy → Camera), or try `--camera 1`.
- **"Face not detected":** put even light on your face (no window behind you), the camera at eye level, 50–70 cm away. The camera window shows hints.
- **The dot is inaccurate:** recalibrate with `c` (or `--grid 7x5`), keep your head still, and read the measured accuracy shown at the end of calibration.
- **No sound or voices:** on Linux install `espeak-ng`; run `python voice_tool.py say "Hello"`. Errors are logged to `data/speech_errors.log`.
- **Fullscreen problems:** use `--windowed`.
- **Blink clicks fire by accident or never:** adjust `ear_closed` and `blink_select_min_s` in `config.py`.

## Known limitations and roadmap

- Webcam gaze is typically 1–3 cm accurate, so keys are large; real accuracy depends on the webcam, light and head stability.
- English only on screen and in suggestions (the built-in fonts cannot draw Bangla; XTTS-v2 has no Bangla voice).
- SOS sounds a local alarm only; there is no caregiver notification yet.
- Ideas for later: other scripts and languages, caregiver alerts, an adaptive per-user blink threshold, multiple user profiles,
  an on-screen settings panel, lighter neural voices, faster scanning layouts, a packaged Windows installer.


## Third-party software and licences

MediaPipe (Apache-2.0) for face and iris landmarks, OpenCV, NumPy, pyttsx3 for system voices and wordfreq for the base
vocabulary (its word-list data is CC BY-SA). The optional cloned voices use Coqui XTTS-v2, whose model licence allows
**non-commercial use only**. Please check each package's licence before redistributing.


