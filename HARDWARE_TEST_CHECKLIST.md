# Hardware test checklist

Everything below was verified only with synthetic data and fake devices. Work through this list on the real
computer, webcam and speakers, and write down your results. "Tune" names the setting to change if a step fails.

| # | Test | Pass when | If it fails (tune) | Result |
|---|------|-----------|--------------------|--------|
| 0 | Run `check_setup.bat` (or `python check_setup.py`) | every line [ OK ]; you hear 3 test sentences; face found in most camera frames | follow the hint printed under each [FAIL] | |
| 1 | `python -m pytest -q` | all tests pass (1 may skip) | check Python 3.10-3.12 and `pip install -r requirements.txt` | |
| 2 | `python main.py --windowed`: sit 60 cm away in normal light | face found, 20+ fps shown | more light, `--camera N`, lower `frame_width` in config | |
| 3 | Calibrate (default: 12 dots + 9 accuracy-check dots, about 1 minute; `--calib 9` for the classic). Note the **measured accuracy** and the per-region numbers (esp. top). Watch the camera window while calibrating | accuracy under about 100 px; top not much worse than the rest; dot lands within one key width, also in the corners | press `a` to re-run the accuracy check, `--calib 20`, more even light, camera at eye level, keep head still; check hints in the camera window | |
| 4 | Move your head a little, press `a` (accuracy re-check) or `d` | the error shown after `a` is lower than before; dot is centred again | recalibrate; keep the head steadier | |
| 5 | Look off-screen 1 s, return; close eyes 2 s; turn head | paused messages appear, input resumes ~0.8 s after steady gaze, no keys typed while paused | `off_screen_grace_s`, `closed_grace_s`, `yaw_limit` | |
| 5b | Pointer steadiness: look at one key for 10 s, then try `]` and `[` | pointer stays within a key's width; level 2 follows quickly, level 3+ is steadier; note the best level | `--smooth N`, `--resolution`, light |
| 5c | Key size: type a sentence at `large`, then `k` (xlarge), fullscreen | you can hit keys with few mistakes; note the size you prefer | `--keys` |
| 6 | `python keyboard_app.py`: type a sentence at the default 1.0 s dwell | few accidental keys; each press feels deliberate | `+` / `-` or `--dwell`; bigger calibration grid | |
| 7 | SPEAK, then a phrase, then SPEAK again (5+ times in a row); STOP; change voice and speed in PHRASES > VOICE, speak again after STOP | speech plays, STOP ends it within a word, no hang afterwards (check especially on Windows) | report it: `speech/system_tts.py` (consider one process per utterance) | |
| 8 | Cloned voice: `setup-clone`, `clone` with 15-30 s of clean speech, pick it, speak a phrase and a typed sentence | sounds like the person, generates in an acceptable time, quick phrases instant after the first run | cleaner/longer recordings, GPU, shorter sentences | |
| 9 | Say the same sentence 3 times with SPEAK; start typing it again | it is offered after two letters | `python prediction_tool.py stats` | |
| 10 | `--input scan` with an external switch (or Space) | highlight steps at a comfortable speed; SOS needs two clicks; scanning sleeps when idle | `--scan-interval`, `scan_*` in config | |
| 11 | Scanning with blinks for 2 minutes of normal looking | natural blinks never click; a 0.6 s blink always clicks | `ear_closed`, `blink_select_min_s`, `--blink-style double` | |
| 12 | SOS 2.5 s, hear the alarm, cancel it; REST and WAKE | alarm audible, cancel works, rest dims, wake needs 3 s | volume/device; `sos_dwell_s` | |
| 13 | `--study 10 --label test`, then `python eval_tool.py summary` | summary prints WPM and error rate | - | |
| 14 | 30-minute session | no crashes, CPU stays reasonable, the user is not exhausted | `--auto-rest`, longer dwell, scanning | |
| 15 | With a real user (with consent): note comfort, errors, fatigue, which settings you changed | a short written report | - | |

Record your final values for anything you changed (setting, default, your value) so the next version can use them
as defaults.
