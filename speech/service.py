"""SpeechServices: the object the keyboard talks to for speaking, voices and the SOS alarm.

Threading model: one worker thread executes every backend call, so non-thread-safe TTS engines are safe.
speak() never blocks the UI: it cancels whatever is playing, then queues the new utterance.
"""
import queue
import threading
import time
from concurrent.futures import Future

from ui.services import ConsoleServices
from .settings import RATE_MAX, RATE_MIN, RATE_STEP, SpeechSettings

PREVIEW_TEXT = "Hello, this is my voice."


class SpeechServices(ConsoleServices):
    def __init__(self, backends, settings=None, settings_path=None, alarm=None, phrases=None, error_log=None):
        super().__init__(alarm)
        self._error_log = error_log
        self.backends = {b.name: b for b in backends}
        self.settings = settings or SpeechSettings()
        self._settings_path = settings_path
        self._phrases = list(phrases or [])
        self._q = queue.Queue()
        self._lock = threading.Lock()
        self._pending = 0
        self._state = "idle"
        self._cancel = threading.Event()
        self._current = None
        self._last_error = ""
        self._voices = None
        self._thread = threading.Thread(target=self._worker, daemon=True, name="speech")
        self._thread.start()
        self._voices_future = self._submit(self._collect_voices)      # engine start-up off the UI thread

    # ---------- worker plumbing ----------
    def _worker(self):
        while True:
            job = self._q.get()
            if job is None:
                return
            if job[0] == "call":
                _, fn, fut = job
                try:
                    fut.set_result(fn())
                except Exception as e:
                    fut.set_exception(e)
            else:
                self._run_speak(*job[1:])

    def _submit(self, fn):
        fut = Future()
        self._q.put(("call", fn, fut))
        return fut

    def _set_state(self, s):
        with self._lock:
            if self._pending > 0:
                self._state = s

    def _fail(self, e):
        self._last_error = f"{type(e).__name__}: {e}"
        if self._error_log:                                 # a plain-text trail for troubleshooting (no spoken text)
            try:
                with open(self._error_log, "a", encoding="utf-8") as f:
                    f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + self._last_error[:500] + "\n")
            except OSError:
                pass
        self.on_event("speech_error", {"error": self._last_error})

    def _backend_for(self, voice_id):
        if voice_id and voice_id.startswith("clone:") and "clone" in self.backends:
            return self.backends["clone"]
        return self.backends.get("system") or next(iter(self.backends.values()))

    def _run_speak(self, text, voice_id, rate, cancel):
        backend = None
        try:
            if cancel.is_set():
                return
            backend = self._backend_for(voice_id)
            self._current = backend
            try:
                backend.speak(text, voice_id, rate, cancel, self._set_state)
            except Exception as e:
                self._fail(e)
                system = self.backends.get("system")
                if system is not None and backend is not system and not cancel.is_set():
                    try:                                      # fall back to the system voice
                        self._current = system
                        system.speak(text, None, rate, cancel, self._set_state)
                    except Exception as e2:
                        self._fail(e2)
        finally:
            self._current = None
            with self._lock:
                self._pending = max(0, self._pending - 1)
                if self._pending == 0:
                    self._state = "idle"

    # ---------- speaking ----------
    def speak(self, text):
        text = (text or "").strip()
        if not text:
            return
        with self._lock:
            self._cancel.set()                                # interrupt the previous utterance
            cancel = self._cancel = threading.Event()
            self._pending += 1
            self._state = "speaking"
            prev = self._current
        if prev is not None:
            prev.stop()
        self._q.put(("speak", text, self.settings.voice_id or None, self.settings.rate_wpm, cancel))

    def stop_speech(self):
        with self._lock:
            self._cancel.set()
            cur = self._current
        if cur is not None:
            cur.stop()

    def is_speaking(self):
        return self._pending > 0

    def status(self):
        return self._state if self._pending > 0 else "idle"

    def pop_error(self):
        err, self._last_error = self._last_error, ""
        return err

    # ---------- voices / speed ----------
    def _collect_voices(self):
        voices = []
        for b in self.backends.values():
            try:
                voices += b.list_voices()
            except Exception as e:
                self._fail(e)
        return voices

    def list_voices(self, refresh=False):
        if refresh or self._voices is None:
            fut = self._submit(self._collect_voices) if refresh else self._voices_future
            try:
                self._voices = fut.result(timeout=15)
            except Exception as e:
                self._fail(e)
                return []
        return list(self._voices)

    def voice_id(self):
        return self.settings.voice_id or ""

    def set_voice(self, voice_id):
        if voice_id not in {v.id for v in self.list_voices()}:
            raise ValueError("Unknown voice")
        self.settings.voice_id = voice_id
        self._save()
        self.prewarm_phrases()

    @property
    def rate_wpm(self):
        return self.settings.rate_wpm

    def adjust_rate(self, steps):
        self.settings.rate_wpm = min(max(self.settings.rate_wpm + RATE_STEP * int(steps), RATE_MIN), RATE_MAX)
        self._save()

    def prewarm_phrases(self):
        clone = self.backends.get("clone")
        vid = self.settings.voice_id
        if clone is not None and vid.startswith("clone:") and self._phrases and hasattr(clone, "prewarm"):
            clone.prewarm(vid, self._phrases, self.settings.rate_wpm, should_pause=lambda: self._pending > 0)

    def _save(self):
        if self._settings_path:
            try:
                self.settings.save(self._settings_path)
            except OSError as e:
                self._fail(e)

    def close(self):
        self.stop_speech()
        self._q.put(None)
        self._thread.join(timeout=3)
        for b in self.backends.values():
            if callable(getattr(b, "close", None)):
                try:
                    b.close()
                except Exception:
                    pass
        super().close()
