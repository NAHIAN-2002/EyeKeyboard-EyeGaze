"""System voices (SAPI5 on Windows, NSSpeechSynthesizer on macOS, eSpeak on Linux) through pyttsx3.

Every utterance runs in a FRESH worker process (speech/say_worker.py). A spare worker is started in the
background while the previous one is speaking, so there is almost no delay. This avoids the classic
pyttsx3 problems (silence after the first sentence, hangs from background threads) and lets STOP kill the
speech instantly.
"""
import atexit
import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from common import Voice

WORKER_SCRIPT = Path(__file__).with_name("say_worker.py")


class _Worker:
    """A running say_worker process with its output read on background threads."""

    def __init__(self, cmd):
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, encoding="utf-8", errors="replace", bufsize=1,
                                     creationflags=flags)
        self._out = queue.Queue()
        self._err = []
        threading.Thread(target=self._pump_out, daemon=True).start()
        threading.Thread(target=self._pump_err, daemon=True).start()
        self.ready = False
        self.killed = False          # ended on purpose (stop button), not a failure

    def _pump_out(self):
        try:
            for line in self.proc.stdout:
                self._out.put(line.strip())
        except (OSError, ValueError):
            pass
        self._out.put(None)

    def _pump_err(self):
        try:
            for line in self.proc.stderr:
                self._err = (self._err + [line.strip()])[-12:]
        except (OSError, ValueError):
            pass

    def alive(self):
        return self.proc.poll() is None

    @property
    def returncode(self):
        return self.proc.poll()

    def error_text(self):
        return " | ".join(l for l in self._err if l)[-300:]

    def send(self, obj):
        try:
            self.proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):
            pass

    def next_line(self, timeout):
        try:
            return self._out.get(timeout=timeout)
        except queue.Empty:
            return ""

    def wait_ready(self, timeout):
        """True when the engine is initialised. Raises RuntimeError with the reason otherwise."""
        if self.ready:
            return True
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            line = self.next_line(0.1)
            if line is None:
                break
            if line == "READY":
                self.ready = True
                return True
            if line.startswith("{") and "error" in line:
                try:
                    raise RuntimeError(json.loads(line)["error"])
                except ValueError:
                    pass
        raise RuntimeError("speech engine did not start" + (": " + self.error_text() if self._err else ""))

    def read_json(self, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            line = self.next_line(0.1)
            if line is None:
                break
            if line.startswith("{"):
                try:
                    return json.loads(line)
                except ValueError:
                    continue
        return None

    def kill(self):
        try:
            if self.alive():
                self.proc.kill()
            self.proc.wait(timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            pass
        for s in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            try:
                s.close()
            except (OSError, ValueError):
                pass


class Pyttsx3Backend:
    name = "system"

    def __init__(self, worker_cmd=None, ready_timeout=30.0, base_timeout=10.0):
        self._cmd = list(worker_cmd) if worker_cmd else [sys.executable, str(WORKER_SCRIPT)]
        self._custom = worker_cmd is not None
        self.ready_timeout, self.base_timeout = ready_timeout, base_timeout
        self._warm = None
        self._current = None
        self._lock = threading.Lock()
        self.spawned = 0
        atexit.register(self.close)

    def available(self):
        return self._custom or importlib.util.find_spec("pyttsx3") is not None

    # ---------- worker management ----------
    def _spawn(self):
        self.spawned += 1
        return _Worker(self._cmd)

    def _take_worker(self):
        w, self._warm = self._warm, None
        return w if (w is not None and w.alive()) else self._spawn()

    def _prewarm(self):
        if self._warm is None or not self._warm.alive():
            try:
                self._warm = self._spawn()
            except OSError:
                self._warm = None

    # ---------- backend API ----------
    def list_voices(self):
        w = self._take_worker()
        try:
            w.wait_ready(self.ready_timeout)
            w.send({"cmd": "voices"})
            reply = w.read_json(15.0)
            if reply is None or "voices" not in reply:
                raise RuntimeError((reply or {}).get("error") or "could not list voices: " + w.error_text())
        except Exception:
            w.kill()
            raise
        self._warm = w                                    # still waiting for a command: reuse it for the next speech
        return [Voice(id=f"sys:{v['id']}", name=v.get("name") or v["id"], kind="system", language=v.get("lang", ""))
                for v in reply["voices"]]

    def speak(self, text, voice_id, rate_wpm, cancel, notify=None):
        w = self._take_worker()
        try:
            w.wait_ready(self.ready_timeout)
        except Exception:
            w.kill()
            raise
        with self._lock:
            self._current = w
        try:
            w.send({"cmd": "speak", "text": text, "rate": int(rate_wpm),
                    "voice": voice_id[4:] if voice_id and voice_id.startswith("sys:") else None})
            if notify:
                notify("speaking")
            self._prewarm()                               # next utterance gets a ready, fresh engine
            deadline = time.monotonic() + self.base_timeout + 0.2 * len(text)
            while w.alive():
                if cancel.is_set():
                    return
                if time.monotonic() > deadline:
                    raise RuntimeError("speech timed out")
                time.sleep(0.02)
            if cancel.is_set() or w.killed:
                return
            if w.returncode != 0:
                raise RuntimeError(self._worker_error(w))
        finally:
            with self._lock:
                if self._current is w:
                    self._current = None
            w.kill()

    @staticmethod
    def _worker_error(w):
        end = time.monotonic() + 0.3
        while time.monotonic() < end:
            line = w.next_line(0.05)
            if line and line.startswith("{") and "error" in line:
                try:
                    return json.loads(line)["error"]
                except ValueError:
                    break
            if line is None:
                break
        return w.error_text() or f"speech process exited with code {w.returncode}"

    def stop(self):
        """Instantly stops speech by ending the worker process (safe to call from any thread)."""
        with self._lock:
            w = self._current
        if w is not None:
            w.killed = True
            w.kill()

    def close(self):
        self.stop()
        w, self._warm = self._warm, None
        if w is not None:
            w.kill()
