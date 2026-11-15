"""Cloned voices with Coqui XTTS-v2 (optional: `pip install -r requirements-voice.txt`).

* Runs locally. The model (~1.8 GB) is downloaded ONCE by `python voice_tool.py setup-clone`; after that
  everything works offline.
* Only quick phrases are cached on disk (so emergency phrases play instantly). Anything else the user
  types is never written to disk.
* XTTS-v2 is licensed for non-commercial use (Coqui CPML); setup-clone asks the user to confirm that.
"""
import hashlib
import importlib.util
import os
import threading
import time

import numpy as np

from common import Voice
from config import DATA_DIR
from .audio import load_audio, write_wav
from .player import AudioPlayer

LICENSE_MARKER = DATA_DIR / "xtts_license_accepted"


class XTTSBackend:
    name = "clone"
    MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"

    def __init__(self, store, player=None, generate_fn=None, license_marker=None):
        self.store = store
        self.player = player or AudioPlayer()
        self._injected = generate_fn is not None
        self._generate = generate_fn or self._xtts_generate
        self._license_marker = license_marker or LICENSE_MARKER
        self._model = None
        self._lock = threading.RLock()
        self._cacheable = set()

    # ---------- availability ----------
    def available(self):
        if self._injected:
            return True
        have = all(importlib.util.find_spec(m) is not None for m in ("TTS", "sounddevice"))
        return have and self._license_marker.exists()

    def list_voices(self):
        return [Voice(f"clone:{p.id}", p.name, "cloned", p.language) for p in self.store.list()]

    # ---------- synthesis ----------
    def load_model(self):
        """Load (and on first use download) XTTS-v2. Only call after the licence was accepted."""
        with self._lock:
            if self._model is None:
                os.environ["COQUI_TOS_AGREED"] = "1"      # the user accepted the licence in setup-clone
                import torch
                from TTS.api import TTS
                dev = "cuda" if torch.cuda.is_available() else "cpu"
                self._model = TTS(self.MODEL_NAME).to(dev)
            return self._model

    def _xtts_generate(self, text, ref_paths, language, speed):
        with self._lock:
            self.load_model()
            kwargs = dict(text=text, speaker_wav=[str(p) for p in ref_paths], language=language)
            try:
                wav = self._model.tts(speed=speed, **kwargs)
            except TypeError:                              # older versions have no speed argument
                wav = self._model.tts(**kwargs)
            sr = getattr(getattr(self._model, "synthesizer", None), "output_sample_rate", 24000)
            return np.asarray(wav, dtype=np.float32), int(sr)

    @staticmethod
    def _speed(rate_wpm):
        return round(min(max(rate_wpm / 170.0, 0.7), 1.5) / 0.05) * 0.05

    def _cache_path(self, profile, text, speed):
        key = hashlib.sha1(f"{profile.id}|{profile.language}|{speed:.2f}|{text}".encode("utf-8")).hexdigest()
        return self.store.cache_dir(profile.id) / f"{key}.wav"

    def _audio_for(self, profile, text, rate_wpm, notify=None):
        speed = self._speed(rate_wpm)
        cacheable = text in self._cacheable
        path = self._cache_path(profile, text, speed) if cacheable else None
        if path is not None and path.exists():
            try:
                return load_audio(path)
            except (OSError, RuntimeError, ValueError):
                pass
        if notify:
            notify("preparing")
        with self._lock:
            samples, sr = self._generate(text, self.store.ref_paths(profile), profile.language, speed)
        if path is not None:
            try:
                write_wav(path, samples, sr)
            except OSError:
                pass
        return samples, sr

    def speak(self, text, voice_id, rate_wpm, cancel, notify=None):
        profile = self.store.get(voice_id.split(":", 1)[1]) if voice_id and ":" in voice_id else None
        if profile is None:
            raise LookupError("Cloned voice not found")
        samples, sr = self._audio_for(profile, text, rate_wpm, notify)
        if cancel.is_set():
            return
        if notify:
            notify("speaking")
        self.player.play(samples, sr, cancel)

    def stop(self):
        self.player.stop()

    # ---------- quick-phrase cache ----------
    def prewarm(self, voice_id, texts, rate_wpm=170, should_pause=lambda: False):
        """Generate quick phrases in the background so they play instantly. Returns the thread."""
        profile = self.store.get(voice_id.split(":", 1)[1]) if voice_id and ":" in voice_id else None
        if profile is None:
            return None
        self._cacheable.update(texts)

        def run():
            for t in list(texts):
                while should_pause():
                    time.sleep(0.2)
                try:
                    self._audio_for(profile, t, rate_wpm)
                except Exception:
                    return

        th = threading.Thread(target=run, daemon=True, name="prewarm")
        th.start()
        return th
