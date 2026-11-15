from pathlib import Path

from config import DATA_DIR
from .clone_tts import XTTSBackend
from .service import PREVIEW_TEXT, SpeechServices
from .settings import SpeechSettings
from .system_tts import Pyttsx3Backend
from .voice_profiles import VoiceProfile, VoiceStore

SETTINGS_FILE = DATA_DIR / "speech_settings.json"
ERROR_LOG = DATA_DIR / "speech_errors.log"

__all__ = ["PREVIEW_TEXT", "SpeechServices", "SpeechSettings", "Pyttsx3Backend", "XTTSBackend",
           "VoiceProfile", "VoiceStore", "build_default_services", "SETTINGS_FILE", "ERROR_LOG"]


def build_default_services(phrases=None, store=None, settings_path=SETTINGS_FILE):
    """System voices (+ cloned voices if set up). Returns None if no speech engine is available."""
    store = store or VoiceStore()
    backends = []
    system = Pyttsx3Backend()
    if system.available():
        backends.append(system)
    clone = XTTSBackend(store)
    if clone.available() and store.list():
        backends.append(clone)
    if not backends:
        return None
    svc = SpeechServices(backends, SpeechSettings.load(settings_path), settings_path, phrases=phrases,
                         error_log=ERROR_LOG)
    svc.prewarm_phrases()
    return svc
