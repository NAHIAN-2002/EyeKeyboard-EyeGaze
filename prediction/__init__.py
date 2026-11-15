from config import DATA_DIR
from .model import ModelParams, PersonalSuggester, bucket_of
from .simulate import simulate_typing
from .vocab import PriorVocabulary

MODEL_FILE = DATA_DIR / "personal_model.json"

__all__ = ["ModelParams", "PersonalSuggester", "PriorVocabulary", "bucket_of", "simulate_typing",
           "build_default_suggester", "MODEL_FILE"]


def build_default_suggester(path=MODEL_FILE, learning=True):
    return PersonalSuggester(path, learning=learning)
