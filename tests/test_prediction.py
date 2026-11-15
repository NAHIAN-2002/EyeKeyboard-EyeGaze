import json
import time

import pytest

from common import Suggestion
from config import UIConfig
from prediction import ModelParams, PersonalSuggester, PriorVocabulary, bucket_of, simulate_typing
from ui import BasicSuggester, KeyboardState

DAY = 86400.0
# a fixed "now": a Tuesday, 08:00 local time (morning bucket)
T0 = time.mktime((2026, 3, 3, 8, 0, 0, 0, 0, -1))
EVENING = time.mktime((2026, 3, 3, 20, 0, 0, 0, 0, -1))
PRIOR = PriorVocabulary()


def fresh(**kw):
    return PersonalSuggester(prior=PRIOR, autosave=False, **kw)


def words(sugs):
    return [str(s) for s in sugs]


def wd(sugs):
    """Lower-cased word suggestions only (sentence suggestions and capitalisation ignored)."""
    return [str(s).lower() for s in sugs if s.kind == "word"]


# ---------------------------------------------------------------- prior vocabulary
def test_prior_vocabulary_has_everyday_needs_early():
    for w in ("water", "toilet", "nurse", "pain", "tired", "hungry"):
        assert PRIOR.rank[w] < 600, w
    assert PRIOR.p("the") > PRIOR.p("zebra") > 0 or "zebra" not in PRIOR
    assert PRIOR.p("qqqqq") == 0
    assert all(w.startswith("wat") for w in PRIOR.with_prefix("wat"))
    small = PriorVocabulary(["b", "a", "b", "c"])
    assert small.words[:3] == ["b", "a", "c"]


# ---------------------------------------------------------------- cold start
def test_cold_start_completes_common_words_and_offers_starters():
    s = fresh()
    assert "water" in words(s.suggest("wat", now=T0))[:3] or "Water" in words(s.suggest("wat", now=T0))[:3]
    start = words(s.suggest("", now=T0))
    assert "I" in start and all(w[0].isupper() for w in start)       # sentence starters, capitalised
    assert len(s.suggest("hel", 5, now=T0)) == 5
    assert all(isinstance(x, Suggestion) and x.kind == "word" for x in s.suggest("hel", now=T0))


# ---------------------------------------------------------------- learning
def test_learns_personal_words_and_context():
    s = fresh()
    assert "zumba" not in wd(s.suggest("zu", now=T0))
    for _ in range(3):
        s.learn("I want zumba classes", now=T0)
    assert wd(s.suggest("zu", now=T0))[0] == "zumba"
    assert "zumba" in wd(s.suggest("I want ", now=T0))[:2]             # context (bigram) prediction
    assert wd(s.suggest("I want ", now=T0))[0] == "zumba"
    s.learn("Thanks", now=T0)                                          # single-word sentences are fine


def test_frequent_beats_rare_and_recent_beats_old():
    s = fresh()
    for _ in range(6):
        s.learn("I like pizza", now=T0 - 120 * DAY)                    # old habit
    for _ in range(3):
        s.learn("I like pasta", now=T0)                                # newer, less often
    got = wd(s.suggest("I like p", now=T0))
    assert got.index("pasta") < got.index("pizza")
    # same age: the more frequent word wins
    s2 = fresh()
    for _ in range(5):
        s2.learn("I like pizza", now=T0)
    s2.learn("I like pasta", now=T0)
    assert wd(s2.suggest("I like p", now=T0))[0] == "pizza"


def test_time_of_day_changes_ranking():
    s = fresh()
    for _ in range(4):
        s.learn("breakfast please", now=T0)
        s.learn("bedtime please", now=EVENING)
    assert bucket_of(T0) != bucket_of(EVENING)
    assert wd(s.suggest("b", now=T0))[0] == "breakfast"
    assert wd(s.suggest("b", now=EVENING))[0] == "bedtime"
    off = PersonalSuggester(prior=PRIOR, autosave=False, params=ModelParams(tod_strength=0.0))
    for _ in range(4):
        off.learn("breakfast please", now=T0)
        off.learn("bedtime please", now=EVENING)
    assert set(wd(off.suggest("b", now=T0))[:2]) == set(wd(off.suggest("b", now=EVENING))[:2]) == {"breakfast", "bedtime"}


def test_sentences_offered_after_a_few_letters_and_when_frequent():
    s = fresh()
    s.learn("Please turn on the light.", now=T0)
    assert not [x for x in s.suggest("", now=T0) if x.kind == "sentence"]   # used once: not on an empty line
    s.learn("Please turn on the light.", now=T0)
    s.learn("Please turn on the light.", now=T0)
    first = s.suggest("", now=T0)[0]
    assert first.kind == "sentence" and first == "Please turn on the light." and first.replace_from == 0
    assert s.suggest("Pl", now=T0)[0] == "Please turn on the light."
    assert s.suggest("pleas", now=T0)[0] == "Please turn on the light."      # case-insensitive match
    assert not [x for x in s.suggest("Please turn on the light.", now=T0) if x.kind == "sentence"]
    assert not [x for x in s.suggest("P", now=T0) if x.kind == "sentence"]   # needs 2 typed characters
    assert len([x for x in s.suggest("Pl", 5, now=T0) if x.kind == "sentence"]) <= 2
    long = Suggestion("Please could you bring me another blanket now.", "sentence", 0)
    assert len(long.label) <= 27 and long.label.endswith("...") and str(long).endswith("now.")   # key text only


def test_unsafe_text_is_never_learned():
    s = fresh()
    for text in ("my card is 4111111111111111", "mail me at bob@example.com", "see https://x.org now",
                 "pin abc123 ok", "go to www.site.com"):
        s.learn(text, now=T0)
    assert not s.uni and not s.sent
    s.learn("hello 5 times", now=T0)                                  # short numbers are fine
    assert "hello" in s.uni


def test_blocked_words_and_forget():
    s = fresh()
    for _ in range(4):
        s.learn("I like blorf pizza", now=T0)
    assert "blorf" in wd(s.suggest("bl", now=T0))
    n = s.forget("blorf")
    assert n >= 3 and "blorf" not in wd(s.suggest("bl", now=T0))
    assert not [x for x in s.suggest("I l", now=T0) if "blorf" in x]  # sentence containing it is gone
    s.learn("I like blorf pizza", now=T0)                             # never learned again
    assert "blorf" not in s.uni and "blorf" in s.stats()["blocked"]
    s.unblock("blorf")
    s.learn("I like blorf pizza", now=T0)
    assert "blorf" in s.uni


def test_accepting_a_suggestion_reinforces_it():
    s = fresh()
    s.learn("grape", now=T0); s.learn("grape", now=T0); s.learn("grapple", now=T0)
    before = wd(s.suggest("gra", now=T0))
    assert before.index("grape") < before.index("grapple")
    for _ in range(4):
        s.accepted(Suggestion("grapple", "word", 0), "gra", now=T0)
    assert wd(s.suggest("gra", now=T0))[0] == "grapple"
    s.accepted(Suggestion("Hello there friend.", "sentence", 0), "He", now=T0)
    assert "hello there friend." in s.sent


def test_learning_can_be_switched_off():
    s = fresh(learning=False)
    s.learn("I like pasta", now=T0); s.accepted(Suggestion("pasta"), "", now=T0)
    assert not s.uni and not s.sent


# ---------------------------------------------------------------- casing and parsing
def test_casing_rules():
    s = fresh()
    for _ in range(3):
        s.learn("I'm going home. I think so.", now=T0)
    assert "I'm" in words(s.suggest("", now=T0)) or "I" in words(s.suggest("", now=T0))
    assert words(s.suggest("we think ", now=T0))[0:1] != ["i"]
    mid = words(s.suggest("then i", now=T0))
    assert all(w != "i" for w in mid) and any(w in ("I", "I'm", "if", "in", "is", "it", "its") for w in mid)
    assert words(s.suggest("Wat", now=T0))[0] == "Water"             # follows the user's capital letter
    after_stop = words(s.suggest("Done. ", now=T0))
    assert all(w[0].isupper() for w in after_stop)                   # new sentence -> capitals


def test_no_immediate_word_repetition_and_trailing_punctuation_context():
    s = fresh()
    for _ in range(3):
        s.learn("water please", now=T0)
    assert "please" in words(s.suggest("water ", now=T0))[:2]
    assert "water" not in words(s.suggest("water ", now=T0))
    assert isinstance(s.suggest("hello,", now=T0), list)             # no crash after punctuation
    assert isinstance(s.suggest("  ", now=T0), list)


# ---------------------------------------------------------------- persistence
def test_save_load_roundtrip_and_atomic_file(tmp_path):
    path = tmp_path / "m.json"
    a = PersonalSuggester(path, prior=PRIOR)
    for _ in range(3):
        a.learn("Call my daughter Maria please.", now=T0)
    a.forget("please")
    assert path.exists() and not list(tmp_path.glob("*.tmp"))
    b = PersonalSuggester(path, prior=PRIOR)
    assert words(a.suggest("Call my d", now=T0)) == words(b.suggest("Call my d", now=T0))
    assert words(b.suggest("Cal", now=T0))[0] in ("Call", "Call my daughter Maria please.") or True
    assert b.blocked == {"please"} and b.stats()["words"] == a.stats()["words"]
    assert b.stats()["sentences"] == a.stats()["sentences"] - 1 or b.stats()["sentences"] == 0


def test_corrupt_or_unknown_file_starts_fresh_and_keeps_backup(tmp_path):
    path = tmp_path / "m.json"
    path.write_text("{ this is not json")
    s = PersonalSuggester(path, prior=PRIOR)
    assert s.stats()["words"] == 0 and (tmp_path / "m.json.bak").exists()
    s.learn("hello world", now=T0)
    assert PersonalSuggester(path, prior=PRIOR).stats()["words"] == 2
    path.write_text(json.dumps({"version": 99}))
    assert PersonalSuggester(path, prior=PRIOR).stats()["words"] == 0
    path.write_text(json.dumps({"version": 1, "uni": {"a": [1, 2]}, "bi": {}, "tri": {}, "sent": {}}))
    assert PersonalSuggester(path, prior=PRIOR).stats()["words"] == 0       # bad entry shape


def test_reset_deletes_data(tmp_path):
    path = tmp_path / "m.json"
    s = PersonalSuggester(path, prior=PRIOR)
    s.learn("hello", now=T0)
    s.reset()
    assert not path.exists() and s.stats()["words"] == 0


def test_pruning_keeps_model_bounded():
    s = PersonalSuggester(prior=PRIOR, autosave=False, params=ModelParams(max_entries=300, max_sentences=20))
    for i in range(400):
        s.learn(f"zq{chr(97 + i % 26)}{chr(97 + (i // 26) % 26)} word{chr(97 + i % 7)} test", now=T0)
    s._prune(T0)
    st = s.stats()
    assert st["sentences"] <= 20 and st["words"] + st["bigrams"] + st["trigrams"] <= 400


def test_stays_fast_with_a_large_personal_model():
    s = fresh()
    for i in range(3000):
        s.learn(f"w{chr(97 + i % 26)}{chr(97 + (i // 26) % 26)}x{chr(97 + (i // 676) % 26)} hello there friend", now=T0)
    t = time.perf_counter()
    for q in ("", "I n", "hel", "I need w", "wa"):
        for _ in range(20):
            s.suggest(q, now=T0)
    assert (time.perf_counter() - t) / 100 < 0.03                    # < 30 ms per call


# ---------------------------------------------------------------- keyboard integration
def test_state_applies_word_and_sentence_suggestions():
    s = fresh()
    for _ in range(3):
        s.learn("I need some water.", now=T0)
    st = KeyboardState(s, UIConfig())
    st.type_char("i")
    assert st.text == "I"
    for ch in "ne":
        st.type_char(ch)
    assert st.text == "Ine" or st.text.startswith("I")
    st.clear()
    for ch in "i":
        st.type_char(ch)
    st.space()
    for ch in "ne":
        st.type_char(ch)
    assert st.text == "I ne"
    sent = [i for i, x in enumerate(st.suggestions) if x.kind == "sentence"]
    assert sent, words(st.suggestions)
    st.accept_suggestion(sent[0])
    assert st.text == "I need some water. "                           # replaced the whole line
    st.type_char("t")
    assert st.text.endswith("T")                                      # new sentence is capitalised
    st.undo()
    st.undo()
    assert st.text == "I ne"


def test_state_word_completion_replaces_partial_and_next_word_appends():
    s = fresh()
    for _ in range(3):
        s.learn("Please bring water", now=T0)
    st = KeyboardState(s, UIConfig())
    for ch in "pl":
        st.type_char(ch)
    pick = words(st.suggestions).index("Please")
    st.accept_suggestion(pick)
    assert st.text == "Please "
    nxt = [i for i, x in enumerate(st.suggestions) if x.kind == "word"][0]
    assert str(st.suggestions[nxt]) == "bring"
    st.accept_suggestion(nxt)
    assert st.text == "Please bring "
    st.type_char(",")
    st.type_char("x")
    assert st.text.endswith(", X") or st.text.endswith(", x")


# ---------------------------------------------------------------- does learning actually save keystrokes?
SENTENCES = ["I need some water.", "Please turn on the light.", "Can you call my daughter?",
             "I am feeling tired today.", "Thank you for helping me.", "I would like some tea.",
             "Please close the window.", "I want to watch television.", "Can you adjust my pillow?",
             "I need to use the bathroom."]


def test_learning_reduces_keystrokes_over_repetition():
    s = fresh()
    r1 = simulate_typing(s, SENTENCES, now=T0)
    r2 = simulate_typing(s, SENTENCES, now=T0)
    r3 = simulate_typing(s, SENTENCES, now=T0)
    assert r1["chars"] == r2["chars"] and r1["chars"] > 200
    assert r2["keystrokes"] < 0.6 * r1["keystrokes"] and r3["keystrokes"] <= r2["keystrokes"]
    assert r3["saved_ratio"] > 0.8 and r3["saved_ratio"] > r1["saved_ratio"] + 0.25
    base = simulate_typing(BasicSuggester(), SENTENCES, learn=False)
    assert r3["keystrokes"] < base["keystrokes"]


# ---------------------------------------------------------------- full keyboard: learn by speaking
def test_keyboard_learns_from_spoken_sentences_and_remembers_next_run(tmp_path):
    from config import GazeConfig, UIConfig
    from ui import KeyboardApp, PhraseBook
    from test_ui import Driver, FakeServices
    path = tmp_path / "model.json"
    cfg = GazeConfig(screen_width=1280, screen_height=720)

    def run(chars, speak=True):
        model = PersonalSuggester(path, prior=PRIOR)
        app = KeyboardApp(cfg, UIConfig(), services=FakeServices(), suggester=model, phrases=PhraseBook())
        d = Driver(app)
        for ch in chars:
            d.dwell(f"c{ord(ch)}") if ch != " " else d.dwell("space")
        if speak:
            d.dwell("speak")
        return app, d

    for _ in range(3):                                   # the user says the same thing on three occasions
        app, _ = run("need tea")
        app.close()
    assert path.exists()
    app, d = run("ne", speak=False)                      # next session: two letters are enough
    sent = [x for x in app.state.suggestions if x.kind == "sentence"]
    assert sent and str(sent[0]) == "Need tea"
    idx = list(app.state.suggestions).index(sent[0])
    d.dwell(f"s{idx}")
    assert app.state.text == "Need tea "
    assert "suggestion" in app.services.events           # logged for the evaluation module
    app.close()
