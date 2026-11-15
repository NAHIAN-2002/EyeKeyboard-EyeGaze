"""Placeholder suggestion engine. Module 4 (prediction) replaces this with a learning model.

Interface every suggester must provide:
    suggest(text, n) -> list[str]     completions for the word being typed / next words
    learn(sentence)  -> None          called when the user speaks a sentence
"""
import re

_COMMON = ("the be to of and a in that have I it for not on with he as you do at this but his by from they "
           "we say her she or an will my one all would there their what so up out if about who get which go "
           "me when make can like time no just him know take people into year your good some could them see "
           "other than then now look only come its over think also back after use two how our work first well "
           "way even new want because any these give day most us please thank help need water pain hungry "
           "tired cold hot bed toilet family nurse doctor yes okay sorry love home today tomorrow").split()
_STARTERS = ["I", "Can", "Please", "Thank", "Could"]
_FOLLOWERS = ["the", "I", "to", "and", "a"]


class BasicSuggester:
    def __init__(self):
        self._rank = {w.lower(): i for i, w in enumerate(_COMMON)}
        self._used = {}

    def _score(self, word):
        return self._used.get(word.lower(), 0) * 10 ** 6 - self._rank.get(word.lower(), 10 ** 5)

    def suggest(self, text, n=5):
        m = re.search(r"[A-Za-z']+$", text)
        if m:
            partial = m.group(0)
            pool = {w.lower() for w in _COMMON} | set(self._used)
            hits = sorted((w for w in pool if w.startswith(partial.lower()) and w != partial.lower()),
                          key=self._score, reverse=True)[:n]
            if partial[0].isupper():
                hits = [h.capitalize() for h in hits]
            return hits
        stripped = text.rstrip(" ")
        if not stripped or stripped[-1] in ".?!":
            return _STARTERS[:n]
        return _FOLLOWERS[:n]

    def learn(self, sentence):
        for w in re.findall(r"[A-Za-z']+", sentence):
            self._used[w.lower()] = self._used.get(w.lower(), 0) + 1
