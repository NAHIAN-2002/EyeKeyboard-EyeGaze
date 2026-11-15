"""Base vocabulary (the 'prior'): used until the model has learned the user's own words.

Uses the `wordfreq` package when installed (top 10k English words); otherwise a built-in list.
A few everyday-needs words are always ranked high, so 'water', 'toilet', 'nurse'... appear early.
"""
import re

R0 = 20.0                                     # flattens the top of the Zipf curve

AAC_CORE = ("please thank thanks help water toilet bathroom pain hurt hungry thirsty tired cold hot nurse doctor "
            "family medicine blanket pillow bed sleep light door window phone glasses cough itch sit move turn "
            "okay sorry love home food drink eat call tv hospital daughter son wife husband friend").split()

STARTERS = ["i", "can", "please", "thank", "could", "would", "what", "how", "do", "is", "my", "yes", "no"]

_BUILTIN = """the to and of a in i is for that you it on with this be have are was not but at they we my his her as
he she or an will can do if so what all about me one there when your up out would who get which go no just
know take people into year good some could them see other than then now look only come its over think also
back after use two how our work first well way even new want because any these give day most us please thank
help need water pain hungry tired cold hot bed toilet bathroom family nurse doctor yes okay sorry love home
today tomorrow tonight morning night food drink eat sleep medicine blanket pillow light door window phone
glasses tv call friend daughter son wife husband mother father brother sister grandchildren hospital
feel feeling feels better worse sick fine happy sad angry scared comfortable uncomfortable itchy
bring turn open close put move sit stand lie lift hold wait stop start going come here there where why
very much more many some any little big small long short hard easy right left up down again always never
sometimes maybe really thanks hello goodbye morning evening afternoon tonight week month time minute hour
now later soon before after during while still already yet too also again together alone with without
have has had been being am were did does done made make makes say said tell told ask asked talk
speak hear listen watch read write music video game news weather outside inside room kitchen garden
chair table cup glass plate spoon bread rice tea coffee milk juice soup fruit chicken fish
hand arm leg foot back head neck eye ear mouth nose throat chest stomach skin
yesterday monday tuesday wednesday thursday friday saturday sunday
want like love hate need prefer wish hope believe understand remember forget
thing things something nothing everything anyone someone everyone
person man woman child children boy girl baby
shower wash brush teeth clean dirty wet dry warm cool fan heater temperature
walk walking exercise rest relax quiet loud noise dark bright
visit visitor visitors appointment schedule plan ready late early
money bank letter message email text phone call number address
good bad best worst nice kind beautiful lovely wonderful terrible
thank you're i'm i'll i've i'd don't can't won't didn't isn't it's that's what's there's let's""".split()


def load_words(size=10000):
    try:
        from wordfreq import top_n_list
        words = [w for w in top_n_list("en", size + 2000) if re.fullmatch(r"[a-z']+", w) and len(w) <= 20]
        if len(words) > 500:
            return words[:size]
    except Exception:
        pass
    return list(_BUILTIN)


class PriorVocabulary:
    def __init__(self, words=None, size=10000):
        words = list(words) if words is not None else load_words(size)
        seen, ordered = set(), []
        for w in words:
            w = w.lower()
            if w and w not in seen:
                seen.add(w)
                ordered.append(w)
        for k, w in enumerate(AAC_CORE):                    # everyday-needs words rank high from day one
            if w in seen:
                ordered.remove(w)
            ordered.insert(min(30 + 8 * k, len(ordered)), w)
            seen.add(w)
        self.words = ordered
        self.rank = {w: i for i, w in enumerate(ordered)}
        self._z = sum(1.0 / (r + R0) for r in range(len(ordered))) or 1.0

    def __contains__(self, w):
        return w in self.rank

    def p(self, w):
        r = self.rank.get(w)
        return 0.0 if r is None else 1.0 / ((r + R0) * self._z)

    def top(self, k):
        return self.words[:k]

    def with_prefix(self, prefix, limit=40):
        out = []
        for w in self.words:
            if w.startswith(prefix):
                out.append(w)
                if len(out) >= limit:
                    break
        return out
