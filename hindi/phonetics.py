"""Approximate spelling features. These are scoring heuristics, not a Hindi parser."""

import re
import unicodedata
from difflib import SequenceMatcher

from .metrics import distance

groups = {
    "k": "कख",
    "g": "गघ",
    "n": "ङञणनंँ",
    "c": "चछ",
    "j": "जझ",
    "t": "टठतथ",
    "d": "डढदध",
    "p": "पफ",
    "b": "बभ",
    "m": "म",
    "y": "य",
    "r": "रऋृ",
    "l": "लळ",
    "v": "व",
    "s": "शषस",
    "h": "ह",
}
letters = {ch: k for k, chars in groups.items() for ch in chars}


def skeleton(s):
    s = "".join(letters.get(ch, ch) for ch in unicodedata.normalize("NFD", s))
    s = re.sub("[^a-z]", "", s).translate(str.maketrans("wqfz", "vkpj"))
    s = re.sub("([kgcjtdpbs])h", r"\1", s)
    return re.sub(r"(.)\1+", r"\1", re.sub("[aeiou]", "", s))


vowels = dict(
    zip("अआइईउऊएऐओऔऑऍ", ("a", "aa", "i", "ii", "u", "uu", "e", "ai", "o", "au", "o", "e"))
)
matras = dict(zip("ािीुूेैोौॉॅृ", ("aa", "i", "ii", "u", "uu", "e", "ai", "o", "au", "o", "e", "ri")))
consonants = {k: v for k, v in letters.items() if k not in "ऋृंँ"}


def normalize_roman(s):
    s = re.sub("([kgcjtdpbs])h", r"\1", s.translate(str.maketrans("wqfz", "vkpj")))
    return s.replace("ee", "ii").replace("oo", "uu")


def romanize(word, keep_schwa, *, mapping=consonants):
    chars = unicodedata.normalize("NFD", word).replace("़", "")
    parts = []
    for i, ch in enumerate(chars):
        nxt = chars[i + 1 : i + 2]
        if ch in mapping:
            parts.append(mapping[ch])
            if keep_schwa and nxt and nxt != "्" and nxt not in matras:
                parts.append("a")
        elif ch in "ंँ":
            parts.append("n")
        elif ch == "ऋ":
            parts.append("ri")
        else:
            parts.append(matras.get(ch, vowels.get(ch, "")))
    return "".join(parts)


def collapse_vowels(s):
    return re.sub(r"([aiu])\1+", r"\1", s)


def similarities(native, roman):
    a, b = skeleton(native), skeleton(roman)
    consonant = SequenceMatcher(None, a, b).ratio() if a and b else 0.0
    target = normalize_roman(roman)
    with_schwa, without_schwa = [romanize(native, k) for k in (True, False)]

    def sim(x, y):
        return 1 - distance(x, y) / max(len(x), len(y)) if x and y else 0.0

    literal = max(sim(with_schwa, target), sim(without_schwa, target))
    # Preserve internal implicit a, suppress final schwa, allow alternate long-vowel spellings.
    short_match = sim(collapse_vowels(with_schwa), collapse_vowels(target))
    exact = float(bool(with_schwa) and collapse_vowels(with_schwa) == collapse_vowels(target))
    return consonant, literal, short_match, exact


DIGRAPHS = {
    "kh": "ख",
    "gh": "घ",
    "jh": "झ",
    "th": "थठ",
    "dh": "धढ",
    "bh": "भ",
    "sh": "शष",
    "ch": "चछ",
    "ph": "फ",
}
DETAILED = {
    **consonants,
    **dict(
        zip("खघछझठढथधफभशषच", "kh gh chh jh th dh th dh ph bh sh sh ch".split(), strict=True)
    ),
}


def spelling_feature(direction, native, roman):
    """Reward explicit Roman cues or compare a more detailed Roman rendering."""
    if direction == "r2i":
        return sum(
            pair in roman and any(c in native for c in letters)
            for pair, letters in DIGRAPHS.items()
        )

    def clean(text):
        return collapse_vowels(
            text.replace("ee", "ii")
            .replace("oo", "uu")
            .replace("w", "v")
            .replace("chh", "ch")
            .replace("ph", "f")
        )

    expected = clean(romanize(native, True, mapping=DETAILED))
    actual = clean(roman)
    return 1 - distance(expected, actual) / max(len(expected), len(actual), 1)
