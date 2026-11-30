"""Rule-based generators of Swedish grammatical errors.

Each corruption takes a list of whitespace tokens and a `random.Random` and returns a new
token list, or None when it does not apply to the text. `corrupt()` chains several of them.
The rules mimic common learner errors: agreement, definiteness, verb form, pronoun case,
V2 word order, adverb placement, prepositions, split compounds and missing/extra words.
"""

import random
import re

_TOKEN = re.compile(r"^(\W*)(.*?)(\W*)$")

# Function words that are swapped for a wrong alternative (gender, case, number, tense).
WORD_SWAPS = {
    "en": ["ett"], "ett": ["en"], "den": ["det", "de"], "det": ["den"], "de": ["dem", "den"],
    "dem": ["de"], "denna": ["detta", "dessa"], "detta": ["denna"], "dessa": ["denna"],
    "sin": ["sitt", "sina", "hans"], "sitt": ["sin", "sina"], "sina": ["sin", "sitt"],
    "min": ["mitt", "mina"], "mitt": ["min"], "mina": ["min"], "din": ["ditt"], "ditt": ["din"],
    "vår": ["vårt"], "vårt": ["vår"], "våra": ["vår"], "hans": ["sin"], "hennes": ["sin"],
    "deras": ["sin", "sina"], "någon": ["något"], "något": ["någon"], "ingen": ["inget"],
    "inget": ["ingen"], "vilken": ["vilket"], "vilket": ["vilken"], "han": ["honom"],
    "honom": ["han"], "hon": ["henne"], "henne": ["hon"], "jag": ["mig"], "mig": ["jag"],
    "vi": ["oss"], "oss": ["vi"], "är": ["vara", "var"], "har": ["ha", "hade"], "hade": ["har"],
    "blir": ["bli"], "blev": ["blir"], "mycket": ["många"], "många": ["mycket"],
    "mer": ["fler"], "fler": ["mer"], "kan": ["kunna"], "ska": ["skulle"],
}

# Inflectional endings and wrong replacements (definiteness, plural, tense, agreement).
SUFFIX_SWAPS = {
    "arna": ["orna", "erna", "ar", "an"], "orna": ["arna", "or"], "erna": ["arna", "er"],
    "ade": ["ar", "at", "a"], "are": ["arer", "aren"], "ar": ["er", "a", "ade"],
    "er": ["ar", "e", "de"], "at": ["ade", "a"], "it": ["ade", "et"], "en": ["et", "e", "n"],
    "et": ["en", "e"], "na": ["n", "en"], "an": ["en", "a"], "a": ["t", "e", ""],
    "t": [""], "n": [""], "e": ["a"],
}

PREPOSITIONS = ["i", "på", "till", "för", "av", "med", "om", "från", "vid", "under", "över", "efter"]
SUBJECT_PRONOUNS = {"jag", "du", "han", "hon", "vi", "ni", "de", "det", "den", "man"}
ADVERBS = {"inte", "aldrig", "också", "alltid", "ofta", "redan", "bara", "nog", "gärna", "ju"}
FILLER_WORDS = ["att", "för", "som", "det", "en", "på", "har", "så"]


def _parts(token):
    return _TOKEN.match(token).groups()  # (leading punctuation, word, trailing punctuation)


def _match_case(new, old):
    return new[:1].upper() + new[1:] if old[:1].isupper() else new


def _replace(tokens, i, new_word):
    pre, word, post = _parts(tokens[i])
    return tokens[:i] + [pre + _match_case(new_word, word) + post] + tokens[i + 1:]


def _word_indices(tokens, predicate=lambda w: True):
    return [i for i, t in enumerate(tokens) if (w := _parts(t)[1]).isalpha() and predicate(w)]


def _swap_tokens(tokens, i, j):
    """Swap the words at i and j, keeping punctuation in place (callers never pass index 0)."""
    (pi, wi, si), (pj, wj, sj) = _parts(tokens[i]), _parts(tokens[j])
    out = tokens.copy()
    out[i], out[j] = pi + wj + si, pj + wi + sj
    return out


def _movable(tokens, i):
    """A mid-sentence word with no punctuation attached, safe to move or delete."""
    pre, word, post = _parts(tokens[i])
    return i > 0 and word.isalpha() and not pre and not post


def swap_function_word(tokens, rng, vocab):
    idx = _word_indices(tokens, lambda w: w.lower() in WORD_SWAPS)
    if not idx:
        return None
    i = rng.choice(idx)
    return _replace(tokens, i, rng.choice(WORD_SWAPS[_parts(tokens[i])[1].lower()]))


def wrong_inflection(tokens, rng, vocab):
    idx = _word_indices(tokens, lambda w: len(w) >= 4 and w.lower() not in WORD_SWAPS)
    rng.shuffle(idx)
    for i in idx:
        word = _parts(tokens[i])[1]
        rules = [s for s in SUFFIX_SWAPS if word.lower().endswith(s) and len(word) - len(s) >= 3]
        if rules:
            suffix = rng.choice(rules)
            return _replace(tokens, i, word[: -len(suffix)] + rng.choice(SUFFIX_SWAPS[suffix]))
    return None


def split_compound(tokens, rng, vocab):
    idx = _word_indices(tokens, lambda w: len(w) >= 8)
    rng.shuffle(idx)
    for i in idx:
        pre, word, post = _parts(tokens[i])
        low = word.lower()
        cuts = [k for k in range(3, len(low) - 2)
                if low[k:] in vocab and (low[:k] in vocab or (low[k - 1] == "s" and low[:k - 1] in vocab))]
        if cuts:
            k = rng.choice(cuts)
            return tokens[:i] + [pre + word[:k], word[k:] + post] + tokens[i + 1:]
    return None


def v2_violation(tokens, rng, vocab):
    """Put the subject before the finite verb after a fronted element: 'Idag jag gick'."""
    idx = [i for i in range(2, len(tokens) - 1)
           if _parts(tokens[i + 1])[1].lower() in SUBJECT_PRONOUNS and _movable(tokens, i)]
    if not idx:
        return None
    i = rng.choice(idx)
    return _swap_tokens(tokens, i, i + 1)


def misplace_adverb(tokens, rng, vocab):
    idx = [i for i in _word_indices(tokens, lambda w: w.lower() in ADVERBS) if _movable(tokens, i)]
    if not idx:
        return None
    i = rng.choice(idx)
    j = i - 1 if rng.random() < 0.5 else i + 1
    if j >= len(tokens) or not _movable(tokens, j):
        return None
    return _swap_tokens(tokens, i, j)


def swap_neighbours(tokens, rng, vocab):
    idx = [i for i in range(1, len(tokens) - 1) if _movable(tokens, i)
           and _parts(tokens[i + 1])[1].isalpha() and tokens[i].lower() != tokens[i + 1].lower()]
    if not idx:
        return None
    i = rng.choice(idx)
    return _swap_tokens(tokens, i, i + 1)


def wrong_preposition(tokens, rng, vocab):
    idx = _word_indices(tokens, lambda w: w.lower() in PREPOSITIONS)
    if not idx:
        return None
    i = rng.choice(idx)
    return _replace(tokens, i, rng.choice([p for p in PREPOSITIONS if p != _parts(tokens[i])[1].lower()]))


def delete_word(tokens, rng, vocab):
    idx = [i for i in range(len(tokens)) if _movable(tokens, i)]
    if len(tokens) < 4 or not idx:
        return None
    short = [i for i in idx if len(tokens[i]) <= 4]  # prefer function words
    i = rng.choice(short if short and rng.random() < 0.7 else idx)
    return tokens[:i] + tokens[i + 1:]


def insert_word(tokens, rng, vocab):
    if len(tokens) < 2:
        return None
    i = rng.randrange(1, len(tokens))
    word = _parts(tokens[i - 1])[1].lower() if rng.random() < 0.3 else rng.choice(FILLER_WORDS)
    return tokens[:i] + [word] + tokens[i:] if word.isalpha() else None


def scramble_span(tokens, rng, vocab):
    """Shuffle a short span of words; produces garbled, incoherent text."""
    if len(tokens) < 6:
        return None
    n = rng.randint(3, min(5, len(tokens) - 1))
    start = rng.randrange(1, len(tokens) - n + 1)
    span = tokens[start:start + n]
    if len(set(span)) < 2:  # identical words cannot be reordered
        return None
    shuffled = span.copy()
    while shuffled == span:
        rng.shuffle(shuffled)
    return tokens[:start] + shuffled + tokens[start + n:]


# name -> (function, sampling weight, error count it represents)
CORRUPTIONS = {
    "function_word": (swap_function_word, 3.0, 1),
    "inflection": (wrong_inflection, 3.0, 1),
    "preposition": (wrong_preposition, 2.0, 1),
    "split_compound": (split_compound, 1.5, 1),
    "v2_word_order": (v2_violation, 1.5, 1),
    "adverb_placement": (misplace_adverb, 1.0, 1),
    "swap_neighbours": (swap_neighbours, 1.0, 1),
    "delete_word": (delete_word, 1.5, 1),
    "insert_word": (insert_word, 1.0, 1),
    "scramble": (scramble_span, 0.5, 2),
}


def corrupt(text, n_errors, rng, vocab):
    """Apply up to `n_errors` random corruptions. Returns (new_text, names, error_count)."""
    tokens, applied, count = text.split(), [], 0
    names, weights = list(CORRUPTIONS), [w for _, w, _ in CORRUPTIONS.values()]
    for _ in range(n_errors * 4):  # some corruptions do not apply, so allow retries
        if count >= n_errors:
            break
        name = rng.choices(names, weights)[0]
        fn, _, cost = CORRUPTIONS[name]
        new = fn(tokens, rng, vocab)
        if new is not None and new != tokens:
            tokens, count = new, count + cost
            applied.append(name)
    return " ".join(tokens), applied, count


if __name__ == "__main__":
    rng = random.Random(0)
    demo_vocab = {"vinter", "jacka", "tand", "borsten", "arbetsmarknad", "parterna"}
    for sentence in ["Den gamla bron över älven renoverades förra sommaren.",
                     "Igår gick vi till affären och köpte en ny vinterjacka.",
                     "Arbetsmarknadsparterna förhandlar fram lönerna utan att staten lägger sig i."]:
        for k in (1, 2, 3):
            print(k, corrupt(sentence, k, rng, demo_vocab))
