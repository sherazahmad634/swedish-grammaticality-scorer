"""Build the training data from three sources and write data/{train,validation}.jsonl.

1. DaLAJ-GED (Superlim 2): real sentences by Swedish learners, each with one error or corrected.
2. ScaLA-sv: treebank sentences, half corrupted by deleting a word or swapping two neighbours.
3. Synthetic: clean Swedish Wikipedia paragraphs (and DaLAJ's correct sentences) with 1-3
   rule-based errors from corrupt.py. Every corrupted text keeps its clean twin in the same
   split, so the model learns the error rather than the topic.

Each row: {"id", "text", "score", "label", "source", "errors", "group"}, where "errors" lists
the error types in the text (empty for correct text).
"""

import argparse
import collections
import json
import random
import re
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import hf_hub_download

from corrupt import corrupt

SEED = 0
SCORE_GOOD = 0.95
SCORE_BY_ERRORS = {1: 0.45, 2: 0.3, 3: 0.2, 4: 0.1}  # same scale as the assignment's toy data
WIKI_FILE = "20231101.sv/train-00001-of-00005.parquet"
# Exact source versions (Hub commit hashes), so a rebuild gives byte-identical data.
DALAJ_REVISION = "e70516a7f2397b68e4f2bef3cb984944b1c670eb"
SCALA_REVISION = "aded78beae37445bf3917102d0b332049cfc8c99"
WIKI_REVISION = "b04c8d1ceb2f5cd4588862100d08de323dccfbaa"
WIKI_BOT_MARKERS = "beskrevs av|Inga underarter|Catalogue of Life|ingår i släktet"
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-ZÅÄÖ])")
CLEAN_SENTENCE = re.compile(r"^[A-ZÅÄÖ][^()\[\]{}|=<>/\\#*_~^]*[.!?]$")


def row(text, score, source, errors, group):
    label = "good" if score >= 0.5 else "poor"
    return {"text": text, "score": score, "label": label, "source": source, "errors": errors, "group": group}


def load_dalaj(split):
    """DaLAJ label 1 = one learner error. Punctuation-only errors are dropped as too subtle."""
    data = load_dataset("sprakbanken-se/superlim-2", "dalaj-ged-superlim", split=split,
                        revision=DALAJ_REVISION)
    rows = []
    for r in data:
        error = r["meta"]["error_label"]
        if error == "P":
            continue
        score = SCORE_BY_ERRORS[1] if r["label"] == 1 else SCORE_GOOD
        errors = [f"dalaj_{e}" for e in error.split(", ")] if error else []
        rows.append(row(r["sentence"], score, "dalaj", errors, f"dalaj-{split}-{len(rows)}"))
    return rows


def load_scala(split):
    data = load_dataset("mteb/scala_sv_classification", split=split, revision=SCALA_REVISION)
    return [row(r["text"], SCORE_GOOD if r["label"] == "correct" else SCORE_BY_ERRORS[1], "scala",
                [r["corruption_type"]] if r["corruption_type"] else [], f"scala-{split}-{i}") for i, r in enumerate(data)]


def clean_sentences(paragraph):
    sentences = SENTENCE_END.split(" ".join(paragraph.split()))
    return [s for s in sentences if CLEAN_SENTENCE.match(s) and 5 <= len(s.split()) <= 40
            and sum(c.isdigit() for c in s) / len(s) < 0.1]


def load_wikipedia_texts(n_texts, rng):
    """Short texts of 1-3 consecutive clean sentences from human-written (non-stub) articles."""
    articles = pd.read_parquet(hf_hub_download("wikimedia/wikipedia", WIKI_FILE, repo_type="dataset",
                                                  revision=WIKI_REVISION))
    articles = articles[(articles.text.str.len() > 2000) & ~articles.text.str.contains(WIKI_BOT_MARKERS)]
    texts = []
    for article in articles.sort_values("id").text:
        for paragraph in article.split("\n"):
            sentences = clean_sentences(paragraph)
            while sentences:
                k = rng.choices([1, 2, 3], [0.5, 0.3, 0.2])[0]
                texts.append(" ".join(sentences[:k]))
                sentences = sentences[k:]
    rng.shuffle(texts)
    return list(dict.fromkeys(texts))[:n_texts]  # dedupe, keep order


def build_vocab(texts, min_count=3):
    """Known words, used to split compounds into two real words."""
    counts = collections.Counter(w for t in texts for w in re.findall(r"[a-zåäöé]{3,}", t.lower()))
    return {w for w, c in counts.items() if c >= min_count}


def corrupted_copy(text, group, source, rng, vocab):
    n_target = rng.choices([1, 2, 3], [0.5, 0.3, 0.2])[0]
    new_text, applied, n_errors = corrupt(text, n_target, rng, vocab)
    if n_errors == 0:
        return None
    return row(new_text, SCORE_BY_ERRORS[min(n_errors, 4)], source, applied, group)


def synthetic_pairs(texts, source, rng, vocab):
    rows = []
    for i, text in enumerate(texts):
        group = f"{source}-{i}"
        rows.append(row(text, SCORE_GOOD, source, [], group))
        if bad := corrupted_copy(text, group, source, rng, vocab):
            rows.append(bad)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", default="data")
    parser.add_argument("--wiki-texts", type=int, default=25000)
    parser.add_argument("--wiki-validation", type=int, default=1000)
    parser.add_argument("--push-to-hub", metavar="REPO_ID", help="also publish the dataset here")
    args = parser.parse_args()
    rng = random.Random(SEED)

    dalaj_train, dalaj_dev = load_dalaj("train"), load_dalaj("dev")
    scala_train = load_scala("full_train")
    wiki = load_wikipedia_texts(args.wiki_texts + args.wiki_validation, rng)
    dalaj_correct = [r["text"] for r in dalaj_train if r["label"] == "good"]
    vocab = build_vocab(wiki + dalaj_correct + [r["text"] for r in scala_train])

    # DaLAJ's correct sentences are already in dalaj_train, so only their corrupted twins are added.
    dalaj_synthetic = [r for i, t in enumerate(dalaj_correct) if rng.random() < 0.5
                       and (r := corrupted_copy(t, f"dalaj-synth-{i}", "synthetic-dalaj", rng, vocab))]
    splits = {
        "train": dalaj_train + scala_train + dalaj_synthetic
        + synthetic_pairs(wiki[args.wiki_validation:], "synthetic-wiki", rng, vocab),
        "validation": dalaj_dev + synthetic_pairs(wiki[:args.wiki_validation], "synthetic-wiki-val", rng, vocab),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    for name, rows in splits.items():
        rng.shuffle(rows)
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for i, r in enumerate(rows):
                f.write(json.dumps({"id": i, **r}, ensure_ascii=False) + "\n")
        print(name, len(rows), collections.Counter((r["source"], r["label"]) for r in rows))

    if args.push_to_hub:
        DatasetDict({name: Dataset.from_json(str(out_dir / f"{name}.jsonl")) for name in splits}).push_to_hub(args.push_to_hub)


if __name__ == "__main__":
    main()
