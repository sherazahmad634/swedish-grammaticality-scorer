"""Score a model on held-out sets that were never used for training or model selection.

- starter: all 598 toy examples from the assignment (its train and test split together)
- dalaj-test: DaLAJ-GED test split (real learner errors)
- scala-test: ScaLA-sv test split (deleted or swapped words)
"""

import argparse
import json

from datasets import load_dataset
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from build_dataset import DALAJ_REVISION, SCALA_REVISION
from predict import MODEL_ID, load_model, score


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def starter_set():
    labels = {r["id"]: r for r in read_jsonl("data/starter/test_labels.jsonl")}
    test = [{**r, **labels[r["id"]]} for r in read_jsonl("data/starter/test.jsonl")]
    return read_jsonl("data/starter/train.jsonl") + test


def dalaj_set():
    data = load_dataset("sprakbanken-se/superlim-2", "dalaj-ged-superlim", split="test",
                        revision=DALAJ_REVISION)
    return [{"text": r["sentence"], "label": "poor" if r["label"] else "good"} for r in data
            if r["meta"]["error_label"] != "P"]


def scala_set():
    data = load_dataset("mteb/scala_sv_classification", split="test", revision=SCALA_REVISION)
    return [{"text": r["text"], "label": "good" if r["label"] == "correct" else "poor"} for r in data]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default=MODEL_ID)
    args = parser.parse_args()
    tokenizer, model = load_model(args.model)

    print("| Set | n | Spearman | ROC-AUC |\n|---|---|---|---|")
    for name, rows in [("starter", starter_set()), ("dalaj-test", dalaj_set()), ("scala-test", scala_set())]:
        preds = score([r["text"] for r in rows], tokenizer, model)
        good = [r["label"] == "good" for r in rows]
        spearman = spearmanr([r["score"] for r in rows], preds).correlation if "score" in rows[0] else float("nan")
        print(f"| {name} | {len(rows)} | {spearman:.3f} | {roc_auc_score(good, preds):.3f} |")


if __name__ == "__main__":
    main()
