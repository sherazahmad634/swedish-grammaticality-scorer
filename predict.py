"""Score Swedish texts for grammatical correctness (0 = poor, 1 = good).

    python predict.py --input test.jsonl --output scores.jsonl
"""

import argparse
import json

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "Sherazahmad634/swedish-grammaticality-scorer"
MAX_LENGTH = 256


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(model_id=MODEL_ID, device=None):
    device = device or pick_device()
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, dtype=dtype).to(device).eval()
    return tokenizer, model


@torch.inference_mode()
def score(texts, tokenizer, model, batch_size=64):
    """Return one score in [0, 1] per text, in input order."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths -> less padding
    scores = [0.0] * len(texts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        batch = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                          max_length=MAX_LENGTH, return_tensors="pt").to(model.device)
        probs = torch.sigmoid(model(**batch).logits.float().squeeze(-1)).tolist()
        for i, p in zip(idx, probs):
            scores[i] = p
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input", required=True, help="JSONL with one {'id', 'text'} per line")
    parser.add_argument("--output", required=True, help="JSONL to write one {'id', 'score'} per line")
    parser.add_argument("--model", default=MODEL_ID, help="Hugging Face model ID or local folder")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    tokenizer, model = load_model(args.model, args.device)
    scores = score([r["text"] for r in rows], tokenizer, model, args.batch_size)

    with open(args.output, "w", encoding="utf-8") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"id": r["id"], "score": s}) + "\n")


if __name__ == "__main__":
    main()
