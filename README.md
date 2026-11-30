# Swedish grammaticality scorer

Reads Swedish text and returns a score from 0 (poor) to 1 (grammatically correct).
A fine-tuned [KB-BERT](https://huggingface.co/KBLab/bert-base-swedish-cased) (125M parameters)
with a single sigmoid output, trained on real learner errors plus synthetic errors.

- Model: [`Sherazahmad634/swedish-grammaticality-scorer`](https://huggingface.co/Sherazahmad634/swedish-grammaticality-scorer)
- Data: [`Sherazahmad634/swedish-grammaticality-data`](https://huggingface.co/datasets/Sherazahmad634/swedish-grammaticality-data)

## Predict

```bash
pip install -r requirements.txt
python predict.py --input test.jsonl --output scores.jsonl
```

Each input line is `{"id": ..., "text": "..."}`; each output line is `{"id": ..., "score": <0..1>}`.
The model is downloaded from the Hub on first run; pass `--model path/to/folder` for a local copy.

## Web demo

```bash
pip install gradio
python app.py            # open http://127.0.0.1:7860
```

Type Swedish text (one text per line) and press **Score**.

## Reproduce from scratch

Python 3.11. All seeds are fixed to 0. Every package version is pinned in `requirements-lock.txt`
(top-level packages in `requirements.txt`), and the source datasets and the KB-BERT base model
are pinned to exact Hub commits in `build_dataset.py` and `train.py`.

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
python build_dataset.py                 # writes data/train.jsonl and data/validation.jsonl
python train.py                         # fine-tunes KB-BERT for 2 epochs, saves the best checkpoint to outputs/model
python -c "import torch; from transformers import AutoModelForSequenceClassification as M, AutoTokenizer as T; \
M.from_pretrained('outputs/model', dtype=torch.float16).save_pretrained('outputs/model-fp16'); \
T.from_pretrained('outputs/model').save_pretrained('outputs/model-fp16')"   # the published fp16 copy
python evaluate.py --input data/starter/test.jsonl --labels data/starter/test_labels.jsonl
python benchmark.py --model outputs/model-fp16
```

- `build_dataset.py` is fully deterministic: a rebuild is byte-identical to the published dataset.
- Training took about 35 minutes on an Apple M4 (MPS). GPU kernels are not bit-exact across hardware,
  so retrained scores can differ slightly in the last digits.
- The published weights are the fp16 copy, which is half the download size and gives identical scores on all held-out sets.
- Our run was interrupted once and resumed from the step-3000 checkpoint with `python train.py --resume`,
  which restores the optimizer, scheduler, data order and RNG states.
- Add `--push-to-hub <repo_id>` to `build_dataset.py` or `train.py` to publish the data or model.

## Files

| File | Purpose |
|---|---|
| `corrupt.py` | Rule-based Swedish error generator (agreement, definiteness, verb form, V2 order, prepositions, split compounds, ...) |
| `build_dataset.py` | Combines DaLAJ, ScaLA and corrupted Wikipedia text into train/validation splits |
| `train.py` | Fine-tunes the encoder with BCE on soft score targets |
| `predict.py` | Submission interface; length-sorted batching for speed |
| `evaluate.py` | The assignment's evaluation script, unchanged |
| `benchmark.py` | Extra held-out evaluation: all 598 toy examples, DaLAJ test, ScaLA test |
| `app.py` | Gradio web demo |
| `data/starter/` | The assignment's toy data, used only for evaluation |

## Results

Official `evaluate.py` on the assignment's test set (Apple M4, MPS backend):

| Model | Spearman | ROC-AUC | Time (s) | Samples/min |
|---|---|---|---|---|
| Starter baseline (laptop CPU) | 0.528 | 0.783 | 10.1 | 714 |
| This model | 0.835 | 0.977 | 5.1 | 1,422 |

On a 2,000-text input: ~10,300 texts/min (M4 GPU) and ~8,600/min (CPU), including model loading.
Other held-out sets: DaLAJ test ROC-AUC 0.940, ScaLA test ROC-AUC 0.954.
