"""Fine-tune a Swedish encoder to score grammaticality from 0 to 1.

The model has one output logit trained with binary cross-entropy against the soft `score`
targets from build_dataset.py, so sigmoid(logit) is the predicted score.
"""

import argparse

import numpy as np
from datasets import load_dataset
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)

SEED = 0
BASE_MODEL = "KBLab/bert-base-swedish-cased"
BASE_REVISION = "ce7c3424687f042f1320e0528293d492c82918c4"  # the exact KB-BERT commit we trained from
MAX_LENGTH = 256


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    scores, targets = logits.reshape(-1), labels.reshape(-1)
    return {"spearman": spearmanr(targets, scores).correlation, "roc_auc": roc_auc_score(targets >= 0.5, scores)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--base-revision", help="Hub commit of the base model (pinned for the default model)")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs/model")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--max-steps", type=int, default=-1, help="for quick smoke tests")
    parser.add_argument("--resume", action="store_true", help="continue from the latest checkpoint")
    parser.add_argument("--push-to-hub", metavar="REPO_ID", help="also publish the model here")
    args = parser.parse_args()
    set_seed(SEED)
    revision = args.base_revision or (BASE_REVISION if args.base_model == BASE_MODEL else None)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=revision)
    data = load_dataset("json", data_files={s: f"{args.data_dir}/{s}.jsonl" for s in ("train", "validation")})
    data = data.map(lambda b: {**tokenizer(b["text"], truncation=True, max_length=MAX_LENGTH),
                               "labels": [[s] for s in b["score"]]},
                    batched=True, remove_columns=data["train"].column_names)

    # One logit + BCE ("multi_label_classification" with a single label) supports soft targets.
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model, revision=revision, num_labels=1, problem_type="multi_label_classification",
        id2label={0: "grammatical"}, label2id={"grammatical": 0})

    training_args = TrainingArguments(
        output_dir=f"{args.output_dir}-checkpoints",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_steps=0.06,  # a float is a fraction of all steps
        lr_scheduler_type="linear",
        train_sampling_strategy="group_by_length",  # less compute wasted on padding
        eval_strategy="steps",
        eval_steps=1000,
        save_steps=1000,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="spearman",
        logging_steps=100,
        seed=SEED,
        data_seed=SEED,
        report_to="none",
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=data["train"],
                      eval_dataset=data["validation"], processing_class=tokenizer,
                      data_collator=DataCollatorWithPadding(tokenizer), compute_metrics=compute_metrics)
    trainer.train(resume_from_checkpoint=args.resume or None)
    print("validation:", trainer.evaluate())

    trainer.save_model(args.output_dir)
    if args.push_to_hub:
        trainer.model.push_to_hub(args.push_to_hub)
        tokenizer.push_to_hub(args.push_to_hub)


if __name__ == "__main__":
    main()
