"""
Fine-tune ClinicalBERT (or any BERT model) for clinical NER.

Usage:
    # Fine-tune ClinicalBERT
    python src/train.py \\
        --model_name emilyalsentzer/Bio_ClinicalBERT \\
        --data_dir data/processed \\
        --output_dir checkpoints/clinicalbert_ner \\
        --epochs 5

    # Fine-tune general BERT (for comparison)
    python src/train.py \\
        --model_name bert-base-uncased \\
        --output_dir checkpoints/bert_ner \\
        --epochs 5
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
)
import evaluate

from model import LABEL2ID, ID2LABEL, NUM_LABELS
from dataset import ClinicalNERDataset, load_json_dataset, train_val_split

seqeval = evaluate.load("seqeval")


def compute_metrics(eval_preds):
    logits, labels = eval_preds
    preds = np.argmax(logits, axis=-1)

    true_labels, true_preds = [], []
    for pred_seq, label_seq in zip(preds, labels):
        true_l, true_p = [], []
        for p, l in zip(pred_seq, label_seq):
            if l != -100:
                true_l.append(ID2LABEL[l])
                true_p.append(ID2LABEL[p])
        true_labels.append(true_l)
        true_preds.append(true_p)

    results = seqeval.compute(predictions=true_preds, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str,
                        default="emilyalsentzer/Bio_ClinicalBERT")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--output_dir", type=str, default="checkpoints/clinicalbert_ner")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=512)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    # Load data
    data_path = Path(args.data_dir) / "ner_data.json"
    all_data = load_json_dataset(str(data_path))
    train_data, val_data = train_val_split(all_data)
    print(f"Train: {len(train_data)}, Val: {len(val_data)}")

    train_ds = ClinicalNERDataset(train_data, tokenizer, args.max_length)
    val_ds = ClinicalNERDataset(val_data, tokenizer, args.max_length)
    collator = DataCollatorForTokenClassification(tokenizer)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        report_to="tensorboard",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(str(output_dir / "best"))
    tokenizer.save_pretrained(str(output_dir / "best"))
    print(f"Model saved to {output_dir / 'best'}")


if __name__ == "__main__":
    main()
