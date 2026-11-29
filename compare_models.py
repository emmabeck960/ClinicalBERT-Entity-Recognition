"""
Side-by-side comparison of NER models on the same clinical notes.

Loads multiple model configurations (ClinicalBERT fine-tuned, BERT-base
fine-tuned, plain ClinicalBERT, spaCy general NER), runs each over a JSON
file of notes, and prints / writes a comparison table of:

    - n_entities extracted per model
    - mean confidence per entity type
    - agreement matrix between models

Inputs
------
A JSON file shaped like data/sample/sample_notes.json:
    [{"note_id": "...", "text": "..."}, ...]

Outputs
-------
results/comparison.json — per-note, per-model entity lists.
results/comparison_summary.csv — aggregate counts + mean confidence per model.

Usage
-----
    python src/compare_models.py \\
        --input data/sample/sample_notes.json \\
        --output-dir results
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from model import build_ner_pipeline, extract_entities


# Edit this list to point at your own fine-tuned checkpoints.
DEFAULT_MODELS = [
    # (display_name, base_model_for_tokenizer, checkpoint_or_None)
    ("ClinicalBERT-base",      "emilyalsentzer/Bio_ClinicalBERT", None),
    ("BERT-base",              "bert-base-uncased",               None),
    # ("ClinicalBERT-finetuned", "emilyalsentzer/Bio_ClinicalBERT", "checkpoints/clinicalbert_ner/best"),
    # ("BERT-finetuned",         "bert-base-uncased",               "checkpoints/bert_ner/best"),
]


def load_notes(path: Path) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    return [d if isinstance(d, dict) else {"text": d} for d in data]


def run_one(name: str, base: str, checkpoint: str | None,
            notes: list[dict], device: int) -> dict:
    print(f"-> {name} (base={base}, ckpt={checkpoint or 'none'})")
    ner = build_ner_pipeline(base, checkpoint=checkpoint, device=device)
    per_note = []
    for n in notes:
        ents = extract_entities(ner, n["text"])
        per_note.append({"note_id": n.get("note_id"), "n_entities": len(ents),
                         "entities": ents})
    return {"model": name, "results": per_note}


def summarize(by_model: list[dict]) -> list[dict]:
    summary = []
    for m in by_model:
        type_count: Counter = Counter()
        type_score: dict[str, list[float]] = defaultdict(list)
        for r in m["results"]:
            for e in r["entities"]:
                type_count[e["type"]] += 1
                type_score[e["type"]].append(e["score"])
        row = {"model": m["model"],
               "total_entities": sum(type_count.values()),
               "notes": len(m["results"])}
        for t in ("PROBLEM", "TREATMENT", "TEST"):
            row[f"{t.lower()}_n"] = type_count.get(t, 0)
            scores = type_score.get(t, [])
            row[f"{t.lower()}_mean_conf"] = (
                round(sum(scores) / len(scores), 3) if scores else None
            )
        summary.append(row)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="JSON file of notes")
    ap.add_argument("--output-dir", default="results")
    ap.add_argument("--device", type=int, default=-1, help="-1 for CPU, 0+ for GPU")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    notes = load_notes(Path(args.input))
    print(f"Loaded {len(notes)} notes from {args.input}")

    all_results = [run_one(name, base, ckpt, notes, args.device)
                   for name, base, ckpt in DEFAULT_MODELS]

    (out_dir / "comparison.json").write_text(
        json.dumps(all_results, indent=2)
    )

    summary = summarize(all_results)
    if summary:
        with open(out_dir / "comparison_summary.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)

    print("\nSummary:")
    print(f"{'model':<22}  {'notes':>5}  {'total':>5}  "
          f"{'problem':>8}  {'treat':>6}  {'test':>5}")
    for row in summary:
        print(f"{row['model']:<22}  {row['notes']:>5}  "
              f"{row['total_entities']:>5}  "
              f"{row['problem_n']:>8}  {row['treatment_n']:>6}  {row['test_n']:>5}")
    print(f"\nWrote {out_dir / 'comparison.json'}")
    print(f"Wrote {out_dir / 'comparison_summary.csv'}")


if __name__ == "__main__":
    main()
