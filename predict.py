"""
Run clinical NER inference on text or a file.

Usage:
    # Inline text
    python src/predict.py \\
        --text "Patient has type 2 diabetes. Started metformin 500mg BID. HbA1c 9.1%." \\
        --model checkpoints/clinicalbert_ner/best

    # From file
    python src/predict.py \\
        --input data/sample/sample_notes.json \\
        --model checkpoints/clinicalbert_ner/best \\
        --output results/entities.json
"""

import argparse
import json
from pathlib import Path

from model import build_ner_pipeline, extract_entities, format_entities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--model", type=str, default="emilyalsentzer/Bio_ClinicalBERT")
    parser.add_argument("--base_model", type=str, default="emilyalsentzer/Bio_ClinicalBERT")
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device", type=int, default=-1)
    args = parser.parse_args()

    print(f"Loading model from {args.model}...")
    ner = build_ner_pipeline(args.base_model, checkpoint=args.model, device=args.device)

    results = []

    if args.text:
        entities = extract_entities(ner, args.text)
        print(format_entities(args.text, entities))
        results.append({"text": args.text, "entities": entities})

    elif args.input:
        with open(args.input) as f:
            notes = json.load(f)
        for note in notes:
            text = note.get("text", note) if isinstance(note, dict) else note
            entities = extract_entities(ner, text)
            results.append({"text": text, "entities": entities})
            print(format_entities(text, entities))
            print("-" * 60)

    if args.output and results:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
