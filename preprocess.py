"""
Preprocess MIMIC-III NOTEEVENTS for clinical NER.

Converts MIMIC-III notes + i2b2 annotations to BIO-tagged token sequences.

Usage:
    python src/preprocess.py \\
        --notes_csv data/mimic/NOTEEVENTS.csv \\
        --annotations_dir data/i2b2/annotations \\
        --output_dir data/processed
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd


NOTE_CATEGORIES = ["Discharge summary", "Nursing", "Physician "]

# Patterns for de-identification placeholders in MIMIC
DEIDENT_PATTERN = re.compile(r"\[\*\*.*?\*\*\]")


def clean_note(text: str) -> str:
    """Remove MIMIC de-identification brackets and normalize whitespace."""
    text = DEIDENT_PATTERN.sub("[REDACTED]", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def note_to_sentences(text: str, max_tokens: int = 128):
    """Split a note into sentences of manageable token length."""
    sentences = re.split(r"(?<=[.!?])\s+|\n", text)
    chunks = []
    current = []
    for sent in sentences:
        words = sent.split()
        if len(current) + len(words) > max_tokens:
            if current:
                chunks.append(" ".join(current))
            current = words
        else:
            current.extend(words)
    if current:
        chunks.append(" ".join(current))
    return chunks


def tokenize_sentence(text: str):
    """Simple whitespace + punctuation tokenizer."""
    tokens = re.findall(r"\w+|[^\w\s]", text)
    return tokens


def create_sample_dataset(output_dir: Path, n_samples: int = 200):
    """
    Create a small synthetic annotated dataset for demo/testing.
    In production, replace with actual i2b2/MIMIC annotations.
    """
    templates = [
        {
            "tokens": ["Patient", "presents", "with", "chest", "pain", "and", "shortness", "of", "breath", "."],
            "labels": ["O", "O", "O", "B-PROBLEM", "I-PROBLEM", "O", "B-PROBLEM", "I-PROBLEM", "I-PROBLEM", "O"],
        },
        {
            "tokens": ["Started", "on", "metformin", "500mg", "BID", "for", "diabetes", "mellitus", "type", "2", "."],
            "labels": ["O", "O", "B-TREATMENT", "I-TREATMENT", "I-TREATMENT", "O", "B-PROBLEM", "I-PROBLEM", "I-PROBLEM", "I-PROBLEM", "O"],
        },
        {
            "tokens": ["HbA1c", "was", "9.1%", ",", "fasting", "glucose", "182", "mg/dL", "."],
            "labels": ["B-TEST", "O", "I-TEST", "O", "B-TEST", "I-TEST", "I-TEST", "I-TEST", "O"],
        },
        {
            "tokens": ["CT", "scan", "of", "the", "chest", "revealed", "pneumonia", "."],
            "labels": ["B-TEST", "I-TEST", "I-TEST", "I-TEST", "I-TEST", "O", "B-PROBLEM", "O"],
        },
        {
            "tokens": ["Patient", "was", "prescribed", "lisinopril", "10mg", "daily", "for", "hypertension", "."],
            "labels": ["O", "O", "O", "B-TREATMENT", "I-TREATMENT", "I-TREATMENT", "O", "B-PROBLEM", "O"],
        },
        {
            "tokens": ["EEG", "showed", "epileptiform", "discharges", "consistent", "with", "focal", "seizures", "."],
            "labels": ["B-TEST", "O", "B-PROBLEM", "I-PROBLEM", "O", "O", "B-PROBLEM", "I-PROBLEM", "O"],
        },
        {
            "tokens": ["MRI", "brain", "demonstrated", "a", "2cm", "glioma", "in", "the", "left", "temporal", "lobe", "."],
            "labels": ["B-TEST", "I-TEST", "O", "O", "B-PROBLEM", "I-PROBLEM", "O", "O", "O", "O", "O", "O"],
        },
    ]

    import random
    random.seed(42)
    dataset = [random.choice(templates) for _ in range(n_samples)]

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "ner_data.json"
    with open(output_path, "w") as f:
        json.dump(dataset, f, indent=2)

    print(f"Created sample dataset: {n_samples} examples -> {output_path}")
    return dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--notes_csv", type=str, default=None,
                        help="Path to MIMIC-III NOTEEVENTS.csv")
    parser.add_argument("--annotations_dir", type=str, default=None,
                        help="Path to i2b2 annotation files")
    parser.add_argument("--output_dir", type=str, default="data/processed")
    parser.add_argument("--sample", action="store_true",
                        help="Create synthetic sample dataset (no MIMIC required)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    if args.sample or args.notes_csv is None:
        print("Creating synthetic sample dataset (use --notes_csv for real MIMIC data)")
        create_sample_dataset(output_dir)
        return

    print(f"Loading MIMIC notes from {args.notes_csv}...")
    notes = pd.read_csv(args.notes_csv, usecols=["ROW_ID", "CATEGORY", "TEXT"])
    notes = notes[notes["CATEGORY"].isin(NOTE_CATEGORIES)]
    print(f"Loaded {len(notes)} notes ({', '.join(NOTE_CATEGORIES)})")

    print("Cleaning notes...")
    notes["TEXT"] = notes["TEXT"].apply(clean_note)

    print("This preprocessing step requires i2b2 2010 annotations.")
    print("See: https://portal.dbmi.hms.harvard.edu/projects/n2c2-nlp/")
    print("After obtaining annotations, implement annotation parsing for your specific format.")


if __name__ == "__main__":
    main()
