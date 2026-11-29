"""
Token Classification Model for Clinical NER.

Wraps HuggingFace AutoModelForTokenClassification with a clean inference API.
Supports ClinicalBERT, BioBERT, and general BERT models interchangeably.
"""

from typing import List, Dict, Tuple
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    pipeline,
)

# BIO label scheme for i2b2 entity types
LABELS = [
    "O",
    "B-PROBLEM", "I-PROBLEM",
    "B-TREATMENT", "I-TREATMENT",
    "B-TEST", "I-TEST",
]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}
NUM_LABELS = len(LABELS)


def load_model(model_name: str, from_checkpoint: str = None) -> Tuple:
    """
    Load tokenizer and token classification model.

    Args:
        model_name:      HuggingFace model name or local path.
                         e.g. 'emilyalsentzer/Bio_ClinicalBERT'
        from_checkpoint: Path to fine-tuned checkpoint (optional).

    Returns:
        (tokenizer, model)
    """
    checkpoint = from_checkpoint or model_name
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForTokenClassification.from_pretrained(
        checkpoint,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    return tokenizer, model


def build_ner_pipeline(model_name: str, checkpoint: str = None, device: int = -1):
    """
    Build a HuggingFace NER pipeline for easy inference.

    Args:
        model_name:  Base model for tokenizer.
        checkpoint:  Fine-tuned model checkpoint path.
        device:      -1 for CPU, 0+ for GPU index.

    Returns:
        HuggingFace pipeline object.
    """
    tokenizer, model = load_model(model_name, checkpoint)
    return pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        device=device,
    )


def extract_entities(ner_pipe, text: str) -> List[Dict]:
    """
    Extract clinical entities from a text string.

    Args:
        ner_pipe:  Loaded NER pipeline.
        text:      Clinical note text.

    Returns:
        List of entity dicts with 'entity_group', 'word', 'score', 'start', 'end'.
    """
    results = ner_pipe(text)
    entities = []
    for r in results:
        if r["entity_group"] != "O":
            entities.append({
                "type": r["entity_group"],
                "text": r["word"],
                "score": round(float(r["score"]), 4),
                "start": r["start"],
                "end": r["end"],
            })
    return entities


def format_entities(text: str, entities: List[Dict]) -> str:
    """Format extracted entities for display."""
    lines = [f"Text: {text[:100]}{'...' if len(text) > 100 else ''}", ""]
    by_type = {}
    for e in entities:
        by_type.setdefault(e["type"], []).append(e)

    type_emojis = {"PROBLEM": "🔴", "TREATMENT": "💊", "TEST": "🧪"}
    for etype, ents in sorted(by_type.items()):
        emoji = type_emojis.get(etype, "•")
        lines.append(f"{emoji} {etype}:")
        for e in ents:
            lines.append(f"    - '{e['text']}' (conf: {e['score']:.3f})")

    return "\n".join(lines)
