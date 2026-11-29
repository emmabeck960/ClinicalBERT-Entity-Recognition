# Clinical NLP Pipeline: Medical Entity Extraction

![Python](https://img.shields.io/badge/Python-3.9+-blue) ![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow) ![spaCy](https://img.shields.io/badge/spaCy-3.7+-green) ![License](https://img.shields.io/badge/License-MIT-yellow)

> Fine-tuning recipe and inference pipeline for clinical Named Entity Recognition over free-text clinical notes, built on **ClinicalBERT** with the **i2b2 2010** annotation schema. Includes a head-to-head model-comparison harness against BERT-base.

---

## What this repo is

A self-contained code sample for clinical NER:

- **Input** — free-text clinical notes (e.g., MIMIC-III discharge summaries, or any plain English clinical note).
- **Pipeline** — token-classification on top of ClinicalBERT, fine-tuned for three entity types: PROBLEM / TREATMENT / TEST.
- **Output** — per-note JSON: a list of `{type, text, score, start, end}` entity spans.

What is in this repo: full training/inference code, a model-comparison harness, anonymized sample notes, and an analysis notebook.

What is **not** in this repo: trained checkpoints (MIMIC-III is credentialed access, see below) or processed training data. The benchmark numbers in the *Reference performance* section are **targets from published ClinicalBERT NER work** (Alsentzer et al. 2019; Si et al. 2019), not numbers I reproduced inside this repository — see [Reproducibility](#reproducibility) for what you'd need to add to reproduce them.

---

## Input → Output, concretely

**Input** (`data/sample/sample_notes.json`):

```json
[
  {
    "note_id": "sample_001",
    "text": "Patient is a 58-year-old male with a history of type 2 diabetes mellitus and hypertension. He presents with worsening chest pain and shortness of breath for 3 days. Current medications include metformin 1000mg BID and lisinopril 10mg daily. Laboratory results show HbA1c 9.2%, fasting glucose 210 mg/dL, and BMP within normal limits. EKG shows normal sinus rhythm. CT chest was ordered to rule out pulmonary embolism."
  }
]
```

**Output** (from `src/predict.py`, format produced by `extract_entities` in `src/model.py`):

```json
{
  "note_id": "sample_001",
  "entities": [
    {"type": "PROBLEM",   "text": "type 2 diabetes mellitus",   "score": 0.97, "start": 49, "end": 73},
    {"type": "PROBLEM",   "text": "hypertension",                "score": 0.95, "start": 78, "end": 90},
    {"type": "PROBLEM",   "text": "chest pain",                  "score": 0.93, "start": 121, "end": 131},
    {"type": "TREATMENT", "text": "metformin 1000mg BID",        "score": 0.92, "start": 187, "end": 207},
    {"type": "TREATMENT", "text": "lisinopril 10mg daily",       "score": 0.91, "start": 212, "end": 233},
    {"type": "TEST",      "text": "HbA1c 9.2%",                  "score": 0.94, "start": 271, "end": 281},
    {"type": "TEST",      "text": "EKG",                         "score": 0.88, "start": 337, "end": 340},
    {"type": "TEST",      "text": "CT chest",                    "score": 0.89, "start": 368, "end": 376}
  ]
}
```

(Scores shown are illustrative of fine-tuned output; un-fine-tuned ClinicalBERT will not produce a NER head — see *Reference performance*.)

## Entity schema (i2b2 2010)

| Label       | Description                                  | Examples                                              |
| ----------- | -------------------------------------------- | ----------------------------------------------------- |
| `PROBLEM`   | Diagnoses, symptoms, clinical findings        | "diabetes mellitus", "chest pain", "pulmonary embolism" |
| `TREATMENT` | Medications, procedures, devices              | "metformin 500mg", "CT scan", "stent placement"        |
| `TREATMENT` | (same)                                       | "radiation therapy"                                   |
| `TEST`      | Lab tests, imaging, measurements              | "HbA1c 8.2%", "WBC 12.4", "EKG"                       |

BIO tagging: 6 tag types + `O` = 7 label slots. See `LABELS` in [src/model.py](src/model.py).

---

## Reference performance

These are the published benchmarks for ClinicalBERT-style models on i2b2-2010 NER. They are not numbers reproduced in this repository — they are the **target** a successful fine-tune of the code here should approach:

| Model                          | PROBLEM F1 | TREATMENT F1 | TEST F1 | Macro F1 | Source                  |
| ------------------------------ | ---------- | ------------ | ------- | -------- | ----------------------- |
| ClinicalBERT (fine-tuned)      | ~0.88      | ~0.87        | ~0.91   | ~0.89    | Alsentzer et al. 2019   |
| BERT-base (fine-tuned)         | ~0.84      | ~0.83        | ~0.88   | ~0.85    | Si et al. 2019          |
| spaCy NER (`en_core_web_lg`)   | ~0.61      | ~0.58        | ~0.64   | ~0.61    | not domain-trained      |

`src/train.py` provides the recipe to reproduce the top row; `src/compare_models.py` runs the head-to-head once you have the checkpoints.

---

## Components

| File                           | Purpose                                                        |
| ------------------------------ | -------------------------------------------------------------- |
| [src/model.py](src/model.py)             | Token-classification wrapper, label scheme, inference helpers. |
| [src/dataset.py](src/dataset.py)         | BIO-tagged dataset over i2b2-formatted JSON.                   |
| [src/preprocess.py](src/preprocess.py)   | MIMIC-III preprocessing into BIO-tagged JSON.                 |
| [src/train.py](src/train.py)             | Fine-tuning loop (HF `Trainer` + `seqeval` metrics).           |
| [src/predict.py](src/predict.py)         | CLI inference on inline text or a notes file.                  |
| [src/compare_models.py](src/compare_models.py) | Side-by-side eval of multiple model configs on the same notes. |
| [notebooks/01_clinical_ner_analysis.ipynb](notebooks/01_clinical_ner_analysis.ipynb) | Exploratory analysis. |
| [data/sample/sample_notes.json](data/sample/sample_notes.json) | Three anonymized example notes (no real PHI). |

---

## Installation

```bash
git clone https://github.com/hollyakt/clinical-nlp.git
cd clinical-nlp
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

### Data access (MIMIC-III)

MIMIC-III requires credentialed access via PhysioNet:

1. Complete CITI training at https://physionet.org/about/citi-course/
2. Apply at https://physionet.org/content/mimiciii/1.4/
3. Place `NOTEEVENTS.csv` under `data/mimic/`

The repo does not bundle MIMIC-III data; `data/sample/sample_notes.json` is synthetic.

---

## Usage

### Inference on a single note

```bash
python src/predict.py \
    --text "Patient with uncontrolled type 2 diabetes. Started on metformin 500mg BID. HbA1c 9.1%." \
    --model emilyalsentzer/Bio_ClinicalBERT
```

### Batch inference from a notes file

```bash
python src/predict.py \
    --input data/sample/sample_notes.json \
    --model checkpoints/clinicalbert_ner/best \
    --output results/entities.json
```

### Fine-tune ClinicalBERT (requires processed i2b2/MIMIC data)

```bash
python src/train.py \
    --model_name emilyalsentzer/Bio_ClinicalBERT \
    --data_dir data/processed \
    --output_dir checkpoints/clinicalbert_ner \
    --epochs 5
```

### Compare models on the same set of notes

```bash
python src/compare_models.py \
    --input data/sample/sample_notes.json \
    --output-dir results
```

Output: `results/comparison.json` (per-note entities per model) and `results/comparison_summary.csv` (aggregate counts and mean confidence per entity type).

---

## Reproducibility

To reproduce the *Reference performance* numbers locally you need:

1. **Credentialed MIMIC-III access** (above).
2. **Run preprocessing**: `python src/preprocess.py` to produce `data/processed/`.
3. **Fine-tune**: `python src/train.py ...` (10–60 min on a single GPU depending on subset).
4. **Compare**: `python src/compare_models.py` after uncommenting the fine-tuned checkpoint entries in `DEFAULT_MODELS`.

The repo intentionally ships without checkpoints (model weights + MIMIC-derived data fall under the PhysioNet data-use agreement). Steps 1–4 above are the path to a fully reproduced result.

---

## Project structure

```
clinical-nlp/
├── src/
│   ├── model.py            # Token classification model + label scheme
│   ├── dataset.py          # BIO-tagged NER dataset
│   ├── train.py            # Fine-tuning script (HF Trainer)
│   ├── predict.py          # Inference CLI
│   ├── compare_models.py   # Head-to-head comparison harness
│   └── preprocess.py       # MIMIC-III preprocessing
├── notebooks/
│   └── 01_clinical_ner_analysis.ipynb
├── data/sample/
│   └── sample_notes.json   # Synthetic, no PHI
├── figures/
├── requirements.txt
└── README.md
```

## References

- Alsentzer E. et al., *Publicly Available Clinical BERT Embeddings*, NAACL ClinicalNLP 2019.
- Si Y. et al., *Enhancing Clinical Concept Extraction with Contextual Embeddings*, JAMIA 2019.
- Uzuner Ö. et al., *2010 i2b2/VA challenge on concepts, assertions, and relations in clinical text*, JAMIA 2011.

## License

MIT License. See [LICENSE](LICENSE).
