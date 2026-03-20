# NeuroOnc CaseGraph

NeuroOnc CaseGraph is a corpus-based medical NLP project for brain-tumor and neuro-oncology text. It is intentionally not another simple image classifier. The core workflow is:

`free-text report/case -> structured tumor profile -> evidence retrieval candidates`

The project keeps your original 4-class taxonomy as a top-level auxiliary label:

- `glioma`
- `meningioma`
- `pituitary`
- `no_tumor`

But the main deliverable is a medically meaningful `TumorProfile` extracted from text, not just a class prediction.

## Why This Is More Advanced Than The MRI Repo

Your previous repository was a single-purpose ResNet18 MRI classifier with one training script, one Gradio app, and one saved checkpoint. This project moves to a real-world neuro-oncology NLP stack:

- multi-source corpus ingestion from public medical text sources
- weak supervision for report-style span extraction
- modular document classification and parser training pipelines
- structured JSON inference output
- retrieval-ready evidence indexing
- dataset, annotation, and milestone documentation

## Milestone 1 Scope

Milestone 1 implements a strong first version of the report parser stack:

- corpus builder for PubMed, PMC, ClinicalTrials.gov, and MedPix
- text normalization and lightweight section detection
- weak label generation using neuro-oncology dictionaries and rules
- baseline 4-class text classifier
- baseline parser that extracts diagnosis, grade, biomarkers, anatomy, negation, and uncertainty cues
- BM25 evidence indexing
- CLI commands for corpus build, splits, training, inference, and retrieval

## Repository Layout

```text
neuroonc-casegraph/
├── README.md
├── pyproject.toml
├── configs/
├── data/
├── docs/
├── scripts/
├── src/neuroonc_casegraph/
├── tests/
└── outputs/
```

Key package modules:

- `src/neuroonc_casegraph/corpus/`: fetchers, query banks, corpus assembly
- `src/neuroonc_casegraph/preprocessing/`: text cleanup and section parsing
- `src/neuroonc_casegraph/labeling/`: weak supervision and profile assembly
- `src/neuroonc_casegraph/models/`: baseline and transformer model helpers
- `src/neuroonc_casegraph/training/`: classifier and parser training entrypoints
- `src/neuroonc_casegraph/inference/`: end-to-end text-to-profile pipeline
- `src/neuroonc_casegraph/retrieval/`: BM25 evidence index

## Dataset Requirements

The project is designed around public corpora and APIs:

- PubMed abstracts
- PMC Open Access full text
- ClinicalTrials.gov study records
- MedPix case pages
- optional TCGA-Reports glioma pathology corpus for stronger glioma supervision

Recommended annotation target for the first gold set:

- 240 total documents
- 60 per top-level class
- span labels for `diagnosis`, `subtype`, `grade`, `biomarker`, `negation`, `uncertainty`, and `anatomic_site`

`no_tumor` is treated as a negative-control neuroimaging class, not as a disease.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .[dev]
```

Optional environment variables for higher-rate NCBI collection:

```bash
set NCBI_EMAIL=you@example.com
set NCBI_API_KEY=your_ncbi_key
```

## Run Like A Normal App

This project now includes a Gradio UI, similar to your earlier repo.

Start it with:

```bash
py main.py
```

On this machine, the reliable command is:

```bash
F:\PROJECT-WORK\NLP\neuroonc-casegraph\.venv\Scripts\python.exe main.py
```

After launch, open:

```text
http://127.0.0.1:7860
```

The UI has:

- `Case Analysis` tab for pasting report text and getting structured output
- `Model Metrics` tab for precision, recall, F1-score, support, and confusion matrix

## CLI Workflow

Build a public weakly labeled corpus:

```bash
neuroonc-casegraph build-corpus --config-path configs/data.yaml --output-path data/interim/corpus.jsonl
```

Create train/dev/test splits:

```bash
neuroonc-casegraph make-splits --input-path data/interim/corpus.jsonl --config-path configs/data.yaml --output-dir data/processed
```

Train the baseline 4-class classifier:

```bash
neuroonc-casegraph train-classifier --config-path configs/train_classifier.yaml
```

Train the token parser:

```bash
neuroonc-casegraph train-parser --config-path configs/train_parser.yaml
```

Build the retrieval index:

```bash
neuroonc-casegraph build-retrieval-index --corpus-path data/processed/train.jsonl --output-dir outputs/checkpoints/retrieval
```

Run inference on a report:

```bash
neuroonc-casegraph infer-text --text "MRI demonstrates a contrast-enhancing frontal lobe mass. Pathology favors glioblastoma, WHO grade IV, IDH1 wildtype, MGMT methylated." --output-path outputs/predictions/example.json
```

## Example Output

Example input:

```text
MRI demonstrates a contrast-enhancing frontal lobe mass. Pathology favors glioblastoma, WHO grade IV, IDH1 wildtype, MGMT methylated. The patient underwent resection followed by temozolomide and radiotherapy.
```

Example parsed profile:

```json
{
  "case_id": "manual:input",
  "top_level_label": "glioma",
  "diagnosis": "glioblastoma",
  "subtype": "glioblastoma",
  "grade": "grade_4",
  "biomarkers": ["idh1", "mgmt"],
  "anatomic_sites": ["frontal lobe"],
  "imaging_features": ["contrast enhancing"],
  "symptoms": [],
  "treatments": ["resection", "temozolomide", "radiotherapy"],
  "negated_findings": [],
  "uncertainty_cues": [],
  "notes": []
}
```

## Training And Evaluation

Current milestone evaluation targets:

- document classification macro F1
- per-class F1 and error report
- exact span precision, recall, and F1
- negation and uncertainty slice checks
- retrieval scoring with Recall@K and MRR once relevance pairs are added

Current local run in this workspace:

- corpus build: 786 deduplicated documents
- source mix: 735 PubMed, 48 ClinicalTrials.gov, 3 PMC
- class balance: 224 `glioma`, 171 `meningioma`, 165 `pituitary`, 226 `no_tumor`
- best reproducible classifier config in the repo: `linear_svc` + combined word/character TF-IDF with `clean_only` filtering
- latest dev result: `95.45%` accuracy, `0.9494` macro F1 on the clean milestone slice

That `>94%` result is real for the current curated split, but it should still be interpreted as a corpus-dependent milestone number, not a universal guarantee for any future dataset variant.

## Roadmap

- Milestone 1: report parser, weak supervision, baseline retrieval
- Milestone 2: dense evidence retrieval and trial matching
- Milestone 3: case dashboard and longitudinal neuro-oncology summarization

## Licensing And Data Use

- Code is MIT-licensed by default in this scaffold.
- External corpora remain subject to their original licenses and usage terms.
- This project is for research and educational use, not clinical diagnosis.
