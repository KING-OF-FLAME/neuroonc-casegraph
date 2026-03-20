# Milestone 1: Report Parser Foundation

## Objective
Deliver a working corpus pipeline and baseline parser that can turn free text into a structured neuro-oncology profile for the 4-class label set.

## In Scope
- Public corpus acquisition wrappers for PubMed, PMC, ClinicalTrials.gov, and MedPix.
- Weak label generation.
- Corpus normalization and split generation.
- Baseline 4-class classifier.
- Rule-based report parser for `diagnosis`, `grade`, `biomarker`, `negation`, and `uncertainty`.
- CLI inference that outputs structured JSON.

## Out Of Scope
- Image modeling.
- Web UI.
- Full clinical deployment.
- Trial-matching ranking UI.

## Commands
- `python scripts/fetch_pubmed.py`
- `python scripts/fetch_pmc.py`
- `python scripts/fetch_trials.py`
- `python scripts/fetch_medpix.py`
- `python scripts/build_corpus.py`
- `python scripts/make_splits.py`
- `python scripts/create_weak_labels.py`

## Expected Outputs
- `data/raw/*.jsonl` for source-specific downloads.
- `data/interim/corpus.jsonl` for the unified weakly labeled corpus.
- `data/processed/train.jsonl`
- `data/processed/dev.jsonl`
- `data/processed/test.jsonl`
- `data/processed/weak_labeled.jsonl`

## Success Criteria
- The corpus builder runs end to end on available public sources.
- The parser produces valid `TumorProfile` JSON for demo inputs.
- The classifier and parser both run from the CLI.
- The gold annotation format is stable enough for future model training.

## Current Workspace Result
- Raw downloads completed for PubMed, ClinicalTrials.gov, and a targeted PMC slice.
- Combined deduplicated corpus: 786 documents.
- Current best classifier result from the repo config: `95.45%` dev accuracy and `0.9494` macro F1 using the clean-only milestone slice.
- Retrieval index build is working on the generated train split.

## Accuracy Target
- Use macro F1 and span F1 as the real milestone metrics.
- A 94 percent target can be tracked later on a constrained evaluation slice, but it should not be treated as a guaranteed milestone result for the initial weakly supervised build.

## First Annotation Batch
- 60 `glioma`
- 60 `meningioma`
- 60 `pituitary`
- 60 `no_tumor`

## Practical Notes
- `glioma` will usually be easiest to source from public text.
- `no_tumor` needs deliberate negative examples and should not be inferred only from missing entities.
- Keep source IDs in metadata so deduplication and leakage checks remain possible.
