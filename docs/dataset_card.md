# NeuroOnc CaseGraph Dataset Card

## Purpose
This corpus is designed for neuro-oncology NLP, not image classification. The target output is a structured `TumorProfile` from free text, with the 4-class label set `glioma`, `meningioma`, `pituitary`, and `no_tumor` used as the top-level document label.

## Intended Use
- Corpus-based report parsing and retrieval.
- Weak supervision pretraining for a report parser.
- Baseline document classification across the 4 labels.
- Evidence retrieval for related cases, trials, and literature.

## Core Sources
- PubMed abstracts for all four label banks.
- PMC Open Access full text, especially case reports and review-style narrative text.
- ClinicalTrials.gov records for `glioma`, `meningioma`, and `pituitary`.
- MedPix case text where accessible.
- Optional high-value glioma pathology source: TCGA-Reports text.

## Minimum Corpus Targets
- `glioma`: 400 to 1,000 documents.
- `meningioma`: 250 to 600 documents.
- `pituitary`: 250 to 600 documents.
- `no_tumor`: 250 to 600 negative-control documents.
- Gold annotation set for milestone 1: 240 documents total, 60 per class.

## Document Types
- PubMed abstracts and case reports.
- Full-text case series and pathology reports from PMC.
- Clinical trial summaries and eligibility criteria.
- Educational case writeups from MedPix.

## Labeling Strategy
- Use query-based weak labels first.
- Deduplicate by PMID, PMCID, NCT id, or content hash.
- Split by source identifier to reduce leakage.
- Keep `no_tumor` as a true negative-control bucket, not a placeholder for unknown class.

## Required Fields
- `doc_id`
- `source`
- `label`
- `title`
- `text`
- `source_url`
- `metadata`
- `sections`
- `weak_labels`

## Key Entity Targets
- `diagnosis`
- `subtype`
- `grade`
- `biomarker`
- `anatomic_site`
- `imaging_feature`
- `symptom`
- `treatment`
- `negation`
- `uncertainty`

## Licensing And Access Notes
- PubMed metadata and abstracts are generally reusable under NCBI access policies, but downstream users should still check each source record.
- PMC Open Access full text is preferable because it is explicitly accessible for text mining.
- ClinicalTrials.gov records are public, but the output should preserve attribution and trial IDs.
- MedPix is educational content; verify case-level terms of use before redistribution.
- TCGA-derived text may carry separate redistribution constraints depending on the source package.

## Data Quality Risks
- Query drift can pull in off-topic neuroimaging papers.
- Weak labels will over-call `glioma` because that literature is denser than the other classes.
- Negative-control text is the hardest class; it needs careful balancing and explicit examples.
- Full-text sources may contain section headers and OCR noise that should be normalized before training.

## Recommended Processing Order
1. Fetch all sources into `data/raw/`.
2. Build a unified JSONL corpus in `data/interim/corpus.jsonl`.
3. Generate weak labels and sections.
4. Create train/dev/test splits in `data/processed/`.
5. Manually annotate the gold set in `data/annotations/`.

