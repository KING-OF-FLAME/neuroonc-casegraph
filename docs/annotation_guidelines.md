# Annotation Guidelines

## Goal
Annotate neuro-oncology text so the parser can produce a useful `TumorProfile` with spans and normalized values, not just a document label.

## Document-Level Labels
- `glioma`: diffuse glioma, glioblastoma, astrocytoma, oligodendroglioma, or related glioma-family text.
- `meningioma`: meningioma or closely related variants.
- `pituitary`: pituitary adenoma, pituitary macroadenoma, pituitary microadenoma, or sellar/pituitary tumor text.
- `no_tumor`: explicit normal, unremarkable, no mass, or no evidence of intracranial tumor findings.

## Span Types
- `diagnosis`: the main disease mention.
- `subtype`: histologic or named subtype.
- `grade`: WHO grade or equivalent grading phrase.
- `biomarker`: molecular marker, immunostain, or receptor result.
- `anatomic_site`: location in brain, sella, skull base, etc.
- `imaging_feature`: MRI or radiology feature.
- `symptom`: presenting symptom or clinical complaint.
- `treatment`: surgery, RT, chemo, endocrine therapy, or observation.
- `negation`: explicit negated finding.
- `uncertainty`: hedging language or probabilistic language.

## Normalization Rules
- Normalize grade to a stable form when possible, for example `grade_1`, `grade_2`, `grade_3`, `grade_4`.
- Normalize biomarkers exactly when the source text is unambiguous, for example `idh1`, `1p19q_codeletion`, `mgmt`, `ki67`.
- Preserve the original text span even when a normalized value is attached.

## Span Boundaries
- Include the shortest span that fully expresses the concept.
- Do not annotate surrounding filler words if the medically relevant phrase is shorter.
- For multi-word entities, include the complete clinical phrase.
- For nested mentions, annotate the clinically primary span and add the more specific span only if it adds distinct information.

## Negation And Uncertainty
- Annotate negation when the text explicitly denies a finding.
- Annotate uncertainty when the text uses words like `possible`, `likely`, `suggestive`, or `concerning for`.
- Do not treat a general discussion sentence as uncertainty unless it refers to the specific patient or case.

## Quality Bar
- Prefer consistency over aggressive recall.
- If a span is ambiguous, annotate only when the context clearly supports the label.
- Keep `no_tumor` examples explicit and clean so they serve as real negatives.

## Reviewer Checklist
- Are all four top-level classes represented?
- Are the spans consistent with the schema?
- Are negation and uncertainty captured?
- Are grade and biomarker normalizations correct?
- Is the negative-control class truly negative?

