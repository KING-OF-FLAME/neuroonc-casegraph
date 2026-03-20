from neuroonc_casegraph.labeling.rules import WeakLabeler, assemble_profile
from neuroonc_casegraph.schemas import CaseDocument


def test_weak_labeler_detects_glioma_terms() -> None:
    document = CaseDocument(
        doc_id="demo:glioma",
        source="demo",
        text="Glioblastoma in the frontal lobe with WHO grade IV and MGMT methylation.",
    )
    labeled = WeakLabeler().label_document(document)
    assert labeled.label == "glioma"
    assert any(span.label == "grade" for span in labeled.weak_labels.spans)
    assert any(span.label == "biomarker" for span in labeled.weak_labels.spans)


def test_profile_assembly_tracks_no_tumor_note() -> None:
    document = CaseDocument(
        doc_id="demo:no_tumor",
        source="demo",
        text="Normal brain MRI with no evidence of tumor and no intracranial mass.",
    )
    labeled = WeakLabeler().label_document(document)
    profile = assemble_profile(document.doc_id, labeled.label, labeled.weak_labels.spans)
    assert labeled.label == "no_tumor"
    assert profile.notes

