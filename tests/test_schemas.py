from neuroonc_casegraph.schemas import TextSpan, TumorProfile


def test_tumor_profile_round_trip() -> None:
    profile = TumorProfile(
        case_id="demo:1",
        top_level_label="glioma",
        diagnosis="glioblastoma",
        biomarkers=["idh1", "mgmt"],
        evidence_spans=[TextSpan(label="diagnosis", text="glioblastoma", start=0, end=12)],
    )
    payload = profile.model_dump()
    assert payload["top_level_label"] == "glioma"
    assert payload["biomarkers"] == ["idh1", "mgmt"]
    assert payload["evidence_spans"][0]["label"] == "diagnosis"

