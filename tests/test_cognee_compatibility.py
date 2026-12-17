"""Compatibility report and fail-closed behavior without live network access."""

import json
import pytest

from scripts.verify_cognee import (
    Extraction,
    ProbeError,
    Report,
    REQUIRED_CHECKS,
    _check_lancedb_compatibility,
    validate_extraction,
)


def test_graph_extraction_requires_directional_evidence():
    extraction = Extraction.model_validate({
        "entities": ["Service Alpha", "Service Beta", "Redis"],
        "relationships": [
            {"source": "Service Alpha", "target": "Service Beta", "relation": "depends_on"},
            {"source": "Service Beta", "target": "Redis", "relation": "uses"},
        ],
    })
    validate_extraction(extraction)
    extraction.relationships.reverse()
    extraction.relationships[1].source = "Service Beta"
    with pytest.raises(ProbeError, match="Alpha-to-Beta"):
        validate_extraction(extraction)


def test_installed_lancedb_uses_cognees_native_adapter():
    report = Report()
    _check_lancedb_compatibility(report)
    assert report.checks["LanceDB installation compatibility"].status == "PASS"
    assert report.checks["LanceDB installation compatibility"].evidence["lancedb_version"] == "0.39.0"
    assert report.checks["LanceDB installation compatibility"].evidence["integration"] == "Cognee native LanceDBAdapter"


def test_report_enforces_required_checks(tmp_path):
    report = Report()
    report.record("Cognee installation", "PASS", "1.6.14")
    target = tmp_path / "report.json"
    assert report.finish(target) == 1
    rows = json.loads(target.read_text(encoding="utf-8"))
    assert {row["name"] for row in rows} == set(REQUIRED_CHECKS)
    assert sum(row["status"] == "PASS" for row in rows) == 1
