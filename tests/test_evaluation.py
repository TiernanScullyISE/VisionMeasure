import csv
from pathlib import Path

import pytest

from app import app
from evaluation import EVALUATION_COLUMNS, load_evaluation

TEMPLATE = Path(__file__).resolve().parents[1] / "docs" / "evaluation_template.csv"


def write_synthetic_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=EVALUATION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def synthetic_attempt(photo_id, **overrides):
    return {
        "photo_id": photo_id, "layout": "Synthetic fixture", "viewpoint": "Test",
        "lighting": "Normal", "expected_count": 2, "detected_count": 2,
        "notes": "Synthetic trial series",
        "calibration_success": "yes", "task_completed": "yes", "retake_number": 0,
        **overrides,
    }


def test_evaluation_template_has_the_required_header_and_no_data(tmp_path, monkeypatch):
    with TEMPLATE.open(encoding="utf-8-sig", newline="") as file:
        assert list(csv.reader(file)) == [list(EVALUATION_COLUMNS)]
    assert load_evaluation(TEMPLATE) is None
    absent = tmp_path / "absent.csv"
    assert load_evaluation(absent) is None
    monkeypatch.setitem(app.config, "EVALUATION_CSV", TEMPLATE)
    response = app.test_client().get("/")
    assert response.status_code == 200
    assert b"No measured results yet" in response.data
    assert b"Recorded results" not in response.data


def test_evaluation_summaries_keep_failures_and_count_each_photo_once(tmp_path, monkeypatch):
    path = tmp_path / "synthetic-evaluation.csv"
    first = synthetic_attempt("synthetic-01", cv_time_ms=10, browser_time_ms=100)
    failed = synthetic_attempt(
        "synthetic-02", detected_count="", calibration_success="no", task_completed="no",
        error_recovery="Retake with the marker visible",
    )
    retake = synthetic_attempt(
        "synthetic-03", detected_count=0, task_completed="no", retake_number=1,
        cv_time_ms=20, browser_time_ms=125,
    )
    write_synthetic_rows(path, [
        dict(first, object_id="A", detected_object_id=1, ground_truth_length_mm=40,
             ground_truth_width_mm=20, estimated_length_mm=41, estimated_width_mm=19),
        dict(first, object_id="B", detected_object_id=2, ground_truth_length_mm=30,
             ground_truth_width_mm=12, estimated_length_mm=28, estimated_width_mm=12),
        dict(failed, object_id="A", ground_truth_length_mm=40, ground_truth_width_mm=20),
        retake,
    ])

    summary = load_evaluation(path)
    assert len(summary["attempts"]) == 3
    assert summary["calibration_successes"] == 2
    assert summary["count_successes"] == 1
    assert summary["tasks_completed"] == 1
    assert summary["retake_attempts"] == 1
    assert summary["matched_objects"] == 2
    assert [item["object_id"] for item in summary["comparisons"]] == ["A", "B"]
    assert summary["length_mae_mm"] == 1.5
    assert summary["width_mae_mm"] == 0.5
    assert summary["cv_latency"] == {"n": 2, "median": 15, "p95": None}
    assert summary["browser_latency"] == {"n": 2, "median": 112.5, "p95": None}

    monkeypatch.setitem(app.config, "EVALUATION_CSV", path)
    response = app.test_client().get("/")
    assert response.status_code == 200
    assert b"2 / 3 (66.7%)" in response.data
    assert b"1 / 3 (33.3%)" in response.data
    assert b"Retake with the marker visible" in response.data
    assert response.text.count("Synthetic trial series") == 1
    assert "28.0 × 12.0" in response.text
    assert "2.0 / 0.0" in response.text


def test_latency_percentile_is_available_with_enough_timings(tmp_path):
    path = tmp_path / "synthetic-timings.csv"
    write_synthetic_rows(path, [
        synthetic_attempt(f"synthetic-{index}", cv_time_ms=index, browser_time_ms=10 * index)
        for index in range(1, 21)
    ])
    summary = load_evaluation(path)
    assert summary["cv_latency"]["n"] == 20
    assert summary["cv_latency"]["p95"] == pytest.approx(19.05)
    assert summary["browser_latency"]["p95"] == pytest.approx(190.5)
    assert summary["length_mae_mm"] is None


def test_inconsistent_attempt_rows_are_reported_without_breaking_home(tmp_path, monkeypatch):
    path = tmp_path / "synthetic-invalid.csv"
    write_synthetic_rows(path, [
        synthetic_attempt("synthetic-01"),
        synthetic_attempt("synthetic-01", detected_count=1),
    ])
    monkeypatch.setitem(app.config, "EVALUATION_CSV", path)
    response = app.test_client().get("/")
    assert response.status_code == 200
    assert b"Evaluation file needs attention" in response.data
    assert b"Evaluation row 3" in response.data
    assert b"Recorded results" not in response.data
