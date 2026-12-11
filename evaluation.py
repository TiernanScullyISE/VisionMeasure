"""Read recorded physical trials and calculate the Evaluation tab's summaries."""

import csv
from math import isfinite
from statistics import mean, median, quantiles

EVALUATION_COLUMNS = (
    "photo_id", "layout", "viewpoint", "lighting", "expected_count", "detected_count",
    "calibration_success", "cv_time_ms", "browser_time_ms", "task_completed", "retake_number",
    "error_recovery", "object_id", "detected_object_id", "ground_truth_length_mm",
    "ground_truth_width_mm", "estimated_length_mm", "estimated_width_mm", "notes",
)


def yes_or_no(value):
    if value.lower() not in ("yes", "no"):
        raise ValueError("Use yes or no for calibration success and task completion.")
    return value.lower() == "yes"


def nonnegative(value, convert=float):
    number = convert(value)
    if number < 0 or (convert is float and not isfinite(number)):
        raise ValueError("Use finite, non-negative numbers for counts, dimensions and timings.")
    return number


def read_attempt(row):
    calibrated = yes_or_no(row["calibration_success"])
    detected = nonnegative(row["detected_count"], int) if row["detected_count"] else None
    if calibrated != (detected is not None):
        raise ValueError("Enter a detected count for successful calibration and leave it blank for a failure.")
    return {
        "photo_id": row["photo_id"],
        "layout": row["layout"],
        "viewpoint": row["viewpoint"],
        "lighting": row["lighting"],
        "expected_count": nonnegative(row["expected_count"], int),
        "detected_count": detected,
        "calibrated": calibrated,
        "cv_time_ms": nonnegative(row["cv_time_ms"]) if row["cv_time_ms"] else None,
        "browser_time_ms": nonnegative(row["browser_time_ms"]) if row["browser_time_ms"] else None,
        "task_completed": yes_or_no(row["task_completed"]),
        "retake_number": nonnegative(row["retake_number"], int),
        "error_recovery": row["error_recovery"],
    }


def latency_summary(attempts, field):
    timings = [attempt[field] for attempt in attempts if attempt[field] is not None]
    return {
        "n": len(timings),
        "median": median(timings) if timings else None,
        "p95": quantiles(timings, n=100, method="inclusive")[94] if len(timings) >= 20 else None,
    }


def load_evaluation(path):
    """Return one attempt per photo and errors for explicitly matched objects."""
    try:
        source = path.open(encoding="utf-8-sig", newline="")
    except FileNotFoundError:
        return None

    attempts_by_photo = {}
    seen_objects = set()
    seen_detections = set()
    comparisons = []
    trial_notes = set()
    with source:
        reader = csv.DictReader(source, strict=True)
        if reader.fieldnames is None:
            return None
        if reader.fieldnames != list(EVALUATION_COLUMNS):
            raise ValueError("Use the header from the evaluation CSV template.")
        for line, row in enumerate(reader, start=2):
            if None in row or None in row.values():
                raise ValueError(f"Evaluation row {line} has the wrong number of columns.")
            row = {column: value.strip() for column, value in row.items()}
            if not any(row.values()):
                continue
            try:
                photo_id = row["photo_id"]
                if not photo_id:
                    raise ValueError("Enter a photo ID for every attempt.")
                attempt = read_attempt(row)
                trial_notes.add(row["notes"])
                if attempts_by_photo.setdefault(photo_id, attempt) != attempt:
                    raise ValueError("The attempt details must match on every row for a photo.")

                truth = (row["ground_truth_length_mm"], row["ground_truth_width_mm"])
                estimates = (row["estimated_length_mm"], row["estimated_width_mm"])
                if row["object_id"]:
                    object_key = (photo_id, row["object_id"])
                    if object_key in seen_objects or not all(truth):
                        raise ValueError("Give each object one row per photo and enter both ground-truth sides.")
                    seen_objects.add(object_key)
                    true_length, true_width = map(nonnegative, truth)
                elif any((*truth, *estimates, row["detected_object_id"])):
                    raise ValueError("Enter an object ID before recording its dimensions.")

                if row["detected_object_id"]:
                    detected_id = nonnegative(row["detected_object_id"], int)
                    detection_key = (photo_id, detected_id)
                    if (
                        not attempt["calibrated"] or not 1 <= detected_id <= attempt["detected_count"]
                        or detection_key in seen_detections or not all(estimates)
                    ):
                        raise ValueError("Use a unique detected ID and enter both estimates for a matched object.")
                    seen_detections.add(detection_key)
                    length, width = map(nonnegative, estimates)
                    comparisons.append({
                        "photo_id": photo_id, "object_id": row["object_id"],
                        "ruler": (true_length, true_width), "estimate": (length, width),
                        "length_error": abs(length - true_length),
                        "width_error": abs(width - true_width),
                    })
                elif any(estimates):
                    raise ValueError("Enter the detected object ID for any estimated dimensions.")
            except ValueError as error:
                raise ValueError(f"Evaluation row {line}. {error}") from error

    attempts = list(attempts_by_photo.values())
    if not attempts:
        return None

    return {
        "attempts": attempts,
        "common_note": next(iter(trial_notes)) if len(trial_notes) == 1 else "",
        "calibration_successes": sum(attempt["calibrated"] for attempt in attempts),
        "count_successes": sum(attempt["calibrated"] and attempt["detected_count"] == attempt["expected_count"]
                               for attempt in attempts),
        "tasks_completed": sum(attempt["task_completed"] for attempt in attempts),
        "retake_attempts": sum(attempt["retake_number"] > 0 for attempt in attempts),
        "comparisons": comparisons,
        "matched_objects": len(comparisons),
        "length_mae_mm": mean(c["length_error"] for c in comparisons) if comparisons else None,
        "width_mae_mm": mean(c["width_error"] for c in comparisons) if comparisons else None,
        "cv_latency": latency_summary(attempts, "cv_time_ms"),
        "browser_latency": latency_summary(attempts, "browser_time_ms"),
    }
