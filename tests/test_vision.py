import cv2
import numpy as np
import pytest

from make_sheet import build_sheet
from vision import detect_reference, rectify_plane


@pytest.fixture
def synthetic_sheet():
    """Use the generated print raster as a synthetic scene, without a camera or printer."""
    grey = np.asarray(build_sheet().convert("L"))
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def test_generated_sheet_geometry(synthetic_sheet):
    original = synthetic_sheet.copy()
    source_points, detected_ids, marker_preview = detect_reference(synthetic_sheet)

    assert synthetic_sheet.shape == (2970, 2100, 3)
    assert detected_ids == [0, 1, 2, 3]
    # At 10 px/mm the right and bottom corners lie one pixel inside the printed edges.
    expected_points = [(150, 285), (1949, 285), (1949, 2684), (150, 2684)]
    np.testing.assert_allclose(source_points, expected_points, atol=1)
    assert not np.array_equal(marker_preview, original)

    result = rectify_plane(synthetic_sheet)
    assert result["detected_ids"] == [0, 1, 2, 3]
    assert result["pixels_per_mm"] == 5
    assert result["rectified_preview"].shape == (1201, 901, 3)
    assert result["measurement_region"].shape == (950, 650, 3)
    assert np.all(result["measurement_region"] == 255)
    assert not np.all(result["rectified_preview"][125, 125] == 255)
    np.testing.assert_array_equal(synthetic_sheet, original)


@pytest.mark.parametrize("view", ["rotated", "perspective", "perspective and rotated"])
def test_rectification_restores_top_down_landmarks(synthetic_sheet, view):
    # Place asymmetric colour landmarks at known coordinates in the final 5 px/mm crop.
    landmarks = [((80, 140), (0, 0, 255)), ((460, 220), (255, 0, 0)), ((260, 730), (0, 255, 0))]
    for (x, y), colour in landmarks:
        # The crop starts at (40, 53.5) mm on the page. The print raster has twice the output scale.
        cv2.circle(synthetic_sheet, (400 + 2 * x, 535 + 2 * y), 14, colour, -1)

    if view.startswith("perspective"):
        page_corners = np.float32([(0, 0), (2099, 0), (2099, 2969), (0, 2969)])
        skewed_corners = np.float32([(230, 120), (1490, 250), (1600, 2060), (70, 1940)])
        project = cv2.getPerspectiveTransform(page_corners, skewed_corners)
        synthetic_sheet = cv2.warpPerspective(synthetic_sheet, project, (1710, 2200), borderValue=(190,) * 3)
    if view.endswith("rotated"):
        synthetic_sheet = cv2.rotate(synthetic_sheet, cv2.ROTATE_90_CLOCKWISE)

    result = rectify_plane(synthetic_sheet)
    assert result["detected_ids"] == [0, 1, 2, 3]
    crop = result["measurement_region"]
    for expected_position, colour in landmarks:
        rows, columns = np.nonzero(np.all(crop == colour, axis=-1))
        assert rows.size > 0
        # Allow 2 px per axis for corner detection, rounding and resampling.
        np.testing.assert_allclose((columns.mean(), rows.mean()), expected_position, atol=2)


def test_missing_marker_is_rejected(synthetic_sheet):
    synthetic_sheet[2485:2685, 1750:1950] = 255
    with pytest.raises(ValueError, match=r"Missing calibration marker IDs: 2\."):
        rectify_plane(synthetic_sheet)


def test_no_markers_is_rejected(synthetic_sheet):
    synthetic_sheet.fill(255)
    with pytest.raises(ValueError, match="Missing calibration marker IDs: 0, 1, 2, 3"):
        rectify_plane(synthetic_sheet)


def test_duplicate_marker_is_rejected(synthetic_sheet):
    synthetic_sheet[435:635, 700:900] = synthetic_sheet[285:485, 150:350]
    with pytest.raises(ValueError, match="Calibration marker 0 was detected more than once"):
        rectify_plane(synthetic_sheet)


def test_crossed_reference_corners_are_rejected(synthetic_sheet):
    upper_marker = synthetic_sheet[285:485, 1750:1950]
    lower_marker = synthetic_sheet[2485:2685, 1750:1950]
    upper_marker[:], lower_marker[:] = lower_marker.copy(), upper_marker.copy()

    with pytest.raises(ValueError, match="Calibration corners do not form a usable quadrilateral"):
        rectify_plane(synthetic_sheet)
