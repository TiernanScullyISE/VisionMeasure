import cv2
import numpy as np
import pytest

from make_sheet import build_sheet
from vision import detect_reference, measure_objects, rectify_plane


@pytest.fixture
def synthetic_sheet():
    """Use the generated print raster as a synthetic scene, without a camera or printer."""
    grey = np.asarray(build_sheet().convert("L"))
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)


def project_sheet(sheet):
    """Simulate a tilted camera by warping the synthetic sheet into a quadrilateral."""
    page_corners = np.float32([(0, 0), (2099, 0), (2099, 2969), (0, 2969)])
    skewed_corners = np.float32([(230, 120), (1490, 250), (1600, 2060), (70, 1940)])
    project = cv2.getPerspectiveTransform(page_corners, skewed_corners)
    return cv2.warpPerspective(sheet, project, (1710, 2200), borderValue=(190,) * 3)


def sheet_point(x_mm, y_mm):
    """Convert a point relative to the measurement area into 10 px/mm print coordinates."""
    return round(400 + 10 * x_mm), round(535 + 10 * y_mm)


def paint_rectangle(sheet, centre_mm, sides_mm, angle=0):
    centre_px = sheet_point(*centre_mm)
    width_mm, height_mm = sides_mm
    corners = cv2.boxPoints((centre_px, (10 * width_mm, 10 * height_mm), angle))
    cv2.fillConvexPoly(sheet, np.rint(corners).astype(np.int32), (35, 40, 50))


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
        cv2.circle(synthetic_sheet, sheet_point(x / 5, y / 5), 14, colour, -1)

    if view.startswith("perspective"):
        synthetic_sheet = project_sheet(synthetic_sheet)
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
        measure_objects(synthetic_sheet)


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


def test_measures_a_rectangle_and_circle_in_millimetres(synthetic_sheet):
    paint_rectangle(synthetic_sheet, (42, 62), (44, 18))
    cv2.circle(synthetic_sheet, sheet_point(85, 125), 120, (25, 25, 25), -1)

    result = measure_objects(synthetic_sheet)
    rectangle, circle = result["objects"]
    assert [rectangle["id"], circle["id"]] == [1, 2]
    for measurement, expected in ((rectangle, (44, 18)), (circle, (24, 24))):
        # Allow three rectified pixels per side for sampling and thresholding at the edges.
        assert (measurement["length_mm"], measurement["width_mm"]) == pytest.approx(expected, abs=0.6)
        assert measurement["length_mm"] == measurement["length_px"] / 5
        assert measurement["width_mm"] == measurement["width_px"] / 5


@pytest.mark.parametrize("view", ["overhead", "tilted"])
def test_measures_a_rotated_rectangle(synthetic_sheet, view):
    paint_rectangle(synthetic_sheet, (64, 80), (43, 17), angle=32.5)
    if view == "tilted":
        synthetic_sheet = project_sheet(synthetic_sheet)

    measurement, = measure_objects(synthetic_sheet)["objects"]
    # Allow one additional pixel for the two resamplings in the tilted fixture.
    assert (measurement["length_mm"], measurement["width_mm"]) == pytest.approx((43, 17), abs=0.8)


def test_counts_separate_objects_with_stable_ids_and_ignores_washer_hole(synthetic_sheet):
    paint_rectangle(synthetic_sheet, (90, 45), (34, 16))
    paint_rectangle(synthetic_sheet, (35, 45), (26, 16))
    washer_centre = sheet_point(60, 110)
    cv2.circle(synthetic_sheet, washer_centre, 160, (30, 30, 30), -1)
    cv2.circle(synthetic_sheet, washer_centre, 80, (255, 255, 255), -1)

    result = measure_objects(synthetic_sheet)
    assert [item["id"] for item in result["objects"]] == [1, 2, 3]
    assert [item["length_mm"] for item in result["objects"]] == pytest.approx([26, 34, 32], abs=0.6)
    assert result["images"]["segmentation"][550, 300] == 0  # Hole remains background.


def test_blank_sheet_returns_zero_objects(synthetic_sheet):
    result = measure_objects(synthetic_sheet)
    assert result["objects"] == []
    assert result["border_touching_count"] == 0
    assert not np.any(result["images"]["segmentation"])


def test_filters_tiny_contours(synthetic_sheet):
    paint_rectangle(synthetic_sheet, (36, 90), (25, 15))
    for x_mm, y_mm in [(96, 25), (100, 54), (76, 80), (104, 115), (75, 141)]:
        cv2.circle(synthetic_sheet, sheet_point(x_mm, y_mm), 10, (0, 0, 0), -1)

    result = measure_objects(synthetic_sheet)
    assert result["images"]["segmentation"][125, 480] == 255  # A speck survives thresholding.
    measurement, = result["objects"]
    assert measurement["length_mm"] == pytest.approx(25, abs=0.6)


def test_reports_contours_touching_any_crop_edge(synthetic_sheet):
    for centre in [(0, 42), (130, 145), (45, 0), (90, 190)]:
        paint_rectangle(synthetic_sheet, centre, (14, 12))
    paint_rectangle(synthetic_sheet, (70, 80), (26, 10))
    paint_rectangle(synthetic_sheet, (10, 124), (14, 12))  # Close to the left edge, still inside.

    result = measure_objects(synthetic_sheet)
    assert result["border_touching_count"] == 4
    assert [item["length_mm"] for item in result["objects"]] == pytest.approx([26, 14], abs=0.6)


def test_returns_actual_pipeline_images_and_parameters(synthetic_sheet):
    paint_rectangle(synthetic_sheet, (64, 80), (32, 18), angle=25)
    original = synthetic_sheet.copy()
    result = measure_objects(synthetic_sheet)
    images = result["images"]

    assert list(images) == [
        "original", "marker_detection", "perspective_correction", "greyscale",
        "filtering", "segmentation", "contours", "measurement",
    ]
    assert result["detected_ids"] == [0, 1, 2, 3]
    assert result["pixels_per_mm"] == 5
    assert result["gaussian_kernel"] == (5, 5)
    assert result["min_contour_area_mm2"] == 10
    assert result["min_contour_area_px2"] == 250
    np.testing.assert_array_equal(synthetic_sheet, original)
    np.testing.assert_array_equal(images["original"], original)

    calibration = rectify_plane(synthetic_sheet)
    region = calibration["measurement_region"]
    grey = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(grey, (5, 5), 0)
    threshold, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    np.testing.assert_array_equal(images["marker_detection"], calibration["marker_preview"])
    np.testing.assert_array_equal(images["perspective_correction"], calibration["rectified_preview"])
    np.testing.assert_array_equal(images["greyscale"], grey)
    np.testing.assert_array_equal(images["filtering"], blurred)
    np.testing.assert_array_equal(images["segmentation"], mask)
    assert result["otsu_threshold"] == threshold
    for stage in ("contours", "measurement"):
        assert images[stage].shape == region.shape
        assert not np.array_equal(images[stage], region)
