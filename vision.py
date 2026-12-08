"""Detect the calibration sheet and rectify its measurement plane."""

import cv2
import numpy as np

from calibration import (
    MARKER_DICTIONARY,
    MEASUREMENT_INSET_MM,
    PIXELS_PER_MM,
    REFERENCE_CORNER_INDICES,
    REFERENCE_HEIGHT_MM,
    REFERENCE_WIDTH_MM,
)

OVERLAY_COLOUR = (0, 110, 255)  # Orange in BGR.


def detect_reference(image):
    """Return the four reference corners, detected IDs and an annotated copy of a BGR image."""
    detector = cv2.aruco.ArucoDetector(MARKER_DICTIONARY)
    marker_corners, marker_ids, _ = detector.detectMarkers(image)
    detected_ids = marker_ids.ravel().tolist() if marker_ids is not None else []

    selected_corners = {}
    for marker_id, corners in zip(detected_ids, marker_corners):
        if marker_id not in REFERENCE_CORNER_INDICES:
            continue
        if marker_id in selected_corners:
            raise ValueError(f"Calibration marker {marker_id} was detected more than once.")
        selected_corners[marker_id] = corners[0, REFERENCE_CORNER_INDICES[marker_id]]

    missing_ids = [marker_id for marker_id in REFERENCE_CORNER_INDICES if marker_id not in selected_corners]
    if missing_ids:
        missing = ", ".join(map(str, missing_ids))
        raise ValueError(f"Missing calibration marker IDs: {missing}.")

    source_points = np.float32([selected_corners[marker_id] for marker_id in REFERENCE_CORNER_INDICES])
    marker_preview = image.copy()
    cv2.aruco.drawDetectedMarkers(marker_preview, marker_corners, marker_ids)
    for x, y in source_points:
        cv2.circle(marker_preview, (round(float(x)), round(float(y))), 5, OVERLAY_COLOUR, -1, cv2.LINE_AA)
    return source_points, sorted(detected_ids), marker_preview


def rectify_plane(image):
    """Rectify a calibrated BGR image and return the clean crop and two annotated previews."""
    source_points, detected_ids, marker_preview = detect_reference(image)

    # Reject crossed or reversed corners and nearly edge-on views. Comparing area
    # with a squared edge length makes the check independent of image size.
    edges = np.roll(source_points, -1, axis=0) - source_points
    longest_edge_px = np.linalg.norm(edges, axis=1).max()
    area_px2 = cv2.contourArea(source_points, oriented=True)
    if not cv2.isContourConvex(source_points) or area_px2 < 0.01 * longest_edge_px**2:
        raise ValueError("Calibration corners do not form a usable quadrilateral. Check the sheet and retake the photo.")

    width_px = REFERENCE_WIDTH_MM * PIXELS_PER_MM
    height_px = REFERENCE_HEIGHT_MM * PIXELS_PER_MM
    target_points = np.float32([(0, 0), (width_px, 0), (width_px, height_px), (0, height_px)])
    homography = cv2.getPerspectiveTransform(source_points, target_points)
    # Include both endpoint pixels: x=0 to x=900 gives a distance of 900 px.
    rectified = cv2.warpPerspective(image, homography, (width_px + 1, height_px + 1))

    inset_px = MEASUREMENT_INSET_MM * PIXELS_PER_MM
    right_px = width_px - inset_px
    bottom_px = height_px - inset_px
    measurement_region = rectified[inset_px:bottom_px, inset_px:right_px].copy()
    rectified_preview = rectified.copy()
    # The slice excludes its stop indices. Outline the first and last included pixels.
    cv2.rectangle(rectified_preview, (inset_px, inset_px), (right_px - 1, bottom_px - 1), OVERLAY_COLOUR, 2)

    return {
        "measurement_region": measurement_region,
        "marker_preview": marker_preview,
        "rectified_preview": rectified_preview,
        "detected_ids": detected_ids,
        "pixels_per_mm": PIXELS_PER_MM,
    }
