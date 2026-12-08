"""Calibrate the sheet and measure flat objects using the rectified image."""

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
ACCEPTED_CONTOUR_COLOUR = (45, 145, 30)  # Green in BGR.
MIN_CONTOUR_AREA_MM2 = 10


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
    # Keep the orange reference dots visible when the browser scales down the preview.
    guide_radius_px = max(5, round(max(image.shape[:2]) * 0.008))
    for x, y in source_points:
        cv2.circle(marker_preview, (round(float(x)), round(float(y))), guide_radius_px, OVERLAY_COLOUR, -1, cv2.LINE_AA)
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


def measure_objects(image):
    """Measure dark objects in a calibrated BGR image and return the eight pipeline images."""
    calibration = rectify_plane(image)
    region = calibration["measurement_region"]
    pixels_per_mm = calibration["pixels_per_mm"]

    greyscale = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    gaussian_kernel = (5, 5)
    blurred = cv2.GaussianBlur(greyscale, gaussian_kernel, 0)
    otsu_threshold, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_contour_area_px2 = MIN_CONTOUR_AREA_MM2 * pixels_per_mm**2
    crop_height, crop_width = mask.shape
    contour_preview = region.copy()
    kept_contours = []
    border_touching_count = 0
    for contour in contours:
        if cv2.contourArea(contour) < min_contour_area_px2:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x + width == crop_width or y + height == crop_height:
            border_touching_count += 1
            cv2.drawContours(contour_preview, [contour], -1, OVERLAY_COLOUR, 2)
            continue

        # Use the contour's topmost, then leftmost boundary point for stable IDs.
        points = contour[:, 0]
        top_x = points[points[:, 1] == y, 0].min()
        kept_contours.append((y, top_x, contour))
        cv2.drawContours(contour_preview, [contour], -1, ACCEPTED_CONTOUR_COLOUR, 2)

    annotated = region.copy()
    measurements = []
    kept_contours.sort(key=lambda entry: (entry[0], entry[1]))
    for object_id, (_, _, contour) in enumerate(kept_contours, start=1):
        rectangle = cv2.minAreaRect(contour)
        length_px, width_px = sorted(rectangle[1], reverse=True)
        length_mm = length_px / pixels_per_mm
        width_mm = width_px / pixels_per_mm
        measurements.append({
            "id": object_id,
            "length_px": length_px,
            "width_px": width_px,
            "length_mm": length_mm,
            "width_mm": width_mm,
        })
        label = f"{object_id} | {length_mm:.1f} x {width_mm:.1f} mm"
        draw_measurement(annotated, cv2.boxPoints(rectangle), label)

    return {
        "images": {
            "original": image,
            "marker_detection": calibration["marker_preview"],
            "perspective_correction": calibration["rectified_preview"],
            "greyscale": greyscale,
            "filtering": blurred,
            "segmentation": mask,
            "contours": contour_preview,
            "measurement": annotated,
        },
        "objects": measurements,
        "detected_ids": calibration["detected_ids"],
        "pixels_per_mm": pixels_per_mm,
        "gaussian_kernel": gaussian_kernel,
        "otsu_threshold": otsu_threshold,
        "min_contour_area_mm2": MIN_CONTOUR_AREA_MM2,
        "min_contour_area_px2": min_contour_area_px2,
        "border_touching_count": border_touching_count,
    }


def draw_measurement(image, box, label):
    """Draw an oriented box and keep its dimension label within the crop."""
    corners = np.rint(box).astype(np.int32)
    cv2.polylines(image, [corners], True, OVERLAY_COLOUR, 2, cv2.LINE_AA)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    padding = 4
    label_width = text_width + 2 * padding
    label_height = text_height + baseline + 2 * padding
    left = max(0, min(int(corners[:, 0].min()), image.shape[1] - label_width))
    top = max(0, int(corners[:, 1].min()) - label_height - padding)
    cv2.rectangle(image, (left, top), (left + label_width - 1, top + label_height - 1), (255, 255, 255), -1)
    origin = (left + padding, top + padding + text_height)
    cv2.putText(image, label, origin, font, font_scale, (20, 33, 45), thickness, cv2.LINE_AA)
