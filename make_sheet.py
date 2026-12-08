"""Generate the printable A4 calibration sheet from the shared layout."""

from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from calibration import (
    MARKER_DICTIONARY,
    MARKER_POSITIONS_MM,
    MARKER_SIZE_MM,
    PAGE_HEIGHT_MM,
    PAGE_WIDTH_MM,
    REFERENCE_HEIGHT_MM,
    REFERENCE_LEFT_MM,
    REFERENCE_WIDTH_MM,
)

PRINT_PIXELS_PER_MM = 10
PRINT_DPI = round(25.4 * PRINT_PIXELS_PER_MM)
SHEET_PATH = Path(__file__).with_name("static") / "calibration_sheet.pdf"


def build_sheet():
    """Draw four upright ArUco markers on a black-and-white A4 raster."""
    size = (PAGE_WIDTH_MM * PRINT_PIXELS_PER_MM, PAGE_HEIGHT_MM * PRINT_PIXELS_PER_MM)
    sheet = Image.new("1", size, "white")
    marker_size_px = MARKER_SIZE_MM * PRINT_PIXELS_PER_MM
    for marker_id, (x_mm, y_mm) in MARKER_POSITIONS_MM.items():
        marker = cv2.aruco.generateImageMarker(MARKER_DICTIONARY, marker_id, marker_size_px)
        position = (round(x_mm * PRINT_PIXELS_PER_MM), round(y_mm * PRINT_PIXELS_PER_MM))
        sheet.paste(Image.fromarray(marker).convert("1", dither=Image.Dither.NONE), position)

    # Keep all text outside the reference rectangle and leave the markers' white margins clear.
    draw = ImageDraw.Draw(sheet)
    left = REFERENCE_LEFT_MM * PRINT_PIXELS_PER_MM
    heading_font = ImageFont.load_default(size=52)
    body_font = ImageFont.load_default(size=36)
    dimensions = f"Confirm {REFERENCE_WIDTH_MM} mm across and {REFERENCE_HEIGHT_MM} mm down. Keep the sheet flat."
    lines = (
        (9.8, "VisionMeasure calibration sheet", heading_font),
        (18.6, "Print on A4 at 100% (Actual size). Turn off fit to page.", body_font),
        (274, "Check the outer marker corners with a ruler.", body_font),
        (281, dimensions, body_font),
    )
    for y_mm, text, font in lines:
        draw.text((left, round(y_mm * PRINT_PIXELS_PER_MM)), text, fill="black", font=font)
    return sheet


if __name__ == "__main__":
    build_sheet().save(
        SHEET_PATH,
        dpi=(PRINT_DPI, PRINT_DPI),
        title="VisionMeasure calibration sheet",
        creationDate=None,
        modDate=None,
    )
    print(f"Saved {SHEET_PATH}")
