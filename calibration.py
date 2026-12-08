"""Physical dimensions and marker layout for the provisional A4 sheet."""

import cv2

PAGE_WIDTH_MM = 210
PAGE_HEIGHT_MM = 297
MARKER_SIZE_MM = 20
MARKER_DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

REFERENCE_WIDTH_MM = 180
REFERENCE_HEIGHT_MM = 240
REFERENCE_LEFT_MM = 15
REFERENCE_TOP_MM = 28.5

# Top-left position of each printed marker, measured from the page origin.
RIGHT_MARKER_X_MM = REFERENCE_LEFT_MM + REFERENCE_WIDTH_MM - MARKER_SIZE_MM
BOTTOM_MARKER_Y_MM = REFERENCE_TOP_MM + REFERENCE_HEIGHT_MM - MARKER_SIZE_MM
MARKER_POSITIONS_MM = {
    0: (REFERENCE_LEFT_MM, REFERENCE_TOP_MM),
    1: (RIGHT_MARKER_X_MM, REFERENCE_TOP_MM),
    2: (RIGHT_MARKER_X_MM, BOTTOM_MARKER_Y_MM),
    3: (REFERENCE_LEFT_MM, BOTTOM_MARKER_Y_MM),
}

# Marker ID -> corner index in the decoded upright marker. The order is
# top-left, top-right, bottom-right, bottom-left around the reference rectangle.
REFERENCE_CORNER_INDICES = {0: 0, 1: 1, 2: 2, 3: 3}

PIXELS_PER_MM = 5
MEASUREMENT_INSET_MM = 25
