"""Shared chessboard specification: inner corners, with physical units in mm."""

# 8 x 7 INNER corners require a board with 9 x 8 physical squares.
DEFAULT_PATTERN = (8, 7)
DEFAULT_SQUARE_MM = 100.0

# calibrate.py (the wizard) defaults to the smaller intrinsics board: 8 x 5 inner corners
# (9 x 6 physical squares), 80 mm squares.
WIZARD_PATTERN = (8, 5)
WIZARD_SQUARE_MM = 80.0
