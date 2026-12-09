"""Guide lines on a camera preview, the same as the 2D tab's 「輔助線」: thirds in green and a
red cross through the centre. Drawn on the image already scaled for display, so it stays cheap."""
import cv2


def draw_guides(image):
    """Draw in place on a BGR (or grey) image and return it."""
    height, width = image.shape[:2]
    thickness = max(1, round(min(width, height) / 360))
    green, red = ((0, 255, 0), (0, 0, 255)) if image.ndim == 3 else (255, 255)
    for i in (1, 2):
        x, y = width * i // 3, height * i // 3
        cv2.line(image, (x, 0), (x, height), green, thickness)
        cv2.line(image, (0, y), (width, y), green, thickness)
    cx, cy = width // 2, height // 2
    cv2.line(image, (cx, 0), (cx, height), red, thickness + 1)
    cv2.line(image, (0, cy), (width, cy), red, thickness + 1)
    return image
