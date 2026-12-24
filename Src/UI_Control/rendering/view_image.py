"""Show a camera-size BGR image in a QGraphicsView at the view's own size."""
import cv2
from PyQt5.QtGui import QImage, QPixmap


def show_in_view(image, scene, view):
    """Replace the scene's picture with `image` (BGR, or grey), shrunk to the view first.

    Otherwise every frame the whole camera image (1920 x 1200) is converted twice and then
    scaled down by the view with nearest-neighbour sampling: slower, and jagged lines. The
    shrunk picture is scaled back up as an item, so scene coordinates stay image pixels
    (a click still maps to the image) and fitInView shows it at about one pixel per pixel.
    Returns the scale the picture was shrunk by (1.0 when kept whole).
    """
    h, w = image.shape[:2]
    viewport = view.viewport()
    scale = 1.0
    if view.isVisible() and viewport.width() > 1 and viewport.height() > 1:
        ratio = viewport.devicePixelRatioF()
        scale = min(viewport.width() * ratio / w, viewport.height() * ratio / h, 1.0)
    if scale < 1.0:
        image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                           interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    pixmap = QPixmap.fromImage(QImage(rgb.data, width, height, 3 * width, QImage.Format_RGB888))
    scene.clear()
    item = scene.addPixmap(pixmap)
    item.setScale(w / width)
    scene.setSceneRect(0, 0, w, h)
    return width / w
