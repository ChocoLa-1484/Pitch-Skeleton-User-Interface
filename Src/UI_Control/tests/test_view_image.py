"""Camera images are shown at the view's size, with scene coordinates still in image pixels."""
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402
from PyQt5.QtWidgets import QApplication, QGraphicsScene, QGraphicsView  # noqa: E402

from Src.UI_Control.rendering.view_image import show_in_view  # noqa: E402


class ShowInView(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.view = QGraphicsView()
        self.addCleanup(self.view.deleteLater)
        self.scene = QGraphicsScene()
        self.image = np.zeros((1200, 1920, 3), np.uint8)
        self.image[:, :, 0] = 255  # blue in BGR

    def picture(self):
        (item,) = self.scene.items()
        return item, item.pixmap().toImage()

    def test_a_shown_view_gets_a_picture_of_its_own_size(self):
        self.view.resize(500, 400)
        self.view.show()
        self.app.processEvents()
        scale = show_in_view(self.image, self.scene, self.view)
        item, picture = self.picture()
        viewport = self.view.viewport()
        self.assertLess(scale, 1)
        self.assertLessEqual(picture.width(), viewport.width() * viewport.devicePixelRatioF() + 1)
        # Scene coordinates stay image pixels, so a click still maps to the image.
        rect = item.sceneBoundingRect()
        self.assertAlmostEqual(rect.width(), 1920, delta=1)
        self.assertAlmostEqual(rect.height(), 1200, delta=1)
        self.assertEqual((self.scene.sceneRect().width(), self.scene.sceneRect().height()), (1920, 1200))
        color = picture.pixelColor(picture.width() // 2, picture.height() // 2)
        self.assertEqual((color.red(), color.green(), color.blue()), (0, 0, 255))

    def test_a_hidden_view_keeps_the_whole_image_and_old_pictures_are_replaced(self):
        show_in_view(self.image, self.scene, self.view)
        show_in_view(self.image[:, :, 0], self.scene, self.view)  # a grey image
        item, picture = self.picture()
        self.assertEqual((picture.width(), picture.height()), (1920, 1200))
        self.assertEqual(item.scale(), 1)


if __name__ == "__main__":
    unittest.main()
