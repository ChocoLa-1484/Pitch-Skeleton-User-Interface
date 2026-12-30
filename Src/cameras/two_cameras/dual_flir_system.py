"""
Module for dual FLIR camera system.
"""
import logging
from typing import Tuple

import numpy as np

from Src.cameras.single_camera import FlirCameraSystem
from Src.cameras.two_cameras.pair_clock import PairClock
from Src.cameras.two_cameras.two_cameras_system import TwoCamerasSystem

class DualFlirSystem(TwoCamerasSystem):
    """
    Dual FLIR camera system, inherited from TwoCamerasSystem.

    The first camera runs freely and triggers the second one at every image, so the images
    of one moment have to be put together here.

    Functions:
        __init__(FlirCameraSystem, FlirCameraSystem) -> None
        get_grayscale_images() -> Tuple[bool, np.ndarray, np.ndarray]
        side_lag() -> float
        get_depth_images() -> Tuple[bool, np.ndarray]
        get_width() -> int
        get_height() -> int
        release() -> bool
    """
    # Images skipped at once to get back in step. One camera's queue is far shorter than this:
    # when it is not enough, the two clocks cannot be compared.
    MAX_SKIPPED = 200

    def __init__(self, camera1: FlirCameraSystem, camera2: FlirCameraSystem) -> None:
        """
        Initialize dual FLIR camera system.

        args:
            camera1 (FlirCameraSystem): First FLIR camera system.
            camera2 (FlirCameraSystem): Second FLIR camera system.

        returns:
        No return.
        """
        super().__init__()

        self.camera1 = camera1
        self.camera2 = camera2

        self.camera1.configure_gpio_primary()
        self.camera2.configure_gpio_secondary()

        self.camera1.disable_trigger_mode()

        self.width = camera1.get_width()
        self.height = camera1.get_height()
        self.skipped = 0  # images without a partner
        self._clock = PairClock()  # None: pair in the order the images come
        self._started = False
        self._released = False

    def get_grayscale_images(self) -> Tuple[bool, np.ndarray, np.ndarray]:
        """
        Get grayscale images for both cameras, taken at the same pulse.

        args:
        No arguments.

        returns:
        Tuple[bool, np.ndarray, np.ndarray]:
            - bool: Whether images grabbing is successful or not.
            - np.ndarray: grayscale image for left camera.
            - np.ndarray: grayscale image for right camera.
        """
        if not self._started:
            # The second camera must be listening before the first pulse comes. Started after the
            # first camera's first image, as it used to be, it missed the pulses of 30 to 70 ms:
            # its images were that much ahead in every pair until the cameras were connected again.
            self.camera2.start()
            self.camera1.start()
            self._started = True

        success1, success2 = self.camera1.grab(), self.camera2.grab()

        skipped = 0
        while success1 and success2 and self._clock is not None:
            order = self._clock.compare(self.camera1.timestamp, self.camera2.timestamp)
            if order == 0:
                break
            # One camera lost an image (full queue, USB trouble). Without skipping the other one's
            # image of that moment, all the pairs that follow would be a frame apart. Images are
            # converted once they have a partner: a computer that lags behind must not lose time.
            skipped += 1
            if skipped > self.MAX_SKIPPED:
                return self._pair_by_order()
            if order > 0:
                success1 = self.camera1.grab()
            else:
                success2 = self.camera2.grab()
        self.skipped += skipped

        if not (success1 and success2):
            self.camera1.drop()
            self.camera2.drop()
            return False, None, None
        return True, self.camera1.image(), self.camera2.image()

    def _pair_by_order(self) -> Tuple[bool, np.ndarray, np.ndarray]:
        """The time stamps do not fit together: start both cameras anew, without using them."""
        logging.warning("The time stamps of the two cameras cannot be compared; pairing by order.")
        self._clock = None
        self.camera1.stop()
        self.camera2.stop()
        self._started = False
        return False, None, None

    def side_lag(self) -> float:
        """
        Get how much later the second camera takes its images.

        args:
        No arguments.

        returns:
        float:
            - float: Seconds from the middle of the first camera's exposure to the middle of the
              second one's, which begins when the first one's ends (trigger on the falling edge).
        """
        first, second = (float(camera.full_config["exposure_settings"]["exposure_time"]) * 1e-6
                         for camera in (self.camera1, self.camera2))
        edge = self.camera2.full_config["gpio_secondary"]["trigger_activation"]
        return (first if edge == "FallingEdge" else 0.) + (second - first) / 2

    def restarts(self) -> int:
        """How often either camera restarted its acquisition after a failed grab."""
        return sum(getattr(camera, "restarts", 0) for camera in (self.camera1, self.camera2))

    def get_depth_images(self) -> Tuple[bool, np.ndarray, np.ndarray]:
        """
        Get depth images for the camera system.

        args:
        No arguments.

        returns:
        Tuple[bool, np.ndarray]:
            - bool: Whether depth image grabbing is successful or not.
            - np.ndarray: first depth grayscale image.
            - np.ndarray: second depth grayscale image.
        """
        success1, depth_image1 = self.camera1.get_depth_image()
        success2, depth_image2 = self.camera2.get_depth_image()

        total_success = success1 and success2
        return total_success, depth_image1, depth_image2

    def get_width(self) -> int:
        """
        Get width for the camera system.

        args:
        No arguments.

        returns:
        int:
            - int: Width of the camera system.
        """
        return self.width

    def get_height(self) -> int:
        """
        Get height for the camera system.

        args:
        No arguments.

        returns:
        int:
            - int: Height of the camera system.
        """
        return self.height

    def release(self) -> bool:
        """
        Release the camera system.

        args:
        No arguments.

        returns:
        bool:
            - bool: Whether releasing is successful or not.
        """
        if getattr(self, '_released', False):
            return True

        release_ok = True

        if getattr(self, 'camera1', None) is not None:
            try:
                release_ok = self.camera1.release() and release_ok
            except Exception:
                release_ok = False
            finally:
                self.camera1 = None

        if getattr(self, 'camera2', None) is not None:
            try:
                release_ok = self.camera2.release() and release_ok
            except Exception:
                release_ok = False
            finally:
                self.camera2 = None

        self._released = True
        return release_ok
