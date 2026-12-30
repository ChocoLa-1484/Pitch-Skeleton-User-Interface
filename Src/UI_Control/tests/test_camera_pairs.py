"""The two cameras' images of one moment stay together: start order, lost images, clocks."""
import unittest
from collections import deque
from unittest.mock import Mock

from Src.cameras.single_camera.flir_camera_system import FlirCameraSystem
from Src.cameras.two_cameras.dual_flir_system import DualFlirSystem
from Src.cameras.two_cameras.pair_clock import PairClock


class Bench:
    """Two cameras in simulated time: the front one runs freely, the side one takes an image at
    every pulse of it. An image is the number of its pulse."""

    def __init__(self, fps=180., exposure=.002, begin=.03, work=.002, queue=10):
        self.now, self.interval, self.exposure, self.begin, self.work, self.queue = \
            0., 1. / fps, exposure, begin, work, queue
        self.first_pulse = None
        self.lost = {"front": set(), "side": set()}
        self.front, self.side = (Camera(self, role) for role in ("front", "side"))
        self.pair = DualFlirSystem(self.front, self.side)

    def pairs(self, count):
        """(front pulse, side pulse) of the next good pairs."""
        found = []
        while len(found) < count:
            ok, front, side = self.pair.get_grayscale_images()
            if ok:
                found.append((front, side))
        return found


class Camera:
    def __init__(self, bench, role):
        self.bench, self.role = bench, role
        self.started = None  # since when it takes images
        self.next_pulse, self.waiting = 0, deque()
        self.fetched = None  # its place in the queue is not free yet
        self.timestamp, self.ticks, self.epoch = None, 1e9, {"front": 5e12, "side": 7e10}[role]
        self.starts = 0
        self.full_config = {"exposure_settings": {"exposure_time": bench.exposure * 1e6},
                            "gpio_secondary": {"trigger_activation": "FallingEdge"}}

    def configure_gpio_primary(self): pass
    def configure_gpio_secondary(self): pass
    def disable_trigger_mode(self): pass
    def get_width(self): return 4
    def get_height(self): return 4

    def start(self):
        if self.started is not None:
            return
        bench = self.bench
        bench.now += bench.begin
        self.started, self.starts = bench.now, self.starts + 1
        if self.role == "front":
            bench.first_pulse = bench.now
            bench.front.next_pulse = bench.side.next_pulse = 0

    def stop(self):
        self.started = None
        self.waiting.clear()

    def arrive(self, until):
        """Queue the images that reached the computer by then; a full queue loses them."""
        bench = self.bench
        if bench.first_pulse is None:
            return
        while True:
            taken = bench.first_pulse + self.next_pulse * bench.interval
            if self.role == "side":
                taken += bench.exposure
            if taken + bench.exposure + .004 > until:
                return
            pulse, self.next_pulse = self.next_pulse, self.next_pulse + 1
            if self.started is None or taken < self.started or pulse in bench.lost[self.role] \
                    or len(self.waiting) + (self.fetched is not None) >= bench.queue:
                continue
            self.waiting.append((pulse, taken))

    def grab(self):
        self.start()
        self.drop()
        self.spend(.0002)
        while not self.waiting:
            self.spend(.0005)
        self.fetched, taken = self.waiting.popleft()
        self.timestamp = None if self.ticks is None else int(self.epoch + taken * self.ticks)
        return True

    def image(self):
        self.spend(self.bench.work)
        pulse = self.fetched
        self.drop()
        return pulse

    def drop(self):
        self.fetched = None

    def spend(self, seconds):
        self.bench.now += seconds
        for camera in (self.bench.front, self.bench.side):
            camera.arrive(self.bench.now)


class CameraPairs(unittest.TestCase):
    def test_the_side_camera_listens_before_the_first_pulse(self):
        bench = Bench()
        self.assertEqual(bench.pairs(50), [(pulse, pulse) for pulse in range(50)])
        self.assertLess(bench.side.started, bench.front.started)
        # As it was before: the side camera started after the front camera's first image.
        old = Bench()
        apart = set()
        for _ in range(5):
            old.front.grab()
            front = old.front.image()
            old.side.grab()
            apart.add(old.side.image() - front)
        self.assertEqual(len(apart), 1)
        self.assertGreater(min(apart), 4)

    def test_a_lost_image_costs_its_pair_only(self):
        for lost in ({"front": {20}, "side": set()}, {"front": set(), "side": {20}},
                     {"front": {20, 21, 40}, "side": {30, 41}}, {"front": {7}, "side": {7, 8, 9}}):
            bench = Bench()
            bench.lost = lost
            alone = lost["front"] | lost["side"]
            with self.subTest(lost=lost):
                self.assertEqual(bench.pairs(50), [(pulse, pulse) for pulse in range(50 + len(alone))
                                                   if pulse not in alone][:50])
                self.assertEqual(bench.pair.skipped, len(alone) * 2 - len(lost["front"]) - len(lost["side"]))

    def test_a_computer_that_is_too_slow_still_gets_pairs(self):
        # 12 ms of work a pair at 5.6 ms a frame: both queues are full and lose images all the time.
        bench = Bench(work=.006)
        pairs = bench.pairs(600)
        self.assertEqual([pair for pair in pairs if pair[0] != pair[1]], [])
        self.assertGreater(bench.pair.skipped, 100)
        rate = 300 / ((pairs[-1][0] - pairs[-301][0]) * bench.interval)
        self.assertGreater(rate, .9 / .0124)  # skipping costs next to nothing

    def test_a_changed_exposure_time_is_no_lost_image(self):
        for exposure in (.0055, .0005):
            bench = Bench()
            bench.pairs(20)
            bench.exposure = exposure
            with self.subTest(exposure=exposure):
                self.assertEqual({side - front for front, side in bench.pairs(50)}, {0})
                self.assertEqual(bench.pair.skipped, 0)

    def test_clocks_that_drift_apart(self):
        bench = Bench()
        bench.side.ticks *= 1.0002  # 200 millionths: ten times a camera's crystal
        self.assertEqual({side - front for front, side in bench.pairs(5000)}, {0})
        self.assertEqual(bench.pair.skipped, 0)

    def test_cameras_without_time_stamps_are_paired_in_order(self):
        bench = Bench()
        bench.side.ticks = None
        self.assertEqual(bench.pairs(20), [(pulse, pulse) for pulse in range(20)])

    def test_clocks_that_do_not_fit_together_are_given_up(self):
        bench = Bench()
        bench.side.ticks = 1e6  # another unit: seems to stand still beside the front camera's
        pairs = bench.pairs(300)
        self.assertEqual(pairs[-200:], [(pulse, pulse) for pulse in range(pairs[-1][0] - 199, pairs[-1][0] + 1)])
        self.assertEqual((bench.front.starts, bench.side.starts), (2, 2))

    def test_the_side_images_are_taken_after_the_front_exposure(self):
        bench = Bench()
        self.assertAlmostEqual(bench.pair.side_lag(), .002)
        bench.side.full_config["exposure_settings"]["exposure_time"] = 4000
        self.assertAlmostEqual(bench.pair.side_lag(), .003)
        bench.side.full_config["gpio_secondary"]["trigger_activation"] = "RisingEdge"
        self.assertAlmostEqual(bench.pair.side_lag(), .001)

    def test_a_clock_set_anew_starts_a_new_comparison(self):
        clock = PairClock()
        self.assertEqual([clock.compare(*pair) for pair in ((100, 900), (110, 910), (120, 930), (120, 920))],
                         [0, 0, 1, 0])
        self.assertEqual([clock.compare(*pair) for pair in ((5, 930), (15, 940), (35, 950))], [0, 0, -1])


class SingleCamera(unittest.TestCase):
    """FlirCameraSystem with a stand-in for the SDK's camera."""

    def camera(self, **image):
        camera = FlirCameraSystem.__new__(FlirCameraSystem)
        camera.serial_number, camera.restarts, camera.timestamp, camera._grabbed = "1", 0, 5, None
        streaming = []
        result = Mock(**{"IsIncomplete.return_value": False, "GetTimeStamp.return_value": 123, **image})
        camera.cam = Mock(**{"IsStreaming.side_effect": lambda: bool(streaming),
                             "BeginAcquisition.side_effect": lambda: streaming.append(1),
                             "EndAcquisition.side_effect": streaming.clear,
                             "GetNextImage.return_value": result})
        camera.image_processor = Mock()
        return camera

    def test_start_and_stop_only_when_needed(self):
        camera = self.camera()
        camera.stop()
        camera.start()
        camera.start()
        self.assertEqual((camera.cam.BeginAcquisition.call_count, camera.cam.EndAcquisition.call_count), (1, 0))
        self.assertTrue(camera.get_grayscale_image()[0])
        self.assertEqual((camera.cam.BeginAcquisition.call_count, camera.timestamp), (1, 123))
        camera.stop()
        self.assertEqual(camera.cam.EndAcquisition.call_count, 1)

    def test_every_fetched_image_is_given_back_once(self):
        # The SDK stops delivering when its buffers are not returned, and cannot close the camera.
        camera = self.camera()
        image = camera.cam.GetNextImage.return_value
        for use, given_back in ((camera.get_grayscale_image, 1), (camera.grab, 1), (camera.grab, 2),
                                (camera.drop, 3), (camera.drop, 3), (camera.grab, 3), (camera.stop, 4)):
            use()
            self.assertEqual(image.Release.call_count, given_back)
        incomplete = self.camera(**{"IsIncomplete.return_value": True})
        self.assertEqual(incomplete.get_grayscale_image(), (False, None))
        self.assertEqual(incomplete.cam.GetNextImage.return_value.Release.call_count, 1)
        incomplete.image_processor.Convert.assert_not_called()

    def test_no_time_stamp_is_kept_from_an_earlier_image(self):
        self.assertIsNone(self._timestamp(**{"GetTimeStamp.return_value": 0}))
        self.assertEqual(self._timestamp(**{"IsIncomplete.return_value": True}), 123)

    def _timestamp(self, **image):
        camera = self.camera(**image)
        camera.get_grayscale_image()
        return camera.timestamp


if __name__ == "__main__":
    unittest.main()
