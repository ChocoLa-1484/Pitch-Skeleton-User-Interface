"""Where the Rapsodo screen comes from, and where it is in the captured image.

The Rapsodo iPad reaches the PC through an HDMI capture card, a DirectShow video device. The
2D tab reads it in the background (capture_tablet_images.TabletImageCaptureThread): crops of
the strike-zone and movement views, and OCR of the pitch numbers.

- list_video_devices / pick_device: the device list by name (index order of cv2.CAP_DSHOW);
  the device chosen in the 2D tab is remembered by name in Db/Rapsodo/source.json, otherwise
  a capture card is recognised by its name (webcams, phone and virtual cameras are not).
- find_screen_rect / reference_frame: where the iPad screen is in the image differs between
  iPads and capture cards (black bars, a card that squeezes the picture); the screen found is
  redrawn where the crops and OCR fields were measured, so they fit whatever the setup.
- ScreenChangeGate: OCR runs only when the numbers on the screen change, not on every frame.
"""
import json

import cv2
import numpy as np

from Src.paths import RAPSODO_DATA_DIR

SOURCE_FILE = RAPSODO_DATA_DIR / "source.json"

# The crop rectangles (pitch_widget) and the OCR fields (RapsodoMetricsOCRV2 PITCHING_ROI) are
# measured on a capture card's 1920×1080 image of the iPad in landscape: its screen (aspect
# 1.44) fills the height, between black bars. REFERENCE_SCREEN is that screen, measured from
# the Rapsodo layout: the OCR fields, the pitch counter and the strike-zone crop all fit it.
REFERENCE_SIZE = (1920, 1080)
REFERENCE_SCREEN = (183, 0, 1554, 1080)

# Words in the names of HDMI capture cards (AVerMedia Live Gamer / BU110, Elgato, ...).
CAPTURE_HINTS = ("capture", "live gamer", "avermedia", "bu110", "cam link", "elgato", "hd60",
                 "hdmi", "usb video", "magewell")


def list_video_devices():
    """[(index, name)] of the DirectShow video inputs; [] when they cannot be listed.
    Works on any thread (the capture thread looks its card up again after an unplug)."""
    try:
        import comtypes
        from pygrabber.dshow_graph import FilterGraph
    except Exception as exc:  # no pygrabber: the device list stays empty
        print(f"[Rapsodo] 無法列出影像裝置：{exc}")
        return []
    try:
        comtypes.CoInitialize()
        initialized = True
    except OSError:  # COM already set up differently on this thread: use it as it is
        initialized = False
    try:
        return list(enumerate(FilterGraph().get_input_devices()))
    except Exception as exc:  # COM error
        print(f"[Rapsodo] 無法列出影像裝置：{exc}")
        return []
    finally:
        if initialized:
            comtypes.CoUninitialize()


def device_index(name):
    """The index the device with this name has now (None: not plugged in). Indexes move when
    a device is unplugged: the next one takes its place."""
    return next((index for index, device in list_video_devices() if device == name), None)


def is_capture_card(name):
    lowered = name.lower()
    return any(hint in lowered for hint in CAPTURE_HINTS)


def pick_device(devices, remembered=None):
    """(index, name) to read, or None.

    remembered is the name saved in the 2D tab: "" means the user chose no source; None means
    never chosen. A remembered device that is not connected falls back to a capture card."""
    if remembered == "":
        return None
    for index, name in devices:
        if remembered and name == remembered:
            return index, name
    for index, name in devices:
        if is_capture_card(name):
            return index, name
    return None


def _load_settings():
    try:
        data = json.loads(SOURCE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_settings(**changes):
    data = _load_settings()
    data.update(changes)
    SOURCE_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = SOURCE_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(SOURCE_FILE)


def load_source():
    """The device name chosen in the 2D tab ("" = none), or None if never chosen."""
    device = _load_settings().get("device")
    return device if isinstance(device, str) else None


def save_source(name):
    _save_settings(device=name or "")


# The velocity unit the Rapsodo iPad shows, chosen in the 2D tab: the OCR reads the screen in it
# (its label cannot be read reliably off the captured screen: EasyOCR reads "MPH" as "KPH").
VELOCITY_UNITS = ("kph", "mph")


def load_velocity_unit():
    unit = _load_settings().get("velocity_unit")
    return unit if unit in VELOCITY_UNITS else "kph"


def save_velocity_unit(unit):
    _save_settings(velocity_unit=unit)


def find_screen_rect(frame, dark=24, min_fraction=0.08, min_fill=0.5, work_width=960):
    """(x, y, w, h) of the Rapsodo screen in a captured frame, or None.

    The screen is the largest bright region: what is around it (letterbox bars, the desktop
    behind a video window) is near black. Small bright things (a "no signal" message, a mouse
    pointer) are too small to count. Measured on a frame at most work_width wide (±2 px)."""
    if frame is None or frame.size == 0:
        return None
    height, width = frame.shape[:2]
    scale = min(1.0, work_width / float(width))
    small = frame if scale == 1.0 else cv2.resize(
        frame, (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA)
    gray = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    mask = (gray > dark).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = (int(v) for v in stats[best])
    if w * h < min_fraction * mask.size or area < min_fill * w * h:
        return None
    left, top = int(round(x / scale)), int(round(y / scale))
    right, bottom = min(width, int(round((x + w) / scale))), min(height, int(round((y + h) / scale)))
    # Within 2 % of an edge the screen reaches it: a screen filling the frame (the iPad mirrored
    # straight into the capture card) keeps exactly the full frame, as before this detection.
    left = 0 if left <= 0.02 * width else left
    top = 0 if top <= 0.02 * height else top
    right = width if right >= 0.98 * width else right
    bottom = height if bottom >= 0.98 * height else bottom
    return left, top, right - left, bottom - top


# Rapsodo runs on an iPad in landscape: 4:3 to 1.44, down to 1.0 when the capture card squeezes
# the picture (a card offering 2560×1080 makes the iPad send that, captured at 1920 wide: ×0.75).
# An upright iPad is 0.75 at most, so it is told apart even then.
MIN_ASPECT = 0.9


def screen_problem(rect):
    """Why this rectangle cannot be the Rapsodo screen ("" if it can)."""
    if rect is None:
        return "擷取畫面中找不到 Rapsodo 畫面。"
    if rect[2] < MIN_ASPECT * rect[3]:
        return "擷取到的畫面是直的：請把平板／手機轉成橫向，全螢幕顯示 Rapsodo。"
    return ""


def same_rect(a, b, frame_size, tolerance=0.01):
    """Whether two screen rectangles differ by less than 1 % of the frame on every edge
    (detection noise, not a moved or resized screen)."""
    if a is None or b is None:
        return a is b
    width, height = frame_size
    limits = (tolerance * width, tolerance * height) * 2
    edges_a = (a[0], a[1], a[0] + a[2], a[1] + a[3])
    edges_b = (b[0], b[1], b[0] + b[2], b[1] + b[3])
    return all(abs(p - q) <= limit for p, q, limit in zip(edges_a, edges_b, limits))


def reference_frame(frame, rect, reference=REFERENCE_SIZE, reference_screen=REFERENCE_SCREEN):
    """The screen found, redrawn where it is in the reference image, black around it: the image
    the crop rectangles and OCR field fractions are measured on."""
    x, y, w, h = rect
    ref_x, ref_y, ref_w, ref_h = reference_screen
    screen = frame[y:y + h, x:x + w]
    shrink = w >= ref_w and h >= ref_h
    canvas = np.zeros((reference[1], reference[0]) + frame.shape[2:], frame.dtype)
    canvas[ref_y:ref_y + ref_h, ref_x:ref_x + ref_w] = cv2.resize(
        screen, (ref_w, ref_h), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    return canvas


class ScreenChangeGate:
    """When to OCR the screen again (fed the reference image, see reference_frame).

    After a pitch Rapsodo redraws its numbers once; animations elsewhere on the screen (the
    trajectory, the spinning ball) keep moving, so only the number fields are compared. OCR
    runs when they differ from the last read and have held still for `still_samples` samples,
    so a half-drawn screen is not read."""

    def __init__(self, fields, changed=8.0, moving=3.0, still_samples=2):
        self.fields = list(fields)  # (x, y, w, h) fractions of the image
        self.changed = changed
        self.moving = moving
        self.still_samples = still_samples
        self.reset()

    def reset(self):
        self._previous = None
        self._read = None
        self._still = 0
        # The screen holds still and still shows the numbers last read: another reading of the
        # same screen can be taken now (see ScreenReadings).
        self.settled = False

    def _signature(self, screen):
        gray = screen if screen.ndim == 2 else cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape[:2]
        parts = []
        for fx, fy, fw, fh in self.fields:
            x1, y1 = int(fx * width), int(fy * height)
            x2, y2 = max(x1 + 1, int((fx + fw) * width)), max(y1 + 1, int((fy + fh) * height))
            parts.append(cv2.resize(gray[y1:y2, x1:x2], (32, 12), interpolation=cv2.INTER_AREA))
        return np.stack(parts).astype(np.float32)

    @staticmethod
    def _difference(a, b):
        """The largest mean change of one field (one new number is enough)."""
        return float(np.abs(a - b).mean(axis=(1, 2)).max())

    def update(self, screen):
        """Feed the screen crop of one sample; True when it should be read now."""
        signature = self._signature(screen)
        moving = (self._previous is not None
                  and self._difference(signature, self._previous) > self.moving)
        self._previous = signature
        self._still = 0 if moving else self._still + 1
        self.settled = False
        if self._still < self.still_samples:
            return False
        if self._read is not None and self._difference(signature, self._read) <= self.changed:
            self.settled = True
            return False
        self._read = signature
        self.settled = True
        return True


PITCH_FIELDS = ("velocity_mph", "total_spin_rpm", "spin_direction", "spin_efficiency_pct",
                "v_break_in", "h_break_in")


class ScreenReadings:
    """The OCR readings of one Rapsodo screen, until they agree on its pitch.

    One reading can be wrong: a screen still being drawn or faded over, a captured frame the OCR
    misreads. Every pitch on the screen shows its velocity; a screen counts as a pitch once
    `agree` readings give it the same velocity, after at most `most` readings (otherwise it is
    no pitch). Each other field takes the value read most often; a value read once counts unless
    another reading of the screen read that field differently (then it stays empty)."""

    def __init__(self, agree=2, most=3):
        self.agree = agree
        self.most = most
        self.readings = []

    def add(self, metrics):
        """One more reading (None: nothing read)."""
        self.readings.append(metrics)

    @property
    def done(self):
        return self._agreed_velocity() is not None or len(self.readings) >= self.most

    def _values(self, field):
        values = {}
        for metrics in self.readings:
            value = getattr(metrics, field, None) if metrics is not None else None
            if value is not None:
                values[value] = values.get(value, 0) + 1
        return values

    def _agreed_velocity(self):
        values = self._values("velocity_mph")
        best = max(values, key=values.get) if values else None
        return best if best is not None and values[best] >= self.agree else None

    def pitch(self):
        """{field: value} of the screen's pitch, or None if the readings did not agree on one."""
        if self._agreed_velocity() is None:
            return None
        pitch = {}
        for field in PITCH_FIELDS:
            values = self._values(field)
            if not values:
                pitch[field] = None
                continue
            best = max(values, key=values.get)
            ties = [value for value, count in values.items() if count == values[best]]
            pitch[field] = best if len(ties) == 1 and (values[best] >= 2 or len(values) == 1) else None
        return pitch


def same_pitch(a, b):
    """Whether two pitches ({field: value}) are the same one: the same velocity, another field
    read on both and equal, and no field that both have differs. Rapsodo shows an earlier pitch
    again when the operator taps it in its list: that is not a new pitch. The velocity alone
    (0.1 km/h steps) often repeats in a session, so it is not enough to call two pitches one."""
    if a.get("velocity_mph") is None or a.get("velocity_mph") != b.get("velocity_mph"):
        return False
    both = [field for field in PITCH_FIELDS[1:]
            if a.get(field) is not None and b.get(field) is not None]
    return bool(both) and all(a[field] == b[field] for field in both)
