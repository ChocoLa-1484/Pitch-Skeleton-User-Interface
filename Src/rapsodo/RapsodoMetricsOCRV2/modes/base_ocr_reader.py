from __future__ import annotations

import logging
import os
import shutil
import threading
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image

import Src.rapsodo.RapsodoMetricsOCRV2.config as config

_DEBUG_DIR = Path(__file__).parent.parent / "debug"

# Ensure Tesseract binary is found on Windows regardless of PATH in threads
TESSERACT_EXE = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def tesseract_path() -> str | None:
    """The Tesseract program: the UB Mannheim install folder, else the one on PATH."""
    if Path(TESSERACT_EXE).is_file():
        return TESSERACT_EXE
    return shutil.which("tesseract")


pytesseract.pytesseract.tesseract_cmd = tesseract_path() or TESSERACT_EXE
from Src.rapsodo.RapsodoMetricsOCRV2.models import BaseMetrics, RelativeROI

logger = logging.getLogger(__name__)


# ── EasyOCR lazy singleton ────────────────────────────────────────────────────
# Loaded once on first call, reused for the entire process lifetime.
# GPU is used if available.
_easyocr_reader = None
_easyocr_lock = threading.Lock()


class _OneAtATimeReader:
    """The EasyOCR reader, running one readtext at a time.

    PitchingOCRReader.read reads its fields in six threads. Several of them inside EasyOCR at
    once on the GPU (the recogniser's cuDNN LSTM and its copies to and from the GPU) can wait
    on each other forever: two threads spin at full CPU and the read never returns. Seen after
    about 6 to 14 reads of the same screen; in the main program the 2D tab then stayed white.
    One recognition takes tens of milliseconds, so waiting for each other costs little.
    """

    def __init__(self, reader):
        self._reader = reader
        self._lock = threading.Lock()

    def readtext(self, *args, **kwargs):
        with self._lock:
            return self._reader.readtext(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._reader, name)


def _import_easyocr():
    """Import easyocr in a process that already runs torch.

    In the main program's conda env (Pitcher) torch brings Intel's OpenMP (libiomp5md.dll),
    while conda's numpy uses MKL with LLVM's OpenMP (libomp.dll). easyocr's imports (skimage)
    call numpy.linalg, which loads the second runtime, and OpenMP then ends the whole process
    ("OMP: Error #15"). Allow both, as calib.py and calibrate.py already do.
    """
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")
    import easyocr
    return easyocr


def _get_easyocr_reader():
    """Return the module-level EasyOCR reader, creating it on first call."""
    global _easyocr_reader
    with _easyocr_lock:  # the field threads must not each make one
        if _easyocr_reader is None:
            easyocr = _import_easyocr()
            logger.info("Initialising EasyOCR reader (one-time, GPU if available)…")
            _easyocr_reader = _OneAtATimeReader(easyocr.Reader(["en"], gpu=True, verbose=False))
            logger.info("EasyOCR reader ready (device: %s)", _easyocr_reader.device)
    return _easyocr_reader


def warm_up_easyocr() -> None:
    """
    Eager-initialise EasyOCR so the first OCR call in the hot path isn't
    blocked by 1–3 s of model loading.

    Measured effect: on a cold start the first `_get_easyocr_reader()` call
    takes ~2 s (CPU) to ~8 s (mixed). During that wait the OCRWorker thread
    blocks while the VideoProcessor keeps feeding frames into the bounded
    task queue. The queue fills, the producer blocks on `put()`, and counter
    samples get silently dropped — which is how the first run of the
    pitcher video lost balls while the second run (same Python process,
    EasyOCR already warm) picked up more entries.

    Call this from the UI startup path (e.g. `VideoPlayerWindow.__init__`)
    or from any headless driver before starting `VideoProcessor`. Safe to
    call multiple times — the singleton guard in `_get_easyocr_reader()`
    makes subsequent calls no-ops.

    Runs a tiny dummy inference on a 32×32 grayscale image so the PyTorch
    graph is fully compiled. Without this, the first real call still pays
    ~300–500 ms of kernel-warmup even after the singleton is constructed.
    """
    reader = _get_easyocr_reader()
    dummy = np.zeros((32, 32), dtype=np.uint8)
    try:
        reader.readtext(dummy, allowlist="0123456789.")
    except Exception as exc:  # noqa: BLE001 — warm-up is best-effort
        logger.debug("EasyOCR warm-up inference failed (non-fatal): %s", exc)


class BaseOCRReader:
    """
    Shared OCR preprocessing pipeline.

    Subclasses must define:
        ROI_DEFINITIONS  : dict[str, RelativeROI]
        VALIDATION_RANGES: dict[str, tuple[float, float]]

    and override:
        read(screen_crop) -> BaseMetrics | None
    """

    ROI_DEFINITIONS: dict[str, RelativeROI] = {}
    VALIDATION_RANGES: dict[str, tuple[float, float]] = {}

    # Weighted-vote threshold (Fix 4d frac60_min3). Override in subclass
    # to raise the bar for specific modes whose font or layout produces
    # noisier PSM ties. Pitching uses frac70_min4 because the italic-
    # bold '7'/'8'/'9' causes leading-digit eats that a 60 % winner can
    # still sneak past. Hitting stays at 60/3 — that rule is pinned by
    # the Fix 4d simulation table in _read_field() below.
    VOTE_MIN_FRACTION: float = 0.60
    VOTE_MIN_TOTAL: int = 3

    # Per-field white-border padding. When set to a mapping from field
    # name → border width in pixels, _read_field() will pad the
    # binarised crop with a white border before handing it to Tesseract.
    # This rescues cases where the italic-bold ascender of a leading
    # '7' / '9' reaches the top edge of the crop and gets merged with
    # the image border during layout analysis (e.g. pitching velocity
    # 74.6 reads as "46.0"). Padding with white gives Tesseract
    # breathing room and lets it see the full ascender.
    #
    # Default: empty (no padding). Pitching overrides this per-field
    # because adding padding to total_spin_rpm hurts that field (see
    # Fix 10 measure notes in pitching.py).
    BINARISED_BORDER_PX: dict[str, int] = {}

    # Save the binarised crop of a field that could not be read to debug/ (for tuning the
    # readers on videos). The main program reads the screen live and turns this off.
    SAVE_FAILED_CROPS: bool = True

    def _read_field(
        self,
        screen_crop: np.ndarray,
        roi: RelativeROI,
        frame_index: int = -1,
        crop: np.ndarray | None = None,
    ) -> float | None:
        """Convenience wrapper — returns only the winner value."""
        winner, _ = self._read_field_full(screen_crop, roi, frame_index, crop)
        return winner

    def _read_field_full(
        self,
        screen_crop: np.ndarray,
        roi: RelativeROI,
        frame_index: int = -1,
        crop: np.ndarray | None = None,
    ) -> tuple[float | None, dict[float, int]]:
        """
        Extract a single numeric field from the screen crop.

        Pipeline:
            1. Crop ROI using relative coordinates (or read `crop`: the field
               already cut out, e.g. cleaned by the subclass)
            2. Convert to grayscale
            3. Upscale by OCR_UPSCALE_FACTOR with INTER_LANCZOS4
            4. Adaptive threshold binarisation (replaces contrast enhancement)
            5. Run Tesseract with digit/dot/minus whitelist
            6. Parse to float; validate against VALIDATION_RANGES

        On complete failure (all attempts exhausted), saves the preprocessed
        crop to debug/{field}_{frame_index}.png for post-hoc diagnosis.
        """
        if crop is None:
            h, w = screen_crop.shape[:2]

            x1 = int(roi.x * w)
            y1 = int(roi.y * h)
            x2 = int((roi.x + roi.w) * w)
            y2 = int((roi.y + roi.h) * h)

            # Guard against degenerate crops
            if x2 <= x1 or y2 <= y1:
                logger.debug("Degenerate ROI crop: (%d,%d,%d,%d)", x1, y1, x2, y2)
                return None, {}

            crop = screen_crop[y1:y2, x1:x2]
        if crop.size == 0:
            return None, {}

        # Step 2 – grayscale
        if len(crop.shape) == 3:
            crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        # Step 3 – upscale
        new_w = crop.shape[1] * config.OCR_UPSCALE_FACTOR
        new_h = crop.shape[0] * config.OCR_UPSCALE_FACTOR
        crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        # Steps 4–6 – adaptive threshold + Tesseract with full PSM × (blk, C)
        # sweep + psm7_2x weighted vote rule (Fix 4d) + 3x3 morphological
        # closing (Fix 4f).
        #
        # Video-compressed frames show per-frame pixel variation that makes a
        # single fixed (block_size, C) pair unreliable, and Tesseract's layout
        # analysis is sensitive to tiny crop-size differences. Prior behaviour
        # was "first parse + in-range wins" — empirically this produced 4 out
        # of 30 silent-wrong cells on Rapsodo_GT.json even after ROI width was
        # tuned in Fix 4b (0.22 → 0.165 to trim unit glyphs).
        #
        # Root cause: the first in-range candidate is often a minority
        # misread. Fix 4c collected ALL in-range readings across all 21
        # attempts and applied frac60_min3 (unweighted majority ≥60 % of
        # ≥3 readings). That held the red line (0 silent-wrong) but
        # dropped 5 baseline-correct cells to null.
        #
        # Inspect-nulls analysis (Fix 4d diagnostic) revealed PSM 7 is
        # systematically the most reliable segmenter for the Rapsodo digit
        # font — for 5 of the 11 null cells, PSM 7 already had a correct
        # majority but was being diluted to below-60 % by PSM 11/4 misreads.
        # Example: #1 distance — PSM7 reads 7×131 (correct), PSM11/4 read
        # 3/31 (garbage). Unweighted = 7/14 = 50 % → frac60_min3 rejects.
        # Weighted (PSM7=2×) = 14/21 = 67 % → winner stands.
        #
        # Rule chosen: psm7_2x + frac60_min3 threshold. Simulation
        # (Fix 4d measure-rules) over all 30 numeric cells:
        #
        #     rule            CORRECT  SILENT_WRONG  NULL
        #     frac60_min3     19       0             11
        #     psm7_2x         21       0             9     ← chosen
        #     psm7_3x         23       2             5     ← red line broken
        #     psm7_only_min3  24       1             5     ← red line broken
        #
        # Higher PSM 7 weights (3× or PSM7-only) bring back silent-wrong
        # via #4 distance (PSM7 consistently misreads as 207 when GT=227).
        # At 2×, the PSM 11/4 dilution still keeps #4 distance's bad
        # winner below the 60 % threshold → null (honest failure).
        #
        # The user's red line is (乙): NO silent-wrong values may leak
        # through. psm7_2x preserves it while recovering #1 dist and
        # #10 launch_angle relative to frac60_min3.
        #
        # Fix 4f: morphological 3×3 CLOSING applied after adaptive
        # thresholding. Motivation: the Rapsodo font's decimal dot is
        # only ~3 binarised pixels wide at the current upscale factor,
        # and Tesseract occasionally drops it (e.g. #8 EV "77.6" → "776",
        # #7 LA "8.5" → "85"). Closing = dilate → erode, which on a
        # WHITE-BG / BLACK-TEXT binarised image fills small gaps inside
        # character strokes without inflating strokes overall. Simulation
        # across morph variants (measure-morph):
        #
        #     variant      CORRECT  SILENT_WRONG  NULL
        #     none         21       0             9
        #     erode_2x2    23       2             5    ← red line broken
        #     erode_3x3    21       2             7    ← red line broken
        #     dilate_2x2   20       2             8    ← red line broken
        #     close_3x3    22       0             8    ← chosen
        #
        # close_3x3 is the only variant that stays on the red line AND
        # gains a cell (#7 launch_angle 8.5). Pure erode variants merge
        # adjacent digits under extreme thresholds and create silent
        # misreads like #4 LA 27.6 → 21.6.
        last_binarised = crop  # fallback for debug save
        _CLOSE_KERNEL = np.ones((3, 3), np.uint8)
        # Resolve per-field white-border width (0 = no padding).
        field_name_for_border = next(
            (name for name, r in self.ROI_DEFINITIONS.items() if r == roi),
            "",
        )
        border_px = self.BINARISED_BORDER_PX.get(field_name_for_border, 0)
        # Weighted tally of rounded-to-1-decimal in-range readings.
        # PSM 7 contributes 2 per hit, PSM 11 & 4 contribute 1 per hit.
        votes: dict[float, int] = {}
        for psm in config.OCR_PSM_FALLBACK_MODES:
            tess_cfg = config.build_tesseract_config(psm)
            psm_weight = 2 if psm == 7 else 1
            for blk, C in config.OCR_ADAPTIVE_ATTEMPTS:
                binarised = cv2.adaptiveThreshold(
                    crop, 255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY,
                    blk, C,
                )
                # Fix 4f: 3×3 closing to heal broken strokes / tiny
                # decimal dots before handing to Tesseract.
                binarised = cv2.morphologyEx(
                    binarised, cv2.MORPH_CLOSE, _CLOSE_KERNEL
                )
                # Fix 10a: optional white border to give Tesseract
                # layout analysis breathing room for italic-bold
                # ascenders that touch the crop edge. Per-field via
                # BINARISED_BORDER_PX.
                if border_px > 0:
                    binarised = cv2.copyMakeBorder(
                        binarised,
                        border_px, border_px, border_px, border_px,
                        cv2.BORDER_CONSTANT,
                        value=255,
                    )
                last_binarised = binarised
                raw_text: str = pytesseract.image_to_string(
                    Image.fromarray(binarised), config=tess_cfg
                )
                cleaned = raw_text.strip().replace(" ", "")
                try:
                    value = float(cleaned)
                except ValueError:
                    logger.debug(
                        "OCR parse failure (psm=%d blk=%d C=%d): %r",
                        psm, blk, C, raw_text,
                    )
                    continue
                if not self._in_range(value, roi):
                    logger.debug(
                        "Value %.2f out of range for ROI (psm=%d blk=%d C=%d)",
                        value, psm, blk, C,
                    )
                    continue
                key = round(value, 1)
                votes[key] = votes.get(key, 0) + psm_weight

        # Apply psm7_2x + weighted vote rule. `votes` holds PSM-weighted
        # totals. Pitching uses frac70_min4 thresholds to counter
        # italic-digit leading-eats.
        if votes:
            sorted_votes = sorted(votes.items(), key=lambda kv: -kv[1])
            winner_val, winner_cnt = sorted_votes[0]
            total = sum(votes.values())
            if (
                total >= self.VOTE_MIN_TOTAL
                and winner_cnt / total >= self.VOTE_MIN_FRACTION
            ):
                logger.debug(
                    "Weighted vote winner %.1f (%d/%d = %.1f%%)",
                    winner_val, winner_cnt, total, winner_cnt / total * 100,
                )
                return winner_val, votes
            logger.debug(
                "Weighted vote rejected: winner=%.1f %d/%d (%.1f%%) — returning None",
                winner_val, winner_cnt, total, winner_cnt / total * 100,
            )

        # All attempts exhausted or vote rule rejected — save debug crop
        if not self.SAVE_FAILED_CROPS:
            return None, votes
        field_name = next(
            (name for name, r in self.ROI_DEFINITIONS.items() if r == roi),
            "unknown",
        )
        try:
            _DEBUG_DIR.mkdir(exist_ok=True)
            debug_path = _DEBUG_DIR / f"debug_{field_name}_{frame_index}.png"
            cv2.imwrite(str(debug_path), last_binarised)
            logger.debug("Saved OCR failure crop: %s", debug_path)
        except OSError as exc:
            logger.debug("Could not save debug crop: %s", exc)

        return None, votes

    def _in_range(self, value: float, roi: RelativeROI) -> bool:
        """Validate value against the VALIDATION_RANGES entry matching this ROI."""
        for field_name, field_roi in self.ROI_DEFINITIONS.items():
            if field_roi == roi:
                lo, hi = self.VALIDATION_RANGES[field_name]
                in_range = lo <= value <= hi
                if not in_range:
                    logger.debug(
                        "Value %.2f out of range [%.2f, %.2f] for field '%s'",
                        value, lo, hi, field_name,
                    )
                return in_range
        return True  # Unknown ROI – pass through

    def read(self, screen_crop: np.ndarray) -> BaseMetrics | None:
        """Override in subclasses to return a typed metrics object."""
        raise NotImplementedError
