import os
import json
import logging
import threading
import time
from collections import deque

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal, QMutex

from Src.calibration import calib_store
from Src.paths import CAMERA_CONFIG_DIR, UI_DIR
from Src.cameras.rate_meter import RateMeter

# 舊格式的相機序號設定檔（已由 Db/Calibration/camera_roles.json 取代，仍保留相容）：
# 放在 UI_Control 目錄下，格式為
#   {"front": "25462483", "side": "25462481"}
# 存在時優先採用，避免為了換相機而修改程式碼。
CAMERA_SN_CONFIG = str(UI_DIR / "camera_serials.json")

# 自動錄影：一直保留最近 540 幀原始畫面（180 fps 約 3 秒、約 2.2 GB），偵測到投完一球時
# 往回取這 540 幀，再多錄 60 幀（約 0.33 秒），每球固定 600 幀。
PRE_TRIGGER_FRAMES = 540
POST_TRIGGER_FRAMES = 60
PITCH_CLIP_FRAMES = PRE_TRIGGER_FRAMES + POST_TRIGGER_FRAMES
# 手動錄影只往回帶 135 幀（約 0.75 秒）
MANUAL_PRE_FRAMES = 135


class RawFrameBuffer:
    """最近的原始幀（含擷取時間）；錄影時先複製尾端幾幀，之後每一幀都接上去。

    擷取執行緒呼叫 add，介面執行緒呼叫 start／stop，以鎖保護。時間用 perf_counter，
    wall_time 換算成電腦時間（time.time 在 Windows 上解析度不夠算幀率）。
    """

    def __init__(self, size=PRE_TRIGGER_FRAMES, clock=time.perf_counter):
        self._lock = threading.Lock()
        self._clock = clock
        self._wall_offset = time.time() - clock()
        self.recent = deque(maxlen=size)
        self.record = None
        self.limit = None
        self.session = 0  # which recording `record` belongs to (see drain)

    def add(self, pair):
        stamped = (self._clock(), pair)
        with self._lock:
            self.recent.append(stamped)
            if self.record is not None and (self.limit is None or len(self.record) < self.limit):
                self.record.append(stamped)

    def start(self, pre_frames, limit=None):
        """開始錄：帶入最近 pre_frames 幀；limit 為總幀數上限（到了就不再加）。
        回傳這次錄影的編號，給 drain 用。"""
        with self._lock:
            self.record = list(self.recent)[-pre_frames:] if pre_frames > 0 else []
            self.limit = limit
            self.session += 1
            return self.session

    def drain(self, session):
        """錄影中：取走目前錄到、還沒取走的幀（與擷取時間），錄影繼續。只取 session 這次錄影的，
        已停止（或已開始下一次）就回傳空的，所以上一次的寫檔執行緒不會拿走下一次的幀。"""
        with self._lock:
            if self.record is None or session != self.session or not self.record:
                return [], []
            record, self.record = self.record, []
        return [pair for _, pair in record], [t for t, _ in record]

    def __len__(self):
        with self._lock:
            return len(self.record) if self.record is not None else 0

    def is_full(self):
        with self._lock:
            return self.record is not None and self.limit is not None and len(self.record) >= self.limit

    def first_wall_time(self):
        """錄影第一幀的電腦時間（time.time 格式）；沒有幀時回傳現在。"""
        with self._lock:
            first = self.record[0][0] if self.record else self._clock()
        return first + self._wall_offset

    def stop(self, session=None):
        """停止錄影，回傳 (幀 list, 擷取時間 list)。給了 session 時只停那一次錄影（已換成下一次就不動）。"""
        with self._lock:
            if session is not None and session != self.session:
                return [], []
            record, self.record, self.limit = self.record or [], None, None
        return [pair for _, pair in record], [t for t, _ in record]

    def clear(self):
        with self._lock:
            self.recent.clear()
            self.record, self.limit = None, None


# 設定檔不存在且自動偵測失敗時的最後備援（原本寫死的值）
FALLBACK_SN1 = "25462483"
FALLBACK_SN2 = "25462481"


def detect_connected_serials():
    """列出目前實際連接的 FLIR 相機序號（依 PySpin 列舉順序）。"""
    try:
        import PySpin
    except ImportError:
        return []

    serials = []
    system = PySpin.System.GetInstance()
    try:
        cam_list = system.GetCameras()
        for i in range(cam_list.GetSize()):
            cam = cam_list.GetByIndex(i)
            try:
                sn = cam.TLDevice.DeviceSerialNumber.GetValue()
                if sn and sn != "unknown":
                    serials.append(sn)
            except Exception:
                pass
            del cam
        cam_list.Clear()
    except Exception as e:
        logging.warning("列舉相機失敗: %s", e)
    finally:
        system.ReleaseInstance()
    return serials


def resolve_camera_serials(sn1=None, sn2=None, pitch_hand=None):
    """決定要使用的兩台相機序號。

    優先順序：明確指定 > Db/Calibration/camera_roles.json（calib.py 第 4 區設定）
             > camera_serials.json（舊格式）> 自動偵測 > 寫死的備援值。
    回傳 (sn1, sn2)。
    """
    if sn1 and sn2:
        return sn1, sn2

    if pitch_hand is not None:
        from Src.cameras.pitch_profiles import profile_serials
        serials = profile_serials(pitch_hand)
        if serials:
            return serials

    # 校正時指定的角色
    try:
        roles = calib_store.load_roles()
    except Exception as e:
        roles = None
        logging.warning("讀取 %s 失敗: %s", calib_store.ROLES_JSON, e)
    if roles:
        logging.info("使用 camera_roles.json: front=%s side=%s", *roles)
        return roles

    # 舊格式設定檔
    if os.path.exists(CAMERA_SN_CONFIG):
        try:
            with open(CAMERA_SN_CONFIG, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            front = cfg.get("front")
            side = cfg.get("side")
            if front and side:
                logging.info("使用 camera_serials.json: front=%s side=%s", front, side)
                return front, side
        except Exception as e:
            logging.warning("讀取 %s 失敗: %s", CAMERA_SN_CONFIG, e)

    # 自動偵測：取前兩台
    detected = detect_connected_serials()
    if len(detected) >= 2:
        logging.info("自動偵測到相機: %s，採用前兩台", detected)
        return detected[0], detected[1]

    logging.warning("無法自動決定相機序號，使用預設值 %s / %s", FALLBACK_SN1, FALLBACK_SN2)
    return FALLBACK_SN1, FALLBACK_SN2


def normalize_fps(fps, default=30.0, min_fps=1.0, max_fps=240.0) -> float:
    try:
        value = float(fps)
    except (TypeError, ValueError):
        return float(default)

    if not np.isfinite(value) or value <= 0:
        return float(default)

    return float(max(min_fps, min(max_fps, value)))

class VideoToImagesThread(QThread):
    emit_signal = pyqtSignal([list, list, float, int])
    _run_flag=True
    def __init__(self,video_path,video_path_2):
        super(VideoToImagesThread, self).__init__()
        self.video_path=video_path
        self.video_path_2=video_path_2

    def video_to_frame(self, input_video_path):
        video_images = []
        vidcap = cv2.VideoCapture(input_video_path)
        fps = vidcap.get(cv2.CAP_PROP_FPS)
        success, image = vidcap.read()
        count = 0
        while success:
            video_images.append(image)
            count += 1
            success, image = vidcap.read()
        vidcap.release()
        return video_images, fps, count

    def run(self):
        try:
            video_images, fps_1, count = self.video_to_frame(self.video_path)
            video_images_2, fps_2, count_2 = self.video_to_frame(self.video_path_2)
        except Exception as exc:  # a damaged file or no memory left: the page must not wait for ever
            print(f"[影片] 讀取失敗：{exc!r}")
            video_images, fps_1, count, video_images_2, fps_2, count_2 = [], 0., 0, [], 0., 0
        # 以第一支影片的 FPS 為主；若第一支無效則回退第二支
        fps = fps_1 if np.isfinite(fps_1) and fps_1 > 0 else fps_2
        # 以較小幀數避免越界
        count = min(count, count_2)
        _run_flag=False
        self.emit_signal.emit(video_images, video_images_2, fps, count)
    def stop(self):
        """Sets run flag to False and waits for thread to finish"""
        self._run_flag = False
        # if self.cap!=None:
        #     self.cap.release()
        print("stop video to image thread")
    
    def isFinished(self):
        print(" finish thread")

from Src.cameras import FlirCameraSystem,DualFlirSystem
class VideoCaptureThread(QThread):
    frame_ready = pyqtSignal(np.ndarray,np.ndarray)
    failed = pyqtSignal(str)  # the cameras stopped delivering images; the thread has ended

    # One incomplete or late image (USB bandwidth, a busy bus) is skipped; only this long
    # without a good pair ends the capture.
    FAIL_AFTER_S = 3.0

    def __init__(self, parent=None, sn1=None, sn2=None, pitch_hand=None):
        super().__init__(parent)
        CONFIG = str(CAMERA_CONFIG_DIR / "GH3_camera_config.yaml")
        CONFIG_2 = str(CAMERA_CONFIG_DIR / "GH3_camera_config_2.yaml")

        # 序號不再寫死：可由呼叫端指定、camera_serials.json 設定、或自動偵測
        SN1, SN2 = resolve_camera_serials(sn1, sn2, pitch_hand)
        self.serial_front = SN1
        self.serial_side = SN2

        # 錄影一律全幀率：每一幀都複製原始 Bayer（約 2 MB/幀）保留下來；顯示仍每 3 幀送一次。
        # 保留最近 PRE_TRIGGER_FRAMES 幀，自動錄影往回取、手動錄影帶入其中的 MANUAL_PRE_FRAMES。
        self.keep_raw = True
        self.raw = RawFrameBuffer(PRE_TRIGGER_FRAMES)
        self._raw_lock = threading.Lock()
        self.rate = RateMeter()  # measured capture FPS, shown on 「相機設定」
        print(f"[VideoCaptureThread] front={SN1}  side={SN2}")

        self.camera1 = FlirCameraSystem(CONFIG,SN1)
        try:
            self.camera2 = FlirCameraSystem(CONFIG_2,SN2)
            self.cameras = DualFlirSystem(self.camera1, self.camera2)
        except Exception:
            self.camera1.release()
            if hasattr(self, 'camera2'):
                self.camera2.release()
            raise
        # if not self.camera1.isOpened() or not self.camera2.isOpened():
        #     raise ValueError(f"Cannot open one or both camera.")
        self.running = False
        self.failure = ""  # why the capture ended by itself ("" while it runs or was stopped)
        self.dropped = 0  # image pairs skipped because one of them failed
    
    def start_capture(self):
        self.running = True
        if not self.isRunning():
            self.start()

    def stop_capture(self):
        self.running = False
        self.wait()
    
    def __del__(self):
        """確保資源被釋放"""
        if hasattr(self, 'running') and self.running:
            self.running = False
        if hasattr(self, 'cameras') and self.cameras is not None:
            try:
                self.cameras.release()
            except:
                pass

    def set_keep_raw(self, enabled: bool):
        """開關全幀率保留；關閉時清掉預錄與錄影中的原始幀以釋放記憶體"""
        with self._raw_lock:
            self.keep_raw = enabled
            if not enabled:
                self.raw.clear()

    def run(self):
        count = 0
        last_good = time.monotonic()
        restarts = getattr(self.cameras, "restarts", lambda: 0)
        restarted = restarts()
        try:
            while self.running:
                ret, frame1, frame2 = self.cameras.get_grayscale_images()
                if not ret:
                    # An incomplete image: both images of the pair were taken, so the cameras
                    # stay in step; skip it. Only a longer outage ends the capture.
                    self.dropped += 1
                    if restarts() != restarted:
                        # A grab timed out and that camera restarted its acquisition alone: the
                        # other one's queued images are not dropped with it, so the pairs after
                        # this could be frames apart. Reconnecting starts both together.
                        self.failure = ("相機取像逾時，兩台相機的畫面可能不再同步，已中斷連接。"
                                        "請確認 USB 線與 GPIO 同步線，再重新連接。")
                        break
                    if time.monotonic() - last_good > self.FAIL_AFTER_S:
                        self.failure = (f"相機超過 {self.FAIL_AFTER_S:g} 秒沒有送出完整畫面，已中斷連接。"
                                        "請確認 USB 線、GPIO 同步線，或其他程式是否占用相機，再重新連接。")
                        break
                    continue
                last_good = time.monotonic()
                count += 1
                self.rate.tick()
                if self.keep_raw:
                    # GetNDArray 指向 SDK 的記憶體，必須複製才能保留
                    self.raw.add((frame1.copy(), frame2.copy()))
                if count % 3 == 0:
                    # 只在發送時轉換為 BGR，不影響骨架偵測用的原始幀
                    rgb_frame1 = cv2.cvtColor(frame1, cv2.COLOR_BayerBG2BGR)
                    rgb_frame2 = cv2.cvtColor(frame2, cv2.COLOR_BayerBG2BGR)
                    self.frame_ready.emit(rgb_frame1, rgb_frame2)  # 每3幀發送一次
        except Exception as exc:  # e.g. a camera unplugged: the SDK raises
            self.failure = f"相機取像錯誤，已中斷連接：{exc}"
        dropped = f"，略過 {self.dropped} 組不完整畫面" if self.dropped else ""
        alone = getattr(self.cameras, "skipped", 0)
        alone = f"，{alone} 張因另一台漏幀而略過" if alone else ""
        print(f"[VideoCaptureThread] 停止: 總捕獲 {count} 幀{dropped}{alone}")
        if self.failure:
            print(f"[VideoCaptureThread] {self.failure}")
        try:
            self.cameras.release()
        finally:
            if self.failure:
                self.failed.emit(self.failure)

    @property
    def side_lag_s(self):
        """Seconds by which the side images are taken after the front ones."""
        return self.cameras.side_lag()

    def lost(self):
        """Why the capture ended by itself while it was meant to run, else ""."""
        if self.running and self.isFinished():
            return self.failure or "相機停止送出畫面，已中斷連接。"
        return ""

def write_videos(sources, paths, fps, total, progress=None, keep_going=lambda: True):
    """Write each source (an iterable of frames) to its mp4 at the same time, one thread per
    file: one encoder manages about 100 fps of 1920 x 1080, two at once about 70 each.

    Raw Bayer frames (one channel) are converted to colour the same way as the live view.
    progress(done, total) is called from the calling thread about five times a second.
    Returns the number of frames written to every file.
    """
    counts = [0] * len(sources)
    errors = []
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    def write(index):
        writer = None
        try:
            for frame in sources[index]:
                if not keep_going():
                    break
                if frame.ndim == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_BayerBG2BGR)
                if writer is None:
                    height, width = frame.shape[:2]
                    writer = cv2.VideoWriter(paths[index], fourcc, fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError(f"無法建立影片檔 {paths[index]}")
                writer.write(frame)
                counts[index] += 1
        except Exception as exc:
            errors.append(exc)
        finally:
            if writer is not None:
                writer.release()

    threads = [threading.Thread(target=write, args=(i,), daemon=True) for i in range(len(sources))]
    for thread in threads:
        thread.start()
    while any(thread.is_alive() for thread in threads):
        for thread in threads:
            thread.join(0.2)
        if progress is not None:
            progress(min(counts), total)
    if errors:
        raise errors[0]
    return min(counts)


class FramesToVideoWriterThread(QThread):
    """后台线程：将帧列表写入两部视频文件"""
    finished = pyqtSignal()  # written (emitted only on success)
    error = pyqtSignal(str)
    progress = pyqtSignal(int)  # percent written

    def __init__(self, frames_list, video_path_1, video_path_2, fps=60):
        super().__init__()
        self.frames_list = frames_list  # [(frame1, frame2), ...]
        self.video_path_1 = video_path_1
        self.video_path_2 = video_path_2
        self.fps = normalize_fps(fps)
        self._running = True

    def run(self):
        if not self.frames_list or len(self.frames_list) == 0:
            self.error.emit("No frames to write")
            return
        # The thread object is kept after writing: do not keep the raw frames (GBs) with it.
        frames, self.frames_list = self.frames_list, None
        total = len(frames)
        try:
            write_videos([(pair[0] for pair in frames), (pair[1] for pair in frames)],
                         [self.video_path_1, self.video_path_2], self.fps, total,
                         progress=lambda done, all_: self.progress.emit(int(100 * done / max(1, all_))),
                         keep_going=lambda: self._running)
            print(f"[ThreadWrite] Saved {total} frames to {self.video_path_1}")
            self.finished.emit()
        except Exception as e:
            self.error.emit(f"Error writing video: {str(e)}")

    def stop(self):
        self._running = False
        self.wait()
