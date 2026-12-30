from __future__ import annotations
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from Src.UI_Control.rendering.vis_image import ImageDrawer

import cv2
import numpy as np
import queue
import os
import threading
import json
import pandas as pd
from enum import Enum
from Src.cameras.video_threads import (VideoCaptureThread, VideoToImagesThread, PRE_TRIGGER_FRAMES,
                                       PITCH_CLIP_FRAMES, MANUAL_PRE_FRAMES)
from Src.cameras.manual_recording import ManualRecorder, free_space_problem
from PyQt5.QtWidgets import *
from collections import deque
import time
from Src.analysis.analysis_io import save_pose_records


def normalize_fps(fps, default=30.0, min_fps=1.0, max_fps=2000.0) -> float:
    try:
        value = float(fps)
    except (TypeError, ValueError):
        return float(default)

    if not np.isfinite(value) or value <= 0:
        return float(default)

    return float(max(min_fps, min(max_fps, value)))

class Camera:
    def __init__(self, camera_idx:int = 0):
        self.camera_idx = camera_idx
        self.is_opened = False
        self.pitch_hand = "right"
        self.frame_count = 0
        # 擷取執行緒每 3 幀送 1 張（約 60 fps）；再每 fps_control 張取 1 張給預覽與即時骨架。
        # 原本是 6（約 10 fps），手舉高＋跨步只維持 0.1～0.2 秒，可能只取到 1、2 張而漏判。
        self.fps_control = 2
        self._frame_lock = threading.Lock()
        self.frame_size = None
        self.frame_buffer = queue.Queue()
        self.frame_buffer_2 = queue.Queue()
        self.video_path = None
        self.video_thread = None
        # 錄影一律保留相機每一幀（約 180 FPS 的原始 Bayer），由擷取執行緒的 RawFrameBuffer 收集
        self.is_auto_recording = False
        # 手動錄影（錄影按鈕）：同樣是全幀率，錄影中就由 ManualRecorder 搬到硬碟，沒有長度上限
        self.manual_recording = False
        self.recorder = None  # the current (or last) manual recording
        self.record_error = ""  # why startRecording refused

    def open_camera(self):
        # 開啟相機，並設置回調來處理每一幀
        self.frame_count = 0
        self.video_thread = VideoCaptureThread(pitch_hand=self.pitch_hand)
        self.video_thread.set_keep_raw(True)
        self.video_thread.frame_ready.connect(self.buffer_frame)
        self.video_thread.start_capture()
        self.is_opened = True

    def close_camera(self):
        # 關閉相機，清理資源；手動錄影先停止（已錄到的照樣寫成影片）
        self.stop_recording()
        if self.video_thread is not None:
            # 斷開所有 signal 連接
            try:
                self.video_thread.frame_ready.disconnect()
            except:
                pass
            self.video_thread.stop_capture()
            self.video_thread.wait()  # 確保線程完全結束
            self.video_thread.deleteLater()  # 標記待刪除
            self.video_thread = None
        
        self.is_opened = False
        
        # 清空並重建Queue（避免殘留數據）
        while not self.frame_buffer.empty():
            try:
                self.frame_buffer.get_nowait()
            except:
                break
        while not self.frame_buffer_2.empty():
            try:
                self.frame_buffer_2.get_nowait()
            except:
                break
        self.frame_buffer = queue.Queue()
        self.frame_buffer_2 = queue.Queue()

        # 清理录影相关数据（原始幀放在擷取執行緒的 RawFrameBuffer，隨執行緒一起釋放）
        self.is_auto_recording = False
        self.manual_recording = False

    def toggleCamera(self, is_checked:bool):
        # 根據checkbox狀態切換相機
        if is_checked:
            self.open_camera()
            frame_width = int(self.video_thread.camera1.get_width())
            frame_height = int(self.video_thread.camera1.get_height())
            fps = self.video_thread.camera1.get_fps()
            self.frame_size = (frame_width, frame_height)
            return (frame_width, frame_height, fps)
        else:
            self.close_camera()
            self.frame_size = None
            return (0, 0, 0)

    def buffer_frame(self, frame:np.ndarray, frame_2:np.ndarray):
        """Keep the newest display pair (called on the capture thread).

        這裡收到的是顯示用畫面（每 3 幀 1 張）；錄影的原始幀由擷取執行緒保留。
        只留最新的一組：骨架推論跟不上時丟掉舊畫面，而不是排隊越積越久（觸發會延遲）。
        """
        self.frame_count += 1
        if self.is_opened and self.frame_count % self.fps_control == 0:
            with self._frame_lock:
                for buffer in (self.frame_buffer, self.frame_buffer_2):
                    while True:
                        try:
                            buffer.get_nowait()
                        except queue.Empty:
                            break
                self.frame_buffer.put(frame)
                self.frame_buffer_2.put(frame_2)

    def take_latest_frames(self):
        """(front, side) display frames not shown yet, or None; never blocks."""
        with self._frame_lock:
            if self.frame_buffer.empty() or self.frame_buffer_2.empty():
                return None
            return self.frame_buffer.get_nowait(), self.frame_buffer_2.get_nowait()

    @property
    def is_recording(self) -> bool:
        return self.is_auto_recording or self.manual_recording

    def recording_refusal(self, folder) -> str:
        """Why a manual recording into this folder cannot start ("" when it can). Asked before
        the folder is made, so a refused recording leaves no empty pitch folder behind."""
        if self.video_thread is None:
            return "相機未連接。"
        if self.is_recording:
            return "已經在錄影。"
        return free_space_problem(folder)

    def startRecording(self, filename: str, filename_2: str, on_ready=None) -> bool:
        """手動錄影（全幀率，約 0.75 GB/秒）：ManualRecorder 在錄影中就把幀搬到影片旁的暫存檔，
        停止後在背景寫成影片。不能錄時回傳 False，原因在 record_error。
        on_ready(recorder) 在錄影執行緒開始前呼叫，讓呼叫端先接好訊號（不漏掉很早的失敗）。"""
        self.record_error = self.recording_refusal(os.path.dirname(filename) or ".")
        if self.record_error:
            return False
        self.video_path = filename
        self.video_path_2 = filename_2
        session = self.video_thread.raw.start(MANUAL_PRE_FRAMES)
        self.recorder = ManualRecorder(self.video_thread.raw, session, filename, filename_2,
                                       fallback_fps=self._camera_fps())
        if on_ready is not None:
            on_ready(self.recorder)
        self.recorder.start()
        self.manual_recording = True
        return True

    def manual_record_seconds(self) -> float:
        return self.recorder.seconds() if self.manual_recording and self.recorder is not None else 0.0

    def manual_record_problem(self) -> str:
        """Why the manual recording ended by itself, else "": the disk is full or too slow
        (what it has is written), or the recording failed (its failed signal says so)."""
        if self.manual_recording and self.recorder is not None:
            return self.recorder.problem or self.recorder.error
        return ""

    def manual_record_failed(self) -> bool:
        return self.recorder is not None and self.recorder.phase == "failed"

    def stop_recording(self):
        """停止手動錄影，回傳它的 ManualRecorder（之後在背景寫成影片）；沒有在錄就回傳 None。"""
        if not self.manual_recording:
            return None
        self.manual_recording = False
        recorder = self.recorder
        if recorder is None:
            return None
        recorder.end()
        return recorder

    def lost(self) -> str:
        """Why the open cameras stopped delivering images (they were not closed here), else ""."""
        thread = self.video_thread
        if not self.is_opened or thread is None or not hasattr(thread, "lost"):
            return ""
        return thread.lost()

    def _camera_fps(self):
        try:
            return float(self.video_thread.camera1.get_fps())
        except Exception:
            return 180.0

    def _fps_from_times(self, times):
        """由每一幀的擷取時間算實際幀率；幀太少時用相機設定值。"""
        if len(times) >= 2 and times[-1] > times[0]:
            return normalize_fps((len(times) - 1) / (times[-1] - times[0]))
        return normalize_fps(self.video_thread.camera1.get_fps() if self.video_thread else 180)

    def start_auto_recording(self):
        """偵測到投完一球時呼叫：往回取最近 PRE_TRIGGER_FRAMES 幀，再繼續錄到共 PITCH_CLIP_FRAMES 幀。

        回傳影片第一幀的電腦時間（time.time 格式），用來命名資料夾；沒開相機回傳 None。
        """
        if self.video_thread is None:
            return None
        raw = self.video_thread.raw
        raw.start(PRE_TRIGGER_FRAMES, limit=PITCH_CLIP_FRAMES)
        self.is_auto_recording = True
        return raw.first_wall_time()

    def auto_record_complete(self) -> bool:
        """自動錄影已錄滿 PITCH_CLIP_FRAMES 幀。"""
        return self.is_auto_recording and self.video_thread is not None and self.video_thread.raw.is_full()

    def recorded_frame_count(self) -> int:
        return len(self.video_thread.raw) if self.video_thread is not None else 0

    def stop_auto_recording(self):
        """停止自動錄影，回傳 (幀 list, 實際 FPS)。"""
        self.is_auto_recording = False
        if self.video_thread is None:
            return [], 0.0
        frames, times = self.video_thread.raw.stop()
        return frames, self._fps_from_times(times)

    def setCameraId(self, new_idx: int):
        self.camera_idx = new_idx
        print(f'camera id: {self.camera_idx}')

    def setFPSControl(self, fps:int):
        self.fps_control = fps
        print(f'fps control: {self.fps_control}')

class DataType(Enum):
    DEFAULT = {"name": "default", "tips": "", "filter": ""}
    IMAGE = {"name": "image", "tips": "",
             "filter": "Image files (*.jpeg *.png *.tiff *.psd *.pdf *.eps *.gif)"}
    VIDEO = {"name": "video", "tips": "",
             "filter": "Video files ( *.WEBM *.MPG *.MP2 *.MPEG *.MPE *.MPV *.OGG *.MP4 *.M4P *.M4V *.AVI *.WMV *.MOV *.QT *.FLV *.SWF *.MKV)"}
    CSV = {"name": "csv", "tips": "",
           "filter": "Video files (*.csv)"}
    FOLDER = {"name": "folder", "tips": "", "filter": ""}

class VideoLoader:
    def __init__(self, image_drawer: ImageDrawer =None, image_drawer_2: ImageDrawer =None):
        self.image_drawer = image_drawer
        self.image_drawer_2 = image_drawer_2
        self.video_path = None
        self.video_path_2 = None
        self.folder_path = None
        self.video_size = None
        self.video_fps_raw = None
        self.video_fps = None
        self.video_frames = None
        self.video_frames_2 = None
        self.total_frames = None
        self.video_name = None
        self.video_name_2 = None
        self.is_loading = False
        self.frame_offset = 0  # 幀偏移：正值表示 video_path_2 延遲，負值表示 video_path 延遲
        self.v_t = None
        self._replaced_loads = []  # still reading a video that was replaced: kept until they end

    def loadVideo(self, video_path:str = None, video_path_2:str = None):
        options = QFileDialog.Options()
        if video_path is None:
            video_path, _ = QFileDialog.getOpenFileName(None, "Select Video File", "", "Video Files (*.mp4 *.avi);;All Files (*)", options=options)
            if not video_path:
                return
            # 自動推斷另一支：不論選 CS 或 CF，都整理成「第一支 CS（側面）、第二支 CF（正面）」，
            # 3D 計算固定把第一支當側面套 K_S，順序反了內參就會套錯
            folder = os.path.dirname(video_path)
            basename = os.path.basename(video_path)
            if basename.startswith("CS"):
                video_path_2 = os.path.join(folder, "CF" + basename[2:])
            elif basename.startswith("CF") and os.path.exists(os.path.join(folder, "CS" + basename[2:])):
                video_path, video_path_2 = os.path.join(folder, "CS" + basename[2:]), video_path
                print(f"[影片] 選的是正面，已自動改為先載入側面：{os.path.basename(video_path)}")
            else:
                video_path_2 = None
        if not video_path_2 or not os.path.exists(video_path_2):
            # 若自動推斷失敗，則手動選取
            video_path_2, _ = QFileDialog.getOpenFileName(None, "Select Video File 2", "", "Video Files (*.mp4 *.avi);;All Files (*)", options=options)
            if not video_path_2:
                return
        self.video_path = video_path
        self.video_path_2 = video_path_2
        self.video_name = os.path.splitext(os.path.basename(self.video_path))[0]
        self.video_name_2 = os.path.splitext(os.path.basename(self.video_path_2))[0]
        self.folder_path = os.path.dirname(video_path)
        self.is_loading = True
        previous = self.v_t
        if previous is not None and previous.isRunning():
            # Another video was chosen before this one was read. Its frames are ignored, and the
            # thread is kept until it ends: a QThread destroyed while running ends the program.
            self._replaced_loads.append(previous)
            previous.finished.connect(lambda thread=previous: self._replaced_loads.remove(thread))
        thread = VideoToImagesThread(self.video_path, self.video_path_2)
        thread.emit_signal.connect(lambda *loaded, thread=thread: self._video_read(thread, *loaded))
        self.v_t = thread
        thread.start()

    def _video_read(self, thread, video_frames, video_frames_2, fps, count):
        if thread is self.v_t:  # not a video replaced while it was being read
            self.video_to_frame(video_frames, video_frames_2, fps, count)

    def video_to_frame(self, video_frames, video_frames_2, fps, count):
        # 若影片沒有有效幀，直接中止載入並提示
        if count == 0 or not video_frames or not video_frames_2:
            self.total_frames = 0
            self.video_frames = []
            self.video_frames_2 = []
            self.video_fps = 0
            self.video_size = None
            QMessageBox.warning(None, "影片載入失敗", "影片沒有有效畫面，請確認檔案是否正確；很長的影片也可能是記憶體不足。")
            self.close_thread(self.v_t)
            return

        self.total_frames = count
        self.video_frames = video_frames
        self.video_frames_2 = video_frames_2
        self.video_fps_raw = fps
        self.video_fps = round(normalize_fps(fps), 3)
        self.video_size = (self.video_frames[0].shape[1], self.video_frames[0].shape[0])
        
        self.close_thread(self.v_t)

    def close_thread(self, thread):
        thread.stop()
        self.is_loading = False
        thread = None
    
    def getVideoImage(self, frame_num:int) : 
        if self.video_frames is None or self.video_frames_2 is None:
            return None, None

        if len(self.video_frames) == 0 or len(self.video_frames_2) == 0:
            return None, None

        max_idx = min(len(self.video_frames), len(self.video_frames_2)) - 1
        if max_idx < 0:
            return None, None

        # 應用幀偏移：frame_offset > 0 表示 video_path_2 延遲（需要往前讀），< 0 表示 video_path 延遲
        safe_idx_1 = int(max(0, min(frame_num, max_idx)))
        safe_idx_2 = int(max(0, min(frame_num - self.frame_offset, max_idx)))
        return self.video_frames[safe_idx_1].copy(), self.video_frames_2[safe_idx_2].copy()
    
    def saveVideo(self, output_folder:str = None):
        output_folder = output_folder or self.folder_path
        if not output_folder:
            raise ValueError("No video output folder is available")
        os.makedirs(output_folder, exist_ok=True)

        json_path = os.path.join(output_folder, f"{self.video_name}.json")
        json_path_2 = os.path.join(output_folder, f"{self.video_name_2}.json")

        save_person_df = self.image_drawer.pose_estimater.person_df.copy()
        save_person_df_2 = self.image_drawer_2.pose_estimater.person_df.copy()

        # 🚩 直接儲存完整的 person_df，其中包含 keypoints (原始) 舆 smoothed_keypoints (平滑)
        if os.path.normcase(os.path.abspath(json_path)) != os.path.normcase(os.path.abspath(json_path_2)):
            save_pose_records(json_path, save_person_df.to_dict(orient='records'))
        # Single-video analysis uses the same path twice; the side-view estimator
        # owns the complete analysis and must be the sole writer in that case.
        save_pose_records(json_path_2, save_person_df_2.to_dict(orient='records'))

        # save_location = os.path.join(output_folder, f"{self.video_name}_Sk26.mp4")
        # save_location_2 = os.path.join(output_folder, f"{self.video_name_2}_Sk26.mp4")

        # safe_fps = round(normalize_fps(self.video_fps), 3)
        # if self.video_fps_raw is not None:
        #     print(f"[VideoLoader] loaded fps={self.video_fps_raw}, save fps={safe_fps}")
        # video_writer = cv2.VideoWriter(save_location, cv2.VideoWriter_fourcc(*'mp4v'), safe_fps, self.video_size)
        # video_writer_2 = cv2.VideoWriter(save_location_2, cv2.VideoWriter_fourcc(*'mp4v'), safe_fps, self.video_size)

        # if not video_writer.isOpened() or not video_writer_2.isOpened():
        #     print("Error while opening video writer!")
        #     video_writer.release()
        #     video_writer_2.release()
        #     return

        # for frame_num, frame in enumerate(self.video_frames):
        #     image = self.image_drawer.drawInfo(img = frame, frame_num = frame_num)
        #     video_writer.write(image)
        # for frame_num, frame in enumerate(self.video_frames_2):
        #     image = self.image_drawer_2.drawInfo(img = frame, frame_num = frame_num)
        #     video_writer_2.write(image)

        # video_writer.release()
        # video_writer_2.release()
        print("Store video success")

    def reset(self):
        # 清理视频帧数据（彻底释放内存）
        if self.video_frames is not None:
            self.video_frames.clear() if isinstance(self.video_frames, list) else None
        if self.video_frames_2 is not None:
            self.video_frames_2.clear() if isinstance(self.video_frames_2, list) else None
        
        self.video_path = None
        self.video_path_2 = None
        self.folder_path = None
        self.video_size = None
        self.video_fps_raw = None
        self.video_fps = None
        self.video_frames = None
        self.video_frames_2 = None
        self.total_frames = None
        self.video_name = None
        self.video_name_2 = None
        self.is_loading = False
        self.frame_offset = 0

from typing import Optional, Tuple
class JsonLoader:
    def __init__(self, folder_path:str = None, file_name:str = None):
        self.folder_path = folder_path
        self.file_name = file_name
        self.person_df = pd.DataFrame()

    def load(self) -> Optional[Tuple[str, pd.DataFrame]]:
        if self.folder_path is None or self.file_name is None:
            print("folder_path 或 file_name 尚未設定。")
            return None

        json_path = os.path.join(self.folder_path, f"{self.file_name}.json")
        print(f"Loading from: {json_path}")

        if not os.path.exists(json_path):
            print(f"JSON 檔案 {json_path} 不存在。")
            return None

        try:
            self.person_df = pd.read_json(json_path)
            return json_path, self.person_df
        except Exception as e:
            print(f"讀取 JSON 發生錯誤：{e}")
            return None


class KeyframeJsonLoader:
    """讀取關鍵幀 JSON 檔案的加載器
    
    用途：讀取由 SimpleKeyframeLogger 生成的關鍵幀數據
    格式：
    {
        "pitch_info": {...},
        "foot_contact": {"frame_number": X, "shoulder_hip_angle_deg": Y, ...},
        "max_shoulder_er": {"frame_number": X, "shoulder_angle_deg": Y, ...},
        "release": {"frame_number": X, "wrist_speed_mps": Y, ...}
    }
    """
    
    def __init__(self, json_file_path: str = None):
        self.json_file_path = json_file_path
        self.data = None
    
    def load(self) -> Optional[dict]:
        """讀取關鍵幀 JSON 檔案
        
        Returns:
            讀取的資料字典，包含 pitch_info、foot_contact、max_shoulder_er、release
            讀取失敗返回 None
        """
        if self.json_file_path is None:
            print("json_file_path 尚未設定。")
            return None
        
        if not os.path.exists(self.json_file_path):
            print(f"JSON 檔案 {self.json_file_path} 不存在。")
            return None
        
        try:
            with open(self.json_file_path, 'r', encoding='utf-8') as f:
                self.data = json.load(f)
            print(f"✓ 成功讀取關鍵幀 JSON: {self.json_file_path}")
            return self.data
        except Exception as e:
            print(f"讀取關鍵幀 JSON 發生錯誤：{e}")
            return None
    
    def get_pitch_info(self) -> Optional[dict]:
        """取得投球資訊"""
        if self.data is None:
            return None
        return self.data.get('pitch_info')
    
    def get_keyframe(self, keyframe_type: str) -> Optional[dict]:
        """取得特定關鍵幀資訊
        
        Args:
            keyframe_type: 'foot_contact'、'max_shoulder_er' 或 'release'
        
        Returns:
            關鍵幀資訊字典，包含 frame_number 和其他數據
        """
        if self.data is None:
            return None
        
        if keyframe_type not in ['foot_contact', 'max_shoulder_er', 'release']:
            print(f"未知的關鍵幀類型: {keyframe_type}")
            return None
        
        return self.data.get(keyframe_type)
    
    def get_all_keyframes(self) -> Optional[dict]:
        """取得所有三個關鍵幀資訊
        
        Returns:
            字典包含: {'foot_contact': {...}, 'max_shoulder_er': {...}, 'release': {...}}
        """
        if self.data is None:
            return None
        
        return {
            'foot_contact': self.data.get('foot_contact'),
            'max_shoulder_er': self.data.get('max_shoulder_er'),
            'release': self.data.get('release')
        }
    
    def print_summary(self):
        """打印關鍵幀摘要"""
        if self.data is None:
            print("尚未加載資料")
            return
        
        pitch_info = self.get_pitch_info()
        if pitch_info:
            print(f"\n投球資訊:")
            print(f"  投手: {pitch_info.get('pitcher_id')}")
            print(f"  投球號: {pitch_info.get('pitch_number')}")
            print(f"  影片: {pitch_info.get('video_name')}")
        
        keyframes = self.get_all_keyframes()
        if keyframes:
            print(f"\n關鍵幀資訊:")
            if keyframes['foot_contact']:
                fc = keyframes['foot_contact']
                print(f"  足踝接觸 (FC): 幀{fc.get('frame_number')} - 肩髖角: {fc.get('shoulder_hip_angle_deg', 'N/A')}°, 步距: {fc.get('stride_distance_cm', 'N/A'):.1f}cm")
            if keyframes['max_shoulder_er']:
                mer = keyframes['max_shoulder_er']
                print(f"  最大肩外旋 (MER): 幀{mer.get('frame_number')} - 肩角: {mer.get('shoulder_angle_deg', 'N/A')}°")
            if keyframes['release']:
                br = keyframes['release']
                print(f"  釋放點 (BR): 幀{br.get('frame_number')} - 腕速: {br.get('wrist_speed_mps', 'N/A'):.1f}m/s, 伸展距: {br.get('extension_distance_cm', 'N/A'):.1f}cm")
