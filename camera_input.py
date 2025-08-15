# camera_input.py
import cv2
import time
import threading
import queue
import base64
import numpy as np
import asyncio
import websockets
import platform
import uuid

class CameraCapture:
    def __init__(self, mode="local", device_index=0, width=640, height=480, fps=30, 
                 queue_size=2, ws_port=8765, auto_exposure=True, exposure_value=-5,
                 brightness=128, contrast=128, backend=None):
        self.mode = mode
        self.device_index = device_index
        self.width = width
        self.height = height
        self.fps = fps
        self.queue = queue.Queue(maxsize=queue_size)
        self.running = False
        self.thread = None
        self.ws_port = ws_port
        self.auto_exposure = auto_exposure
        self.exposure_value = exposure_value
        self.brightness = brightness
        self.contrast = contrast
        self.backend = backend
        self.frame_counter = 0
        self.session_id = str(uuid.uuid4())[:8]

        # Camera properties
        self.actual_width = None
        self.actual_height = None
        self.actual_fps = None
        self.cap = None

    def _get_optimal_camera_backend(self):
        """Determine the best camera backend based on the platform"""
        system = platform.system()
        backends = {
            "Windows": cv2.CAP_DSHOW,
            "Darwin": cv2.CAP_AVFOUNDATION,  # macOS
            "Linux": cv2.CAP_V4L2
        }
        return backends.get(system, cv2.CAP_ANY)

    def _configure_camera(self, cap):
        """Configure camera with optimal settings including exposure"""
        # Set resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency

        # Set exposure
        if not self.auto_exposure:
            system = platform.system()
            if system == "Linux":
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # Manual mode
                cap.set(cv2.CAP_PROP_EXPOSURE, self.exposure_value)
            elif system == "Windows":
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
                cap.set(cv2.CAP_PROP_EXPOSURE, self.exposure_value)
            elif system == "Darwin":  # macOS
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
                cap.set(cv2.CAP_PROP_EXPOSURE, self.exposure_value)

        # Set brightness and contrast
        cap.set(cv2.CAP_PROP_BRIGHTNESS, self.brightness)
        cap.set(cv2.CAP_PROP_CONTRAST, self.contrast)

        # Get actual values
        self.actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.actual_fps = cap.get(cv2.CAP_PROP_FPS)

        print(f"[CameraCapture] Configured: {self.actual_width}x{self.actual_height} @ {self.actual_fps}fps")
        print(f"[CameraCapture] Auto-exposure: {self.auto_exposure}, Exposure: {self.exposure_value}")

    def set_exposure(self, auto=None, value=None):
        """Dynamically adjust exposure settings"""
        if self.cap is None:
            return False

        if auto is not None:
            self.auto_exposure = auto
            if not auto and platform.system() in ["Linux", "Windows"]:
                self.cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25 if platform.system() == "Linux" else 0)

        if value is not None and not self.auto_exposure:
            self.exposure_value = value
            self.cap.set(cv2.CAP_PROP_EXPOSURE, value)

        return True

    def set_brightness_contrast(self, brightness=None, contrast=None):
        """Dynamically adjust brightness and contrast"""
        if self.cap is None:
            return False

        if brightness is not None:
            self.brightness = brightness
            self.cap.set(cv2.CAP_PROP_BRIGHTNESS, brightness)

        if contrast is not None:
            self.contrast = contrast
            self.cap.set(cv2.CAP_PROP_CONTRAST, contrast)

        return True

    def start(self):
        if self.running:
            print("[CameraCapture] Already running.")
            return self

        self.running = True

        if self.mode == "local":
            # Determine backend if not specified
            if self.backend is None:
                self.backend = self._get_optimal_camera_backend()

            # Open camera with specified backend
            self.cap = cv2.VideoCapture(self.device_index, self.backend)

            if not self.cap.isOpened():
                # Fallback to default backend
                self.cap = cv2.VideoCapture(self.device_index)
                if not self.cap.isOpened():
                    raise RuntimeError(f"Cannot open camera {self.device_index}")

            # Configure camera settings
            self._configure_camera(self.cap)

            # Start capture thread
            self.thread = threading.Thread(target=self._capture_loop, daemon=True)
            self.thread.start()

            print("[CameraCapture] Local camera started successfully.")

        elif self.mode == "cloud":
            self.thread = threading.Thread(target=self._start_websocket_server, daemon=True)
            self.thread.start()
            print(f"[CameraCapture] Cloud WebSocket server started on ws://0.0.0.0:{self.ws_port}")

        return self

    def _generate_frame_id(self):
        """Generate unique frame ID"""
        self.frame_counter += 1
        return f"{self.session_id}_{self.frame_counter:08d}"

    def _capture_loop(self):
        frame_interval = 1.0 / self.fps

        while self.running:
            start_time = time.time()
            ret, frame = self.cap.read()

            if not ret:
                print("[CameraCapture] Frame grab failed.")
                time.sleep(0.1)
                continue

            timestamp = time.time()
            frame_id = self._generate_frame_id()

            # Package frame data
            frame_data = {
                "frame": frame,
                "frame_id": frame_id,
                "timestamp": timestamp,
                "width": self.actual_width,
                "height": self.actual_height
            }

            # Store frame in queue
            if not self.queue.full():
                self.queue.put(frame_data)
            else:
                try:
                    self.queue.get_nowait()
                    self.queue.put(frame_data)
                except queue.Empty:
                    pass

            # Maintain target FPS
            elapsed = time.time() - start_time
            sleep_time = max(0, frame_interval - elapsed)
            if sleep_time > 0:
                time.sleep(sleep_time)

    def read(self):
        """Returns frame_data dict or None"""
        try:
            return self.queue.get_nowait()
        except queue.Empty:
            return None

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1)
        if self.cap:
            self.cap.release()
        print("[CameraCapture] Stopped.")
