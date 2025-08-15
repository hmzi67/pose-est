# preprocessor.py
import cv2
import numpy as np
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any

@dataclass
class TransformMetadata:
    """Metadata to map processed coordinates back to original frame"""
    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    crop_x: int
    crop_y: int
    crop_width: int
    crop_height: int
    scale_x: float
    scale_y: float

    def map_to_original(self, x: float, y: float) -> Tuple[float, float]:
        """Map normalized coordinates from processed to original frame"""
        # First, denormalize to processed frame pixels
        proc_x = x * self.processed_width
        proc_y = y * self.processed_height

        # Then scale back to crop dimensions
        crop_x = proc_x * (self.crop_width / self.processed_width)
        crop_y = proc_y * (self.crop_height / self.processed_height)

        # Finally, add crop offset to get original coordinates
        orig_x = crop_x + self.crop_x
        orig_y = crop_y + self.crop_y

        # Normalize to 0-1 range
        return orig_x / self.original_width, orig_y / self.original_height

class Preprocessor:
    def __init__(self, target_height: int = 256, maintain_aspect: bool = True,
                 enable_person_detection: bool = True, roi_padding: float = 0.2):
        self.target_height = target_height
        self.maintain_aspect = maintain_aspect
        self.enable_person_detection = enable_person_detection
        self.roi_padding = roi_padding

        # Initialize person detector if enabled
        if self.enable_person_detection:
            self._init_person_detector()

        # Cache for ROI smoothing
        self.last_roi = None
        self.roi_smooth_factor = 0.3

    def _init_person_detector(self):
        """Initialize lightweight person detector"""
        # Using MobileNet SSD for fast person detection
        prototxt = "deploy.prototxt"  # You'd need these files
        model = "mobilenet_iter_73000.caffemodel"

        # For now, we'll use a simple HOG person detector as fallback
        self.person_detector = cv2.HOGDescriptor()
        self.person_detector.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect_person_roi(self, frame: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        """Detect person bounding box in frame"""
        if not self.enable_person_detection:
            return None

        # Simple HOG detection (replace with better detector in production)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        persons, _ = self.person_detector.detectMultiScale(
            gray, 
            winStride=(8, 8),
            padding=(16, 16),
            scale=1.05
        )

        if len(persons) == 0:
            return None

        # Get largest detection (assuming closest person)
        largest_idx = np.argmax([w * h for x, y, w, h in persons])
        x, y, w, h = persons[largest_idx]

        # Add padding
        pad_w = int(w * self.roi_padding)
        pad_h = int(h * self.roi_padding)

        x = max(0, x - pad_w)
        y = max(0, y - pad_h)
        w = min(frame.shape[1] - x, w + 2 * pad_w)
        h = min(frame.shape[0] - y, h + 2 * pad_h)

        return (x, y, w, h)

    def smooth_roi(self, new_roi: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        """Smooth ROI transitions to avoid jitter"""
        if self.last_roi is None:
            self.last_roi = new_roi
            return new_roi

        # Exponential moving average
        smoothed = []
        for new_val, old_val in zip(new_roi, self.last_roi):
            smoothed_val = int(old_val * (1 - self.roi_smooth_factor) + 
                              new_val * self.roi_smooth_factor)
            smoothed.append(smoothed_val)

        self.last_roi = tuple(smoothed)
        return self.last_roi

    def preprocess(self, frame_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Preprocess frame for pose estimation

        Input: frame_data with 'frame', 'frame_id', 'timestamp'
        Output: preprocessed frame_data with transform metadata
        """
        frame = frame_data['frame']
        original_height, original_width = frame.shape[:2]

        # Detect person ROI if enabled
        roi = self.detect_person_roi(frame)

        if roi is not None:
            # Smooth ROI to reduce jitter
            roi = self.smooth_roi(roi)
            x, y, w, h = roi

            # Crop to ROI
            cropped = frame[y:y+h, x:x+w]
            crop_x, crop_y, crop_width, crop_height = x, y, w, h
        else:
            # Use full frame
            cropped = frame
            crop_x, crop_y = 0, 0
            crop_width, crop_height = original_width, original_height

        # Calculate target dimensions
        if self.maintain_aspect:
            aspect_ratio = cropped.shape[1] / cropped.shape[0]
            target_width = int(self.target_height * aspect_ratio)
        else:
            target_width = self.target_height

        # Resize frame
        processed = cv2.resize(cropped, (target_width, self.target_height))

        # Normalize pixel values to [0, 1]
        processed_normalized = processed.astype(np.float32) / 255.0

        # Create transform metadata
        transform_metadata = TransformMetadata(
            original_width=original_width,
            original_height=original_height,
            processed_width=target_width,
            processed_height=self.target_height,
            crop_x=crop_x,
            crop_y=crop_y,
            crop_width=crop_width,
            crop_height=crop_height,
            scale_x=crop_width / target_width,
            scale_y=crop_height / self.target_height
        )

        # Return preprocessed data
        return {
            'frame': processed,
            'frame_normalized': processed_normalized,
            'frame_id': frame_data['frame_id'],
            'timestamp': frame_data['timestamp'],
            'transform_metadata': transform_metadata,
            'original_frame': frame_data['frame'],
            'roi': roi
        }
