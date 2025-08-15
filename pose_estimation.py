# pose_estimation.py
import cv2
import mediapipe as mp
import time
import numpy as np
from typing import Dict, List, Optional, Any

class PoseEstimator:
    def __init__(self, static_image_mode=False, model_complexity=1, 
                 smooth_landmarks=True, enable_segmentation=False, 
                 min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            smooth_landmarks=smooth_landmarks,
            enable_segmentation=enable_segmentation,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.person_id_counter = 0

    def _calculate_bbox(self, landmarks: List[Dict]) -> Optional[Dict[str, float]]:
        """Calculate bounding box from landmarks"""
        if not landmarks:
            return None

        x_coords = [lm['x'] for lm in landmarks if lm['visibility'] > 0.5]
        y_coords = [lm['y'] for lm in landmarks if lm['visibility'] > 0.5]

        if not x_coords or not y_coords:
            return None

        return {
            'x_min': min(x_coords),
            'y_min': min(y_coords),
            'x_max': max(x_coords),
            'y_max': max(y_coords),
            'width': max(x_coords) - min(x_coords),
            'height': max(y_coords) - min(y_coords)
        }

    def process_frame(self, preprocessed_data: Dict[str, Any], draw: bool = True) -> Dict[str, Any]:
        """
        Process preprocessed frame to extract pose landmarks

        Returns pose object with frame_id, bbox, and person_id
        """
        frame = preprocessed_data['frame']
        frame_id = preprocessed_data['frame_id']
        timestamp = preprocessed_data['timestamp']
        transform_metadata = preprocessed_data.get('transform_metadata')

        # Convert BGR to RGB for MediaPipe
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(image_rgb)

        landmarks_list = []
        pose_score = 0.0

        if results.pose_landmarks:
            # Extract landmarks
            for idx, lm in enumerate(results.pose_landmarks.landmark):
                landmark_data = {
                    "name": self.mp_pose.PoseLandmark(idx).name,
                    "x": lm.x,
                    "y": lm.y,
                    "z": lm.z,
                    "visibility": lm.visibility
                }

                # Map back to original coordinates if transform metadata exists
                if transform_metadata:
                    orig_x, orig_y = transform_metadata.map_to_original(lm.x, lm.y)
                    landmark_data["x_original"] = orig_x
                    landmark_data["y_original"] = orig_y

                landmarks_list.append(landmark_data)
                pose_score += lm.visibility

            # Calculate average visibility as pose score
            pose_score = pose_score / len(results.pose_landmarks.landmark)

            # Draw landmarks if requested
            if draw:
                self.mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    self.mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
                )

        # Calculate bounding box
        bbox = self._calculate_bbox(landmarks_list)

        # Generate person ID (in multi-person scenario, this would use tracking)
        person_id = f"person_{self.person_id_counter}"

        return {
            "frame_id": frame_id,
            "timestamp": timestamp,
            "landmarks": landmarks_list,
            "pose_score": pose_score,
            "bbox": bbox,
            "person_id": person_id,
            "frame": frame,
            "transform_metadata": transform_metadata
        }

    def close(self):
        self.pose.close()
