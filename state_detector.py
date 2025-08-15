# state_detector.py (Updated - Lenient Squat Detection)

import time
from collections import deque
from typing import Dict, Any
from enum import Enum

class ExercisePhase(Enum):
    IDLE = "idle"
    DESCENDING = "descending"
    BOTTOM = "bottom"
    ASCENDING = "ascending"
    TOP = "top"

class StateDetector:
    def __init__(self, exercise_type='squat', angle_threshold_down=130, angle_threshold_up=150, hold_time=0.1):
        self.exercise_type = exercise_type
        self.angle_threshold_down = angle_threshold_down
        self.angle_threshold_up = angle_threshold_up
        self.hold_time = hold_time

        self.current_phase = ExercisePhase.IDLE
        self.phase_start_time = time.time()
        self.rep_count = 0
        self.partial_rep_count = 0

        self.phase_timestamps = []
        self.rep_timestamps = []
        self.angle_history = deque(maxlen=10)
        self.phase_history = deque(maxlen=5)

        self.current_rep_data = {
            'start_time': None,
            'end_time': None,
            'min_angle': 180,
            'max_angle': 0,
            'phases': []
        }

    def _detect_phase_transition(self, current_angle: float) -> ExercisePhase:
        """Lenient phase transition logic for squats"""

        if self.current_phase == ExercisePhase.IDLE:
            if current_angle < self.angle_threshold_up:
                return ExercisePhase.DESCENDING

        elif self.current_phase == ExercisePhase.DESCENDING:
            if current_angle <= self.angle_threshold_down:
                return ExercisePhase.BOTTOM
            elif current_angle > self.angle_threshold_up:
                return ExercisePhase.TOP

        elif self.current_phase == ExercisePhase.BOTTOM:
            if current_angle > self.angle_threshold_down:
                return ExercisePhase.ASCENDING

        elif self.current_phase == ExercisePhase.ASCENDING:
            if current_angle >= self.angle_threshold_up:
                return ExercisePhase.TOP
            elif current_angle < self.angle_threshold_down:
                return ExercisePhase.BOTTOM

        elif self.current_phase == ExercisePhase.TOP:
            if current_angle < self.angle_threshold_up:
                return ExercisePhase.DESCENDING

        return self.current_phase
    
    def _posture_feedback(self, knee_angle, hip_angle, ankle_angle):
        """Check posture and return corrective feedback if needed."""
        if self.current_phase == ExercisePhase.BOTTOM:
            if knee_angle > 140:
                return "Go deeper"
            elif knee_angle < 70:
                return "Don't go too low"
            if hip_angle < 140:
                return "Keep your back straight"
        elif self.current_phase == ExercisePhase.ASCENDING:
            if hip_angle < 150:
                return "Chest up while coming up"
        elif self.current_phase == ExercisePhase.TOP:
            if knee_angle < 160:
                return "Stand tall at the top"
        return ""

    def detect_state(self, pose_data: Dict[str, Any], primary_angle: float) -> Dict[str, Any]:
        timestamp = pose_data['timestamp']
        self.angle_history.append(primary_angle)
        new_phase = self._detect_phase_transition(primary_angle)

        if new_phase != self.current_phase:
            self.phase_timestamps.append({
                'from_phase': self.current_phase.value,
                'to_phase': new_phase.value,
                'timestamp': timestamp,
                'angle': primary_angle
            })

            self.current_rep_data['phases'].append({
                'phase': self.current_phase.value,
                'duration': timestamp - self.phase_start_time,
                'start_time': self.phase_start_time,
                'end_time': timestamp
            })

            if self.current_phase == ExercisePhase.BOTTOM and new_phase == ExercisePhase.ASCENDING:
                # Completed bottom phase - about to finish rep
                pass

            if self.current_phase == ExercisePhase.TOP and new_phase == ExercisePhase.DESCENDING:
                self.rep_count += 1
                self.current_rep_data['end_time'] = timestamp
                self.rep_timestamps.append({
                    'rep_number': self.rep_count,
                    'timestamp': timestamp,
                    'min_angle': self.current_rep_data['min_angle'],
                    'max_angle': self.current_rep_data['max_angle'],
                    'phases': self.current_rep_data['phases'].copy()
                })
                self.current_rep_data = {
                    'start_time': timestamp,
                    'end_time': None,
                    'min_angle': 180,
                    'max_angle': 0,
                    'phases': []
                }

            if self.current_phase == ExercisePhase.IDLE and new_phase == ExercisePhase.DESCENDING:
                self.current_rep_data['start_time'] = timestamp

            self.current_phase = new_phase
            self.phase_start_time = timestamp

        self.current_rep_data['min_angle'] = min(self.current_rep_data['min_angle'], primary_angle)
        self.current_rep_data['max_angle'] = max(self.current_rep_data['max_angle'], primary_angle)
        self.phase_history.append(self.current_phase)

        feedback = ""
        if self.current_phase == ExercisePhase.BOTTOM:
            feedback = "Hold... Good depth!"
        elif self.current_phase == ExercisePhase.TOP:
            feedback = "Good rep!"
        elif self.current_phase == ExercisePhase.DESCENDING:
            feedback = "Going down..."
        elif self.current_phase == ExercisePhase.ASCENDING:
            feedback = "Coming up..."

        posture_msg = self._posture_feedback(
            knee_angle=primary_angle,       # if knee angle is main
            hip_angle=pose_data.get('hip_angle', 180),
            ankle_angle=pose_data.get('ankle_angle', 90)
        )

        return {
            'current_phase': self.current_phase.value,
            'rep_count': self.rep_count,
            'current_angle': primary_angle,
            'feedback': feedback,          # phase feedback
            'posture_feedback': posture_msg # correction feedback
        }
