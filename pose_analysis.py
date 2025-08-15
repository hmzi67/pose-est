import math
from collections import deque

class PoseAnalyzer:
    def analyze(self, pose_result):
        """
        Comprehensive squat form analysis
        """
        import math
        landmarks = pose_result["landmarks"]
        pose_score = pose_result.get("pose_score", 0)

        # Get key landmarks
        left_shoulder = self._get_landmark("LEFT_SHOULDER", landmarks)
        right_shoulder = self._get_landmark("RIGHT_SHOULDER", landmarks)
        left_hip = self._get_landmark("LEFT_HIP", landmarks)
        right_hip = self._get_landmark("RIGHT_HIP", landmarks)
        left_knee = self._get_landmark("LEFT_KNEE", landmarks)
        right_knee = self._get_landmark("RIGHT_KNEE", landmarks)
        left_ankle = self._get_landmark("LEFT_ANKLE", landmarks)
        right_ankle = self._get_landmark("RIGHT_ANKLE", landmarks)

        angles = {}
        # Calculate knee angles
        angles["LEFT_KNEE"] = self._calculate_angle(left_hip, left_knee, left_ankle)
        angles["RIGHT_KNEE"] = self._calculate_angle(right_hip, right_knee, right_ankle)
        # Calculate hip angles
        angles["LEFT_HIP"] = self._calculate_angle(left_shoulder, left_hip, left_knee)
        angles["RIGHT_HIP"] = self._calculate_angle(right_shoulder, right_hip, right_knee)
        # Calculate torso angle (average of both sides)
        left_torso = self._calculate_torso_angle(left_shoulder, left_hip)
        right_torso = self._calculate_torso_angle(right_shoulder, right_hip)
        if left_torso and right_torso:
            angles["TORSO_ANGLE"] = (left_torso + right_torso) / 2
        else:
            angles["TORSO_ANGLE"] = left_torso or right_torso
        # Check knee alignment
        angles["LEFT_KNEE_ALIGNMENT"] = self._check_knee_alignment(left_knee, left_ankle)
        angles["RIGHT_KNEE_ALIGNMENT"] = self._check_knee_alignment(right_knee, right_ankle)

        # Average knee angle for phase detection
        avg_knee_angle = None
        if angles["LEFT_KNEE"] and angles["RIGHT_KNEE"]:
            avg_knee_angle = (angles["LEFT_KNEE"] + angles["RIGHT_KNEE"]) / 2
            self.knee_angle_history.append(avg_knee_angle)
        # Smooth knee angle
        if self.knee_angle_history:
            smooth_knee_angle = sum(self.knee_angle_history) / len(self.knee_angle_history)
        else:
            smooth_knee_angle = avg_knee_angle

        # Phase detection with hysteresis
        if smooth_knee_angle:
            if smooth_knee_angle < 130:
                stage = "down"
            else:
                stage = "up"
        else:
            stage = "up"

        # Rep counting
        if self.last_stage == "down" and stage == "up":
            self.rep_count += 1
        self.last_stage = stage

        # Form analysis
        errors = []
        warnings = []
        good_form = True

        # Check squat depth
        if stage == "down" and smooth_knee_angle is not None and smooth_knee_angle > 120:
            errors.append("Squat is too shallow. Go deeper.")
            good_form = False

        # Check knee valgus (knees caving in)
        if angles["LEFT_KNEE_ALIGNMENT"] is not None and angles["LEFT_KNEE_ALIGNMENT"] > 15:
            errors.append("Left knee caving in. Push knees out.")
            good_form = False
        if angles["RIGHT_KNEE_ALIGNMENT"] is not None and angles["RIGHT_KNEE_ALIGNMENT"] > 15:
            errors.append("Right knee caving in. Push knees out.")
            good_form = False

        # Check excessive forward lean
        if angles["TORSO_ANGLE"] is not None and angles["TORSO_ANGLE"] < 75:
            errors.append("Excessive forward lean. Keep chest up.")
            good_form = False

        # Additional posture checks
        posture_errors = self._check_overall_posture(landmarks)
        errors.extend(posture_errors)
        if posture_errors:
            good_form = False

        return {
            "timestamp": pose_result["timestamp"],
            "angles": angles,
            "errors": errors,
            "warnings": warnings,
            "exercise_stage": stage,
            "good_form": good_form,
            "reps": self.rep_count,
            "pose_score": pose_score
        }
