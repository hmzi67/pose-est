import math
from collections import deque

class PoseAnalyzer:
    def __init__(self, exercise="squat", smooth_frames=5):
        self.exercise = exercise.lower()
        self.knee_angle_history = deque(maxlen=smooth_frames)
        self.rep_count = 0
        self.last_stage = None

    def analyze(self, pose_result):
        """
        Comprehensive squat form analysis
        """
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
            if smooth_knee_angle < 140:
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

        # More sensitive thresholds for feedback
        # Check squat depth
        if stage == "down" and smooth_knee_angle is not None and smooth_knee_angle > 110:
            errors.append("Squat is too shallow. Go deeper.")
            good_form = False

        # Check knee valgus (knees caving in)
        if angles["LEFT_KNEE_ALIGNMENT"] is not None and angles["LEFT_KNEE_ALIGNMENT"] > 10:
            errors.append("Left knee caving in. Push knees out.")
            good_form = False
        if angles["RIGHT_KNEE_ALIGNMENT"] is not None and angles["RIGHT_KNEE_ALIGNMENT"] > 10:
            errors.append("Right knee caving in. Push knees out.")
            good_form = False

        # Check excessive forward lean
        if angles["TORSO_ANGLE"] is not None and angles["TORSO_ANGLE"] < 80:
            errors.append("Excessive forward lean. Keep chest up.")
            good_form = False

        # Additional posture checks
        posture_errors = self._check_overall_posture(landmarks)
        errors.extend(posture_errors)
        if posture_errors:
            good_form = False

        # Always show errors as overlay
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

    def _get_landmark(self, name, landmarks):
        for lm in landmarks:
            if lm.get("name") == name:
                return (lm.get("x", 0), lm.get("y", 0), lm.get("z", 0))
        return None

    def _calculate_angle(self, a, b, c):
        """Returns angle (in degrees) at point b formed by points a-b-c."""
        if None in (a, b, c):
            return None
        ax, ay, az = a
        bx, by, bz = b
        cx, cy, cz = c
        ab = (ax - bx, ay - by, az - bz)
        cb = (cx - bx, cy - by, cz - bz)
        dot_product = ab[0] * cb[0] + ab[1] * cb[1] + ab[2] * cb[2]
        mag_ab = math.sqrt(ab[0]**2 + ab[1]**2 + ab[2]**2)
        mag_cb = math.sqrt(cb[0]**2 + cb[1]**2 + cb[2]**2)
        if mag_ab == 0 or mag_cb == 0:
            return None
        cosine_angle = dot_product / (mag_ab * mag_cb)
        cosine_angle = max(-1.0, min(1.0, cosine_angle))
        angle = math.degrees(math.acos(cosine_angle))
        return angle

    def _calculate_torso_angle(self, shoulder, hip):
        """Calculate torso angle relative to vertical."""
        if None in (shoulder, hip):
            return None
        # Create vertical reference point below hip
        vertical_point = (hip[0], hip[1] - 0.1, hip[2])
        return self._calculate_angle(shoulder, hip, vertical_point)

    def _check_knee_alignment(self, knee, ankle):
        """Check if knee is tracking over toes (not caving in). Returns horizontal deviation."""
        if None in (knee, ankle):
            return None
        # Calculate horizontal deviation in normalized coordinates
        deviation = abs(knee[0] - ankle[0]) * 100  # Convert to percentage
        return deviation

    def _check_overall_posture(self, landmarks):
        """Additional posture checks for proper squat form."""
        errors = []
        # Example: check if person is facing camera (shoulder width)
        left_shoulder = self._get_landmark("LEFT_SHOULDER", landmarks)
        right_shoulder = self._get_landmark("RIGHT_SHOULDER", landmarks)
        if left_shoulder and right_shoulder:
            shoulder_width = abs(left_shoulder[0] - right_shoulder[0])
            if shoulder_width < 0.1:
                errors.append("Face the camera directly")
        # Example: check stance width (ankle vs hip)
        left_ankle = self._get_landmark("LEFT_ANKLE", landmarks)
        right_ankle = self._get_landmark("RIGHT_ANKLE", landmarks)
        left_hip = self._get_landmark("LEFT_HIP", landmarks)
        right_hip = self._get_landmark("RIGHT_HIP", landmarks)
        if all([left_ankle, right_ankle, left_hip, right_hip]):
            hip_width = abs(left_hip[0] - right_hip[0])
            foot_width = abs(left_ankle[0] - right_ankle[0])
            if foot_width < hip_width * 0.8:
                errors.append("Widen your stance")
            elif foot_width > hip_width * 1.5:
                errors.append("Narrow your stance")
        return errors
