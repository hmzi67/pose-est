# error_detector.py
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import pickle
from sklearn.ensemble import RandomForestClassifier
import joblib

class ErrorDetector:
    def __init__(self, exercise_type='squat', use_ml=True, 
                 user_height=None, user_weight=None):
        self.exercise_type = exercise_type
        self.use_ml = use_ml
        self.user_height = user_height
        self.user_weight = user_weight

        # Load exercise-specific rules
        self.rules = self._load_rules(exercise_type)

        # Load ML model if enabled
        self.ml_classifier = None
        if use_ml:
            self._load_ml_model()

        # User calibration data
        self.calibration_data = {
            'limb_lengths': {},
            'range_of_motion': {},
            'baseline_angles': {}
        }

    def _load_rules(self, exercise_type: str) -> Dict[str, Any]:
        """Load exercise-specific rules"""
        if exercise_type == 'squat':
            return {
                'angles': {
                    'knee': {
                        'min': 70,
                        'max': 170,
                        'optimal_bottom': 90,
                        'severity_weight': 0.8
                    },
                    'hip': {
                        'min': 70,
                        'max': 170,
                        'optimal_bottom': 85,
                        'severity_weight': 0.7
                    },
                    'torso': {
                        'min': 70,
                        'max': 110,
                        'optimal': 85,
                        'severity_weight': 0.9
                    },
                    'ankle': {
                        'min': 65,
                        'max': 90,
                        'optimal': 75,
                        'severity_weight': 0.6
                    }
                },
                'alignment': {
                    'knee_toe': {
                        'max_deviation': 0.15,  # 15% of body width
                        'severity_weight': 0.7
                    },
                    'spine': {
                        'max_curvature': 15,  # degrees
                        'severity_weight': 0.9
                    }
                },
                'balance': {
                    'center_of_mass_shift': 0.2,  # 20% max shift
                    'weight_distribution': 0.6  # 60-40 max imbalance
                }
            }
        else:
            raise ValueError(f"Unknown exercise type: {exercise_type}")

    def _load_ml_model(self):
        """Load pre-trained ML model for error detection"""
        try:
            # In production, load actual trained model
            # self.ml_classifier = joblib.load('models/squat_error_classifier.pkl')

            # For demo, create a dummy classifier
            self.ml_classifier = RandomForestClassifier(n_estimators=100)
            print("[ErrorDetector] ML model loaded (demo mode)")
        except Exception as e:
            print(f"[ErrorDetector] Could not load ML model: {e}")
            self.use_ml = False

    def _calculate_severity(self, value: float, min_val: float, max_val: float, 
                           optimal: float, weight: float) -> float:
        """Calculate error severity score (0-1)"""
        if min_val <= value <= max_val:
            # Calculate distance from optimal
            if value < optimal:
                deviation = (optimal - value) / (optimal - min_val)
            else:
                deviation = (value - optimal) / (max_val - optimal)

            # Apply non-linear scaling for severity
            severity = deviation ** 1.5 * weight
            return min(severity, 1.0)
        else:
            # Out of bounds
            if value < min_val:
                severity = ((min_val - value) / min_val) * weight
            else:
                severity = ((value - max_val) / max_val) * weight
            return min(severity * 1.5, 1.0)  # Higher severity for out of bounds

    def _prepare_ml_features(self, angles: Dict[str, float], velocities: Dict[str, Any],
                            phase: str) -> np.ndarray:
        """Prepare features for ML classifier"""
        features = []

        # Angle features
        for joint in ['knee', 'hip', 'torso', 'ankle']:
            features.append(angles.get(joint, 0))

        # Velocity features
        for joint in ['LEFT_KNEE', 'RIGHT_KNEE', 'LEFT_HIP', 'RIGHT_HIP']:
            vel = velocities.get(joint, {})
            features.append(vel.get('vx', 0))
            features.append(vel.get('vy', 0))

        # Phase encoding
        phase_encoding = {
            'idle': 0, 'descending': 1, 'bottom': 2, 
            'ascending': 3, 'top': 4
        }
        features.append(phase_encoding.get(phase, 0))

        # User features if available
        features.append(self.user_height or 170)  # Default height
        features.append(self.user_weight or 70)   # Default weight

        return np.array(features).reshape(1, -1)

    def detect_errors(self, pose_data: Dict[str, Any], angles: Dict[str, float],
                     state_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Detect posture errors with severity scoring

        Returns: {
            'errors': [{'code': str, 'severity': float, 'message': str, 'correction': str}],
            'overall_score': float,
            'ml_predictions': dict
        }
        """
        errors = []
        rules = self.rules
        phase = state_info['current_phase']
        velocities = pose_data.get('velocities', {})

        # Rule-based error detection
        # Check knee angle
        knee_angle = angles.get('knee_angle', 90)
        knee_rules = rules['angles']['knee']
        knee_severity = self._calculate_severity(
            knee_angle, knee_rules['min'], knee_rules['max'],
            knee_rules['optimal_bottom'] if phase == 'bottom' else 160,
            knee_rules['severity_weight']
        )

        if knee_severity > 0.3:
            if phase == 'bottom' and knee_angle > knee_rules['optimal_bottom'] + 20:
                errors.append({
                    'code': 'shallow_squat',
                    'severity': knee_severity,
                    'message': 'Not going deep enough',
                    'correction': 'Lower your hips until thighs are parallel to ground'
                })
            elif knee_angle < knee_rules['min']:
                errors.append({
                    'code': 'too_deep',
                    'severity': knee_severity,
                    'message': 'Going too low',
                    'correction': 'Stop when thighs are parallel to ground'
                })

        # Check torso angle
        torso_angle = angles.get('torso_angle', 90)
        torso_rules = rules['angles']['torso']
        torso_severity = self._calculate_severity(
            torso_angle, torso_rules['min'], torso_rules['max'],
            torso_rules['optimal'], torso_rules['severity_weight']
        )

        if torso_severity > 0.3:
            if torso_angle < torso_rules['optimal'] - 15:
                errors.append({
                    'code': 'excessive_forward_lean',
                    'severity': torso_severity,
                    'message': 'Leaning too far forward',
                    'correction': 'Keep your chest up and core engaged'
                })
            elif torso_angle > torso_rules['optimal'] + 10:
                errors.append({
                    'code': 'backward_lean',
                    'severity': torso_severity,
                    'message': 'Leaning backward',
                    'correction': 'Maintain slight forward lean'
                })

        # Check knee alignment
        knee_deviation = angles.get('knee_alignment', 0)
        if abs(knee_deviation) > rules['alignment']['knee_toe']['max_deviation']:
            severity = abs(knee_deviation) / rules['alignment']['knee_toe']['max_deviation'] * \
                      rules['alignment']['knee_toe']['severity_weight']
            errors.append({
                'code': 'knee_valgus' if knee_deviation < 0 else 'knee_varus',
                'severity': min(severity, 1.0),
                'message': 'Knees caving in' if knee_deviation < 0 else 'Knees bowing out',
                'correction': 'Keep knees aligned over toes'
            })

        # ML-based error detection
        ml_predictions = {}
        if self.use_ml and self.ml_classifier is not None:
            try:
                features = self._prepare_ml_features(angles, velocities, phase)

                # Get probability predictions for different error types
                # In real implementation, this would use the actual trained model
                # For demo, generate mock predictions
                ml_predictions = {
                    'form_quality': np.random.uniform(0.7, 0.95),
                    'injury_risk': np.random.uniform(0.1, 0.3),
                    'efficiency_score': np.random.uniform(0.6, 0.9)
                }

                # Add ML-detected errors
                if ml_predictions['injury_risk'] > 0.5:
                    errors.append({
                        'code': 'high_injury_risk',
                        'severity': ml_predictions['injury_risk'],
                        'message': 'Form may lead to injury',
                        'correction': 'Focus on controlled movement and proper alignment'
                    })

            except Exception as e:
                print(f"[ErrorDetector] ML prediction failed: {e}")

        # Calculate overall score
        if errors:
            max_severity = max(e['severity'] for e in errors)
            overall_score = 1.0 - (sum(e['severity'] for e in errors) / len(errors)) * 0.7
        else:
            overall_score = 1.0

        # Apply ML adjustment to score
        if ml_predictions.get('form_quality'):
            overall_score = overall_score * 0.7 + ml_predictions['form_quality'] * 0.3

        return {
            'errors': sorted(errors, key=lambda x: x['severity'], reverse=True),
            'overall_score': max(0.0, min(1.0, overall_score)),
            'ml_predictions': ml_predictions,
            'phase': phase,
            'timestamp': pose_data['timestamp']
        }

    def calibrate_user(self, calibration_poses: List[Dict[str, Any]]):
        """Calibrate system to user's body proportions and range of motion"""
        if not calibration_poses:
            return

        # Extract limb lengths from neutral pose
        neutral_pose = calibration_poses[0]
        landmarks = {lm['name']: lm for lm in neutral_pose['landmarks']}

        # Calculate limb lengths
        if 'LEFT_SHOULDER' in landmarks and 'LEFT_ELBOW' in landmarks:
            upper_arm_length = np.sqrt(
                (landmarks['LEFT_SHOULDER']['x'] - landmarks['LEFT_ELBOW']['x'])**2 +
                (landmarks['LEFT_SHOULDER']['y'] - landmarks['LEFT_ELBOW']['y'])**2
            )
            self.calibration_data['limb_lengths']['upper_arm'] = upper_arm_length

        # Store baseline angles and ranges
        # This would be expanded in full implementation
        print("[ErrorDetector] User calibration completed")
