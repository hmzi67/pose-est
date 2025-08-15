# postprocessor.py
import numpy as np
from collections import deque
from typing import Dict, List, Optional, Any
import math

class OneEuroFilter:
    """One Euro Filter for smooth, responsive filtering"""
    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def __call__(self, x, t):
        if self.x_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x

        dt = t - self.t_prev
        if dt <= 0:
            return self.x_prev

        # Calculate derivative
        dx = (x - self.x_prev) / dt

        # Filter derivative
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev

        # Calculate cutoff frequency
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)

        # Filter signal
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev

        # Update state
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t

        return x_hat

    def _alpha(self, cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return dt / (dt + tau)

class KalmanFilter:
    """Simple Kalman filter for joint tracking"""
    def __init__(self, process_variance=1e-5, measurement_variance=1e-1):
        self.process_variance = process_variance
        self.measurement_variance = measurement_variance
        self.posteri_estimate = None
        self.posteri_error_estimate = 1.0

    def update(self, measurement):
        if self.posteri_estimate is None:
            self.posteri_estimate = measurement
            return measurement

        # Prediction
        priori_estimate = self.posteri_estimate
        priori_error_estimate = self.posteri_error_estimate + self.process_variance

        # Update
        blending_factor = priori_error_estimate / (priori_error_estimate + self.measurement_variance)
        self.posteri_estimate = priori_estimate + blending_factor * (measurement - priori_estimate)
        self.posteri_error_estimate = (1 - blending_factor) * priori_error_estimate

        return self.posteri_estimate

class PostProcessor:
    def __init__(self, filter_type='one_euro', window_size=5, 
                 min_cutoff=1.0, beta=0.007, fill_missing=True):
        self.filter_type = filter_type
        self.window_size = window_size
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.fill_missing = fill_missing

        # Storage for filters and history
        self.filters = {}
        self.history = deque(maxlen=window_size)
        self.velocity_history = {}

    def _get_filter(self, joint_name, coord):
        """Get or create filter for specific joint and coordinate"""
        key = f"{joint_name}_{coord}"
        if key not in self.filters:
            if self.filter_type == 'one_euro':
                self.filters[key] = OneEuroFilter(self.min_cutoff, self.beta)
            elif self.filter_type == 'kalman':
                self.filters[key] = KalmanFilter()
            else:  # exponential
                self.filters[key] = {'value': None, 'alpha': 0.3}
        return self.filters[key]

    def _apply_filter(self, value, timestamp, filter_obj):
        """Apply selected filter type"""
        if self.filter_type == 'one_euro':
            return filter_obj(value, timestamp)
        elif self.filter_type == 'kalman':
            return filter_obj.update(value)
        else:  # exponential moving average
            if filter_obj['value'] is None:
                filter_obj['value'] = value
            else:
                filter_obj['value'] = filter_obj['alpha'] * value + (1 - filter_obj['alpha']) * filter_obj['value']
            return filter_obj['value']

    def _calculate_velocity(self, joint_name, x, y, timestamp):
        """Calculate joint velocity"""
        key = joint_name
        if key not in self.velocity_history:
            self.velocity_history[key] = {'x': x, 'y': y, 't': timestamp, 'vx': 0, 'vy': 0}
            return 0, 0

        prev = self.velocity_history[key]
        dt = timestamp - prev['t']
        if dt <= 0:
            return prev['vx'], prev['vy']

        vx = (x - prev['x']) / dt
        vy = (y - prev['y']) / dt

        # Update history
        self.velocity_history[key] = {'x': x, 'y': y, 't': timestamp, 'vx': vx, 'vy': vy}

        return vx, vy

    def _fill_missing_joints(self, landmarks: List[Dict], timestamp: float) -> List[Dict]:
        """Fill missing joints using interpolation from history"""
        if len(self.history) < 2:
            return landmarks

        # Create lookup for current landmarks
        current_joints = {lm['name']: lm for lm in landmarks}
        filled_landmarks = landmarks.copy()

        # Get all joint names from history
        all_joints = set()
        for pose in self.history:
            all_joints.update(lm['name'] for lm in pose['landmarks'])

        # Fill missing joints
        for joint_name in all_joints:
            if joint_name not in current_joints:
                # Find last valid position
                valid_positions = []
                for pose in self.history:
                    for lm in pose['landmarks']:
                        if lm['name'] == joint_name and lm['visibility'] > 0.5:
                            valid_positions.append({
                                'x': lm['x'],
                                'y': lm['y'],
                                'z': lm.get('z', 0),
                                't': pose['timestamp']
                            })

                if valid_positions:
                    # Use most recent valid position
                    last_valid = valid_positions[-1]
                    filled_landmarks.append({
                        'name': joint_name,
                        'x': last_valid['x'],
                        'y': last_valid['y'],
                        'z': last_valid['z'],
                        'visibility': 0.3,  # Mark as interpolated
                        'interpolated': True
                    })

        return filled_landmarks

    def process(self, pose_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply filtering and smoothing to pose data

        Returns enhanced pose data with velocities and smoothed positions
        """
        timestamp = pose_data['timestamp']
        landmarks = pose_data['landmarks']

        # Fill missing joints if enabled
        if self.fill_missing and len(self.history) > 0:
            landmarks = self._fill_missing_joints(landmarks, timestamp)

        # Process each landmark
        smoothed_landmarks = []
        velocities = {}

        for landmark in landmarks:
            joint_name = landmark['name']

            # Skip if visibility too low (unless interpolated)
            if landmark['visibility'] < 0.3 and not landmark.get('interpolated', False):
                continue

            # Apply filters to each coordinate
            x_filter = self._get_filter(joint_name, 'x')
            y_filter = self._get_filter(joint_name, 'y')
            z_filter = self._get_filter(joint_name, 'z')

            smoothed_x = self._apply_filter(landmark['x'], timestamp, x_filter)
            smoothed_y = self._apply_filter(landmark['y'], timestamp, y_filter)
            smoothed_z = self._apply_filter(landmark.get('z', 0), timestamp, z_filter)

            # Calculate velocity
            vx, vy = self._calculate_velocity(joint_name, smoothed_x, smoothed_y, timestamp)
            velocities[joint_name] = {'vx': vx, 'vy': vy}

            # Create smoothed landmark
            smoothed_landmark = landmark.copy()
            smoothed_landmark.update({
                'x': smoothed_x,
                'y': smoothed_y,
                'z': smoothed_z,
                'x_raw': landmark['x'],
                'y_raw': landmark['y'],
                'z_raw': landmark.get('z', 0)
            })

            smoothed_landmarks.append(smoothed_landmark)

        # Update history
        self.history.append({
            'timestamp': timestamp,
            'landmarks': smoothed_landmarks
        })

        # Create output
        output = pose_data.copy()
        output['landmarks'] = smoothed_landmarks
        output['velocities'] = velocities
        output['processing_metadata'] = {
            'filter_type': self.filter_type,
            'smoothing_applied': True,
            'missing_joints_filled': self.fill_missing
        }

        return output
