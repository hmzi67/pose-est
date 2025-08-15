# feedback.py (updated with enhanced feedback method)
import cv2
import threading
import pyttsx3
import time
from collections import deque
import numpy as np

class FeedbackManager:
    def __init__(self, voice_rate=160, voice_volume=1.0, smooth_frames=5, speak_interval=2.5):
        # Existing initialization code...
        self.engine = None
        self.tts_available = False

        try:
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', voice_rate)
            self.engine.setProperty('volume', voice_volume)
            self.tts_available = True
        except:
            print("[FeedbackManager] TTS not available")

        self.lock = threading.Lock()
        self.queue = []
        self.last_feedback_text = None
        self.last_spoken_time = 0
        self.speak_interval = speak_interval
        self.error_history = deque(maxlen=smooth_frames)

        if self.tts_available:
            self.thread = threading.Thread(target=self._run_tts, daemon=True)
            self.thread.start()

    def give_enhanced_feedback(self, frame, display_data):
        """Enhanced feedback with planned messages and visual overlays"""
        feedback_plan = display_data.get('feedback_plan', {})
        visual_overlays = feedback_plan.get('visual_overlays', [])
        voice_commands = feedback_plan.get('voice_commands', [])
        should_speak = feedback_plan.get('should_speak', False)
        overall_score = feedback_plan.get('overall_score', 1.0)

        h, w, _ = frame.shape

        # Apply color overlay based on score
        overlay = frame.copy()
        if overall_score > 0.8:
            color = (0, 255, 0)  # Green
            alpha = 0.1
        elif overall_score > 0.5:
            color = (0, 255, 255)  # Yellow
            alpha = 0.15
        else:
            color = (0, 0, 255)  # Red
            alpha = 0.2

        cv2.rectangle(overlay, (0, 0), (w, h), color, -1)
        cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)

        # Draw visual overlays
        for overlay_data in visual_overlays:
            if overlay_data['type'] == 'error':
                y_pos = 100 + overlay_data['position'] * 40
                severity_color = self._get_severity_color(overlay_data['severity'])
                cv2.putText(frame, overlay_data['message'], (50, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, severity_color, 2)

            elif overlay_data['type'] == 'score':
                score_text = f"Score: {int(overlay_data['value'] * 100)}%"
                cv2.putText(frame, score_text, (w - 200, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

                # Draw score bar
                bar_width = 150
                bar_height = 20
                bar_x = w - 200
                bar_y = 70
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height),
                             (100, 100, 100), 2)
                fill_width = int(bar_width * overlay_data['value'])
                bar_color = self._get_score_color(overlay_data['value'])
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_width, bar_y + bar_height),
                             bar_color, -1)

            elif overlay_data['type'] == 'rep_counter':
                rep_text = f"Reps: {overlay_data['count']}"
                phase_text = f"Phase: {overlay_data['phase'].upper()}"
                cv2.putText(frame, rep_text, (50, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
                cv2.putText(frame, phase_text, (50, 85),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

        # Handle voice feedback
        if should_speak and voice_commands and self.tts_available:
            current_time = time.time()
            if current_time - self.last_spoken_time > self.speak_interval:
                with self.lock:
                    self.queue.extend(voice_commands)
                self.last_spoken_time = current_time

        return frame

    def _get_severity_color(self, severity):
        """Get color based on error severity"""
        if severity > 0.7:
            return (0, 0, 255)  # Red
        elif severity > 0.4:
            return (0, 165, 255)  # Orange
        else:
            return (0, 255, 255)  # Yellow

    def _get_score_color(self, score):
        """Get color based on score value"""
        if score > 0.8:
            return (0, 255, 0)  # Green
        elif score > 0.5:
            return (0, 255, 255)  # Yellow
        else:
            return (0, 0, 255)  # Red

    def _run_tts(self):
        """Background thread for TTS"""
        while self.tts_available:
            try:
                if self.queue:
                    with self.lock:
                        msg = self.queue.pop(0)
                    self.engine.say(msg)
                    self.engine.runAndWait()
                else:
                    time.sleep(0.05)
            except Exception as e:
                print(f"[FeedbackManager] TTS error: {e}")
                time.sleep(0.5)
