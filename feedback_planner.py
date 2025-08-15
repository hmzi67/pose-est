# feedback_planner.py
import time
from collections import deque
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
import threading

class FeedbackPriority(Enum):
    CRITICAL = 1  # Safety issues
    HIGH = 2      # Major form errors
    MEDIUM = 3    # Minor form issues
    LOW = 4       # Optimization tips
    INFO = 5      # General information

class FeedbackUrgency(Enum):
    IMMEDIATE = 0.0   # No delay
    QUICK = 0.5       # 0.5s delay
    NORMAL = 1.5      # 1.5s delay
    DELAYED = 3.0     # 3s delay

class FeedbackPlanner:
    def __init__(self, voice_rate=160, min_interval=1.5, 
                 escalation_threshold=3, visual_duration=3.0):
        self.voice_rate = voice_rate
        self.min_interval = min_interval
        self.escalation_threshold = escalation_threshold
        self.visual_duration = visual_duration

        # Feedback queues by priority
        self.feedback_queues = {
            priority: deque() for priority in FeedbackPriority
        }

        # Tracking
        self.last_spoken_time = {}
        self.error_persistence = {}
        self.spoken_history = deque(maxlen=10)
        self.visual_messages = []

        # Message templates with variations
        self.message_templates = self._load_message_templates()

        # Lock for thread safety
        self.lock = threading.Lock()

    def _load_message_templates(self) -> Dict[str, List[str]]:
        """Load message templates with variations to avoid repetition"""
        return {
            'shallow_squat': [
                "Go deeper",
                "Lower your hips more",
                "Squat deeper for full range",
                "Try to get thighs parallel"
            ],
            'excessive_forward_lean': [
                "Keep your chest up",
                "Too much forward lean",
                "Straighten your back",
                "Engage your core"
            ],
            'knee_valgus': [
                "Knees caving in",
                "Push knees out",
                "Keep knees over toes",
                "Widen your knees"
            ],
            'good_form': [
                "Great form!",
                "Perfect!",
                "Excellent technique!",
                "Keep it up!"
            ],
            'rep_complete': [
                "Good rep!",
                "Nice one!",
                "Well done!",
                "{count} reps completed"
            ]
        }

    def _get_priority(self, error_code: str, severity: float) -> FeedbackPriority:
        """Determine feedback priority based on error type and severity"""
        critical_errors = ['high_injury_risk', 'dangerous_form']
        high_priority_errors = ['excessive_forward_lean', 'knee_valgus', 'backward_lean']

        if error_code in critical_errors or severity > 0.8:
            return FeedbackPriority.CRITICAL
        elif error_code in high_priority_errors or severity > 0.6:
            return FeedbackPriority.HIGH
        elif severity > 0.4:
            return FeedbackPriority.MEDIUM
        elif severity > 0.2:
            return FeedbackPriority.LOW
        else:
            return FeedbackPriority.INFO

    def _get_urgency(self, priority: FeedbackPriority, persistence: int) -> FeedbackUrgency:
        """Determine urgency based on priority and error persistence"""
        if priority == FeedbackPriority.CRITICAL:
            return FeedbackUrgency.IMMEDIATE
        elif priority == FeedbackPriority.HIGH and persistence > 2:
            return FeedbackUrgency.QUICK
        elif priority == FeedbackPriority.HIGH:
            return FeedbackUrgency.NORMAL
        else:
            return FeedbackUrgency.DELAYED

    def _select_message(self, error_code: str, persistence: int) -> str:
        """Select appropriate message variant based on persistence"""
        templates = self.message_templates.get(error_code, [error_code])

        # Rotate through templates to avoid repetition
        index = persistence % len(templates)
        return templates[index]

    def plan_feedback(self, error_data: Dict[str, Any], state_info: Dict[str, Any]) -> Dict[str, Any]:
        """
        Plan feedback based on errors, state, and history

        Returns: {
            'voice_commands': List[str],
            'visual_overlays': List[Dict],
            'urgency': FeedbackUrgency,
            'should_speak': bool
        }
        """
        with self.lock:
            current_time = time.time()
            errors = error_data.get('errors', [])
            overall_score = error_data.get('overall_score', 1.0)
            phase = state_info.get('current_phase', 'idle')
            rep_count = state_info.get('rep_count', 0)

            # Clear old visual messages
            self.visual_messages = [
                msg for msg in self.visual_messages 
                if current_time - msg['timestamp'] < self.visual_duration
            ]

            # Update error persistence
            current_error_codes = {e['code'] for e in errors}
            for code in list(self.error_persistence.keys()):
                if code in current_error_codes:
                    self.error_persistence[code] += 1
                else:
                    # Decay persistence
                    self.error_persistence[code] = max(0, self.error_persistence[code] - 1)
                    if self.error_persistence[code] == 0:
                        del self.error_persistence[code]

            # Add new errors to persistence tracking
            for error in errors:
                if error['code'] not in self.error_persistence:
                    self.error_persistence[error['code']] = 1

            # Queue feedback by priority
            feedback_items = []

            for error in errors:
                priority = self._get_priority(error['code'], error['severity'])
                persistence = self.error_persistence[error['code']]
                urgency = self._get_urgency(priority, persistence)

                # Check if we should escalate
                if persistence >= self.escalation_threshold:
                    # Escalate priority
                    if priority.value > 1:
                        priority = FeedbackPriority(priority.value - 1)

                feedback_item = {
                    'code': error['code'],
                    'message': self._select_message(error['code'], persistence),
                    'correction': error['correction'],
                    'priority': priority,
                    'urgency': urgency,
                    'severity': error['severity'],
                    'persistence': persistence
                }

                feedback_items.append(feedback_item)

            # Sort by priority and severity
            feedback_items.sort(key=lambda x: (x['priority'].value, -x['severity']))

            # Select items to speak
            voice_commands = []
            should_speak = False

            if feedback_items:
                # Get highest priority item
                top_item = feedback_items[0]

                # Check if enough time has passed since last speech
                last_time = self.last_spoken_time.get(top_item['code'], 0)
                time_since_last = current_time - last_time

                if time_since_last >= top_item['urgency'].value + self.min_interval:
                    # Check if not recently spoken
                    if top_item['message'] not in [h['message'] for h in self.spoken_history]:
                        voice_commands.append(top_item['message'])
                        should_speak = True

                        # Update tracking
                        self.last_spoken_time[top_item['code']] = current_time
                        self.spoken_history.append({
                            'message': top_item['message'],
                            'code': top_item['code'],
                            'timestamp': current_time
                        })

            # Add positive feedback
            elif overall_score > 0.8 and phase == 'top':
                # Good form feedback
                if current_time - self.last_spoken_time.get('good_form', 0) > 5.0:
                    message = self._select_message('good_form', rep_count)
                    voice_commands.append(message)
                    should_speak = True
                    self.last_spoken_time['good_form'] = current_time

            # Prepare visual overlays
            visual_overlays = []

            # Add error messages
            for item in feedback_items[:3]:  # Show top 3 errors
                visual_overlays.append({
                    'type': 'error',
                    'message': item['correction'],
                    'severity': item['severity'],
                    'position': len(visual_overlays)
                })

            # Add score indicator
            visual_overlays.append({
                'type': 'score',
                'value': overall_score,
                'position': 'top-right'
            })

            # Add rep counter
            visual_overlays.append({
                'type': 'rep_counter',
                'count': rep_count,
                'phase': phase,
                'position': 'top-left'
            })

            return {
                'voice_commands': voice_commands,
                'visual_overlays': visual_overlays,
                'urgency': feedback_items[0]['urgency'] if feedback_items else FeedbackUrgency.NORMAL,
                'should_speak': should_speak,
                'overall_score': overall_score,
                'active_errors': len(current_error_codes),
                'max_severity': max([e['severity'] for e in errors], default=0)
            }
