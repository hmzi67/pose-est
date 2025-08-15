# app.py
import cv2
import sys
import time  # <-- needed
from camera_input import CameraCapture
from preprocessor import Preprocessor
from pose_estimation import PoseEstimator
from postprocessor import PostProcessor
from pose_analysis import PoseAnalyzer
from state_detector import StateDetector
from error_detector import ErrorDetector
from feedback_planner import FeedbackPlanner
from feedback import FeedbackManager

# ---- helper: check lower-body visibility ------------------------------------
def lower_body_visible(landmarks, vis_thresh=0.5):
    want = {"LEFT_HIP","RIGHT_HIP","LEFT_KNEE","RIGHT_KNEE","LEFT_ANKLE","RIGHT_ANKLE"}
    seen = 0
    for lm in landmarks:
        if lm["name"] in want and lm.get("visibility", 0.0) >= vis_thresh:
            seen += 1
    # require at least hips + one knee + one ankle visible
    return seen >= 4

def main():
    print("[Squat Form Monitor] Initializing components...")

    cam = CameraCapture(
        mode="local", 
        width=1280, 
        height=720,
        fps=30,
        auto_exposure=True
    ).start()

    preprocessor = Preprocessor(
        target_height=512,
        maintain_aspect=True,
        enable_person_detection=False
    )

    pose_estimator = PoseEstimator(
        model_complexity=2,
        smooth_landmarks=True,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    post_processor = PostProcessor(
        filter_type='one_euro',
        min_cutoff=1.0,
        beta=0.007,
        fill_missing=True
    )

    analyzer = PoseAnalyzer(exercise="squat")
    state_detector = StateDetector(
        exercise_type='squat',
        angle_threshold_down=110,
        angle_threshold_up=160
    )

    error_detector = ErrorDetector(exercise_type='squat', use_ml=True)
    feedback_planner = FeedbackPlanner(min_interval=1.5, escalation_threshold=3)
    feedback_manager = FeedbackManager()

    print("\n[Squat Form Monitor] Ready!")
    print("- Stand far enough back so hips, knees, and ankles are in frame")
    print("- Press 'q' to quit | 'r' reset reps | 'c' calibrate | 's' save session")

    calibration_poses = []
    calibrating = False

    while True:
        try:
            frame_data = cam.read()
            if frame_data is None:
                continue

            preprocessed = preprocessor.preprocess(frame_data)

            # Pose estimation (draw=True draws on pose_data['frame'])
            pose_data = pose_estimator.process_frame(preprocessed, draw=True)

            # If no landmarks at all, show message and continue
            if not pose_data or not pose_data.get("landmarks"):
                frame = preprocessed['frame'].copy()
                cv2.putText(frame, "No person detected", (50, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow("Squat Form Monitor", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            # Post-process / smoothing
            smoothed_pose = post_processor.process(pose_data)

            # ---- gate: ensure lower body visible before squat analysis -------
            if not lower_body_visible(smoothed_pose["landmarks"], vis_thresh=0.5):
                # Show the already-drawn pose frame so you see landmarks
                display_frame = pose_data['frame'].copy()
                cv2.putText(display_frame,
                            "Move back so hips, knees, ankles are visible",
                            (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                cv2.imshow("Squat Form Monitor", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue
            # -------------------------------------------------------------------

            # Analyze pose (angles, errors specific to squat)
            analysis = analyzer.analyze(smoothed_pose)

            # Primary angle for state detector (prefer knee avg)
            left_knee_angle = analysis['angles'].get('LEFT_KNEE')
            right_knee_angle = analysis['angles'].get('RIGHT_KNEE')
            if left_knee_angle is not None and right_knee_angle is not None:
                primary_angle = (left_knee_angle + right_knee_angle) / 2
            else:
                primary_angle = left_knee_angle if left_knee_angle is not None else right_knee_angle

                

            # If for some reason no knee angle, skip state detection this frame
            if primary_angle is None:
                display_frame = pose_data['frame'].copy()
                cv2.putText(display_frame, "Hold still for knee detection...",
                            (50, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                cv2.imshow("Squat Form Monitor", display_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                continue

            state_info = state_detector.detect_state(smoothed_pose, primary_angle)

            error_data = error_detector.detect_errors(
                smoothed_pose, analysis['angles'], state_info
            )

        

            feedback_plan = feedback_planner.plan_feedback(error_data, state_info)

            display_data = {
                'errors': error_data['errors'],
                'warnings': [],
                'reps': state_info['rep_count'],
                'exercise_stage': state_info['current_phase'],
                'good_form': error_data['overall_score'] > 0.7,
                'pose_score': smoothed_pose.get('pose_score', pose_data.get('pose_score', 1.0)),
                'feedback_plan': feedback_plan
            }

            # IMPORTANT: show the frame that has landmarks drawn
            base_frame = pose_data['frame'].copy()
            display_frame = feedback_manager.give_enhanced_feedback(base_frame, display_data)

            # Debug overlay
            cv2.putText(display_frame, f"Frame: {frame_data['frame_id']}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
            cv2.putText(display_frame, f"Score: {error_data['overall_score']:.2f}",
                        (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)

            cv2.imshow("Squat Form Monitor", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                state_detector.rep_count = 0
                analyzer.rep_count = 0
                print("Rep count reset")
            elif key == ord('c'):
                if not calibrating:
                    print("Starting calibration - perform a few squats...")
                    calibration_poses = []
                    calibrating = True
                else:
                    print("Calibration complete")
                    error_detector.calibrate_user(calibration_poses)
                    calibrating = False
            elif key == ord('s'):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"session_{timestamp}.json"
                save_session_data(state_detector, error_detector, filename)
                print(f"Session saved to {filename}")

            if calibrating and len(calibration_poses) < 30:
                calibration_poses.append(smoothed_pose)

        except KeyboardInterrupt:
            print("\n[Info] Stopping...")
            break
        except Exception as e:
            print(f"[Error] {e}")
            import traceback
            traceback.print_exc()
            continue

    print("[Info] Cleaning up...")
    cam.stop()
    pose_estimator.close()
    cv2.destroyAllWindows()
    print("[Info] Application closed")

def save_session_data(state_detector, error_detector, filename):
    import json, time
    session_data = {
        'timestamp': time.time(),
        'total_reps': state_detector.rep_count,
        'rep_details': state_detector.rep_timestamps,
        'phase_transitions': state_detector.phase_timestamps,
        'duration': time.time() - state_detector.phase_timestamps[0]['timestamp']
                    if state_detector.phase_timestamps else 0
    }
    with open(filename, 'w') as f:
        json.dump(session_data, f, indent=2)

if __name__ == "__main__":
    main()
