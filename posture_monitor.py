import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions
import numpy as np
import math
import time
import threading
import random
import pyttsx3
import os

# Thresholds (fraction of baseline value that counts as deviation)
SLOUCH_THRESHOLD = 0.15        # 15% drop in head-shoulder ratio
FORWARD_LEAN_THRESHOLD = 0.12  # 12% increase in apparent shoulder width
SHOULDER_DIFF_THRESHOLD = 0.03 # absolute normalized y-difference
HEAD_TILT_THRESHOLD = 8        # degrees

ROAST_COOLDOWN = 8.0  # seconds between roasts (longer so they can finish speaking)
CALIBRATION_FRAMES = 30

ROASTS_SLOUCH = [
    "Oh look, the human shrimp is back. Sit up, you absolute walnut.",
    "You call that sitting? My grandma has better posture and she's been dead for ten years.",
    "Congratulations, you now have the spinal alignment of a wet noodle.",
    "Are you trying to become a hunchback? Because you're speedrunning it right now.",
    "Sit up straight you gremlin. I can't believe I have to babysit a grown adult.",
    "Your spine called. It wants a divorce.",
    "You're slouching so hard your ancestors are embarrassed.",
    "Even my code has a straighter backbone than you right now.",
    "You look like a melting candle. Fix your posture, you donkey.",
    "If bad posture was a sport, you'd finally be good at something.",
    "I can SEE you. Don't even think about it.",
]

ROASTS_FORWARD = [
    "Back up! You're so close to the screen you're about to merge with it.",
    "Are you trying to eat the monitor? Lean back, you absolute goon.",
    "You're leaning in like the screen owes you money. Sit back.",
    "One more inch forward and you'll be inside the computer, you nerd.",
    "You look like a turtle trying to escape its shell. Lean back.",
]

ROASTS_SHOULDERS = [
    "Your shoulders are more uneven than your life choices. Fix them.",
    "One shoulder's in Tuesday, the other's in Thursday. Level out, you mess.",
    "You look like a broken action figure. Straighten those shoulders.",
    "Are you carrying an invisible bag on one shoulder? Drop it, weirdo.",
]

ROASTS_TILT = [
    "Your head is tilting like a confused dog. You're not cute enough to pull that off.",
    "Straighten your head, you're not a portrait hanging crooked on a wall.",
    "Is there something fascinating on the ceiling, or are you just broken?",
    "Your head tilt makes you look like a glitched NPC. Reset yourself.",
]

ALL_ROASTS = {
    "Slouching": ROASTS_SLOUCH,
    "Forward lean": ROASTS_FORWARD,
    "Uneven shoulders": ROASTS_SHOULDERS,
    "Head tilt": ROASTS_TILT,
}

# Track recently used roasts to avoid repeats
_recent_roasts = []

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pose_landmarker_lite.task")

POSE_CONNECTIONS = [
    (c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS
]


def get_landmark(landmarks, idx, w, h):
    lm = landmarks[idx]
    return np.array([lm.x * w, lm.y * h])


def compute_metrics(landmarks, w, h):
    nose = get_landmark(landmarks, 0, w, h)
    l_ear = get_landmark(landmarks, 7, w, h)
    r_ear = get_landmark(landmarks, 8, w, h)
    l_shoulder = get_landmark(landmarks, 11, w, h)
    r_shoulder = get_landmark(landmarks, 12, w, h)
    l_hip = get_landmark(landmarks, 23, w, h)
    r_hip = get_landmark(landmarks, 24, w, h)

    shoulder_mid = (l_shoulder + r_shoulder) / 2
    hip_mid = (l_hip + r_hip) / 2

    nose_shoulder_dist = abs(nose[1] - shoulder_mid[1])
    shoulder_hip_dist = abs(shoulder_mid[1] - hip_mid[1])
    head_shoulder_ratio = nose_shoulder_dist / max(shoulder_hip_dist, 1)

    shoulder_width = np.linalg.norm(l_shoulder - r_shoulder)
    norm_shoulder_width = shoulder_width / max(shoulder_hip_dist, 1)

    shoulder_y_diff = abs(l_shoulder[1] - r_shoulder[1]) / max(shoulder_hip_dist, 1)

    ear_delta = r_ear - l_ear
    head_tilt_angle = abs(math.degrees(math.atan2(ear_delta[1], ear_delta[0])))

    return {
        "head_shoulder_ratio": head_shoulder_ratio,
        "norm_shoulder_width": norm_shoulder_width,
        "shoulder_y_diff": shoulder_y_diff,
        "head_tilt_angle": head_tilt_angle,
    }


def check_posture(current, baseline):
    issues = []

    ratio_drop = (baseline["head_shoulder_ratio"] - current["head_shoulder_ratio"]) / max(baseline["head_shoulder_ratio"], 0.01)
    if ratio_drop > SLOUCH_THRESHOLD:
        issues.append("Slouching")

    width_increase = (current["norm_shoulder_width"] - baseline["norm_shoulder_width"]) / max(baseline["norm_shoulder_width"], 0.01)
    if width_increase > FORWARD_LEAN_THRESHOLD:
        issues.append("Forward lean")

    shoulder_diff_change = current["shoulder_y_diff"] - baseline["shoulder_y_diff"]
    if shoulder_diff_change > SHOULDER_DIFF_THRESHOLD:
        issues.append("Uneven shoulders")

    tilt_change = abs(current["head_tilt_angle"] - baseline["head_tilt_angle"])
    if tilt_change > HEAD_TILT_THRESHOLD:
        issues.append("Head tilt")

    return issues


def roast_async(issues):
    def _speak():
        global _recent_roasts
        # Pick a roast matching the first detected issue
        issue = issues[0]
        pool = ALL_ROASTS.get(issue, ROASTS_SLOUCH)
        # Avoid recent roasts
        available = [r for r in pool if r not in _recent_roasts]
        if not available:
            _recent_roasts.clear()
            available = pool
        roast = random.choice(available)
        _recent_roasts.append(roast)
        if len(_recent_roasts) > 10:
            _recent_roasts.pop(0)

        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 170)
            voices = engine.getProperty("voices")
            # Try to pick a male voice for more authoritative roasting
            for v in voices:
                if "male" in v.name.lower() or "david" in v.name.lower() or "mark" in v.name.lower():
                    engine.setProperty("voice", v.id)
                    break
            engine.say(roast)
            engine.runAndWait()
            engine.stop()
        except Exception as e:
            print(f"TTS error: {e}")

    threading.Thread(target=_speak, daemon=True).start()


def draw_text(frame, text, pos, color, scale=0.7, thickness=2):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)


def draw_landmarks(frame, landmarks, w, h):
    for lm in landmarks:
        x, y = int(lm.x * w), int(lm.y * h)
        cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)
    for start, end in POSE_CONNECTIONS:
        x1, y1 = int(landmarks[start].x * w), int(landmarks[start].y * h)
        x2, y2 = int(landmarks[end].x * w), int(landmarks[end].y * h)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found at {MODEL_PATH}")
        print("Download it from: https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
        return

    # Find available cameras
    print("Scanning for cameras...")
    available = []
    for i in range(5):
        test_cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if test_cap.isOpened():
            ret, frame = test_cap.read()
            if ret and frame is not None:
                name = test_cap.getBackendName()
                available.append((i, f"{frame.shape[1]}x{frame.shape[0]}"))
                print(f"  Camera {i}: {frame.shape[1]}x{frame.shape[0]} ({name})")
            test_cap.release()

    if not available:
        print("Error: No cameras found.")
        return

    # Use the highest index (usually external camera) if multiple found
    cam_index = available[-1][0] if len(available) > 1 else available[0][0]
    print(f"Using camera {cam_index}")

    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        print("Error: Cannot open webcam.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    ret, test_frame = cap.read()
    if not ret or test_frame is None:
        print("Error: Webcam opened but not producing frames.")
        cap.release()
        return
    print(f"Webcam active: {test_frame.shape[1]}x{test_frame.shape[0]}")

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)

    baseline = None
    calibration_samples = []
    calibrating = False
    last_roast_time = 0
    frame_ts = 0

    print("Posture Monitor started.")
    print("  Press C to calibrate (sit up straight first!)")
    print("  Press Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        frame_ts += 33  # ~30fps in milliseconds
        results = landmarker.detect_for_video(mp_image, frame_ts)

        status_color = (200, 200, 200)
        status_text = "Press C to calibrate"

        has_pose = results.pose_landmarks and len(results.pose_landmarks) > 0
        if not has_pose and calibrating:
            status_text = "No body detected - make sure you're visible"
            status_color = (0, 165, 255)
        if has_pose:
            landmarks = results.pose_landmarks[0]
            draw_landmarks(frame, landmarks, w, h)

            if calibrating:
                metrics = compute_metrics(landmarks, w, h)
                calibration_samples.append(metrics)
                count = len(calibration_samples)
                status_text = f"Calibrating... {count}/{CALIBRATION_FRAMES}"
                status_color = (0, 255, 255)

                if count >= CALIBRATION_FRAMES:
                    baseline = {}
                    for key in calibration_samples[0]:
                        baseline[key] = np.mean([s[key] for s in calibration_samples])
                    calibrating = False
                    calibration_samples = []
                    print(f"Calibration complete: {baseline}")

            elif baseline is not None:
                current = compute_metrics(landmarks, w, h)
                issues = check_posture(current, baseline)

                if issues:
                    status_text = "BAD: " + ", ".join(issues)
                    status_color = (0, 0, 255)

                    now = time.time()
                    if now - last_roast_time > ROAST_COOLDOWN:
                        roast_async(issues)
                        last_roast_time = now
                else:
                    status_text = "Good posture"
                    status_color = (0, 255, 0)
        else:
            if baseline is not None:
                status_text = "No pose detected"
                status_color = (0, 165, 255)

        cv2.rectangle(frame, (0, 0), (w, 40), (30, 30, 30), -1)
        draw_text(frame, status_text, (10, 28), status_color)

        cv2.rectangle(frame, (0, h - 30), (w, h), (30, 30, 30), -1)
        draw_text(frame, "C: Calibrate | Q: Quit", (10, h - 8), (180, 180, 180), scale=0.5, thickness=1)

        cv2.imshow("Posture Monitor", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            calibrating = True
            calibration_samples = []
            baseline = None
            print("Calibrating... sit up straight!")

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()


if __name__ == "__main__":
    main()
