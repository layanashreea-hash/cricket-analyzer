import cv2
import mediapipe as mp
import os
import csv
import numpy as np

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

def calculate_angle(a, b, c):
    """
    Calculate angle between 3 points.
    a = first point, b = middle point (joint), c = end point
    Returns angle in degrees.
    """
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
              np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle

    return round(angle, 2)


def detect_pose_on_frame(image_path, output_path, csv_writer, frame_id, player_type):
    """
    Detect pose on a single frame and save annotated image + keypoint data.
    """
    image = cv2.imread(image_path)
    if image is None:
        return False

    # Convert BGR to RGB for MediaPipe
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    with mp_pose.Pose(
        static_image_mode=True,
        model_complexity=2,
        min_detection_confidence=0.5
    ) as pose:

        results = pose.process(image_rgb)

        if results.pose_landmarks:
            # Draw skeleton on image
            mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
            )

            # Extract key landmarks
            landmarks = results.pose_landmarks.landmark

            # Get coordinates for key joints
            left_shoulder  = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                               landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                               landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
            left_elbow     = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                               landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
            right_elbow    = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                               landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
            left_wrist     = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                               landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]
            right_wrist    = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                               landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]
            left_hip       = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                               landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
            right_hip      = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                               landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
            left_knee      = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
                               landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
            right_knee     = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,
                               landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
            left_ankle     = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                               landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]
            right_ankle    = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                               landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]

            # Calculate joint angles
            left_elbow_angle  = calculate_angle(left_shoulder,  left_elbow,  left_wrist)
            right_elbow_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)
            left_knee_angle   = calculate_angle(left_hip,       left_knee,   left_ankle)
            right_knee_angle  = calculate_angle(right_hip,      right_knee,  right_ankle)
            left_hip_angle    = calculate_angle(left_shoulder,  left_hip,    left_knee)
            right_hip_angle   = calculate_angle(right_shoulder, right_hip,   right_knee)

            # Draw angles on image
            h, w, _ = image.shape
            def to_pixel(point):
                return (int(point[0] * w), int(point[1] * h))

            cv2.putText(image, str(left_elbow_angle),
                        to_pixel(left_elbow),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            cv2.putText(image, str(right_elbow_angle),
                        to_pixel(right_elbow),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)
            cv2.putText(image, str(left_knee_angle),
                        to_pixel(left_knee),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            cv2.putText(image, str(right_knee_angle),
                        to_pixel(right_knee),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

            # Add player type label
            cv2.putText(image, f"Player: {player_type.upper()}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # Save annotated image
            cv2.imwrite(output_path, image)

            # Write to CSV
            csv_writer.writerow([
                frame_id, player_type,
                left_elbow_angle, right_elbow_angle,
                left_knee_angle,  right_knee_angle,
                left_hip_angle,   right_hip_angle
            ])

            return True

    return False


def process_all_players():
    """
    Run pose detection on all 3 player types.
    """
    players = [
        {
            "type": "batting",
            "input_folder":  "outputs/frames/batting",
            "output_folder": "outputs/poses/batting"
        },
        {
            "type": "bowling",
            "input_folder":  "outputs/frames/bowling",
            "output_folder": "outputs/poses/bowling"
        },
        {
            "type": "fielding",
            "input_folder":  "outputs/frames/fielding",
            "output_folder": "outputs/poses/fielding"
        }
    ]

    # Create CSV file to store all angle data
    csv_path = "outputs/pose_data.csv"
    os.makedirs("outputs", exist_ok=True)

    with open(csv_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)

        # Write header
        writer.writerow([
            "frame_id", "player_type",
            "left_elbow_angle", "right_elbow_angle",
            "left_knee_angle",  "right_knee_angle",
            "left_hip_angle",   "right_hip_angle"
        ])

        print("=" * 55)
        print("   🏏 Cricket Pose Detector")
        print("=" * 55)

        total_detected = 0
        total_frames   = 0

        for player in players:
            os.makedirs(player["output_folder"], exist_ok=True)

            input_folder  = player["input_folder"]
            output_folder = player["output_folder"]
            player_type   = player["type"]

            # Get all frame images
            frames = sorted([
                f for f in os.listdir(input_folder)
                if f.endswith(".jpg")
            ])

            print(f"\n🎯 Processing {player_type.upper()} ({len(frames)} frames)...")

            detected = 0
            for i, frame_file in enumerate(frames):
                input_path  = os.path.join(input_folder,  frame_file)
                output_path = os.path.join(output_folder, frame_file)
                frame_id    = f"{player_type}_{i:04d}"

                success = detect_pose_on_frame(
                    input_path, output_path,
                    writer, frame_id, player_type
                )

                if success:
                    detected += 1

                # Show progress every 10 frames
                if (i + 1) % 10 == 0:
                    print(f"   ⏳ Processed {i + 1}/{len(frames)} frames...")

            detection_rate = (detected / len(frames) * 100) if frames else 0
            print(f"   ✅ Detected poses in {detected}/{len(frames)} frames ({detection_rate:.1f}%)")

            total_detected += detected
            total_frames   += len(frames)

    overall_rate = (total_detected / total_frames * 100) if total_frames else 0
    print("\n" + "=" * 55)
    print(f"✅ Pose detection complete!")
    print(f"📊 Overall detection rate: {total_detected}/{total_frames} ({overall_rate:.1f}%)")
    print(f"💾 Angle data saved → outputs/pose_data.csv")
    print(f"🖼️  Annotated frames  → outputs/poses/")
    print("=" * 55)


if __name__ == "__main__":
    process_all_players()