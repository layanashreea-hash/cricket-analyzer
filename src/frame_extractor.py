import cv2
import mediapipe as mp
import os
import csv
import numpy as np

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180.0:
        angle = 360 - angle
    return round(angle, 2)

def process_all_players():
    players = [
        ("batting",  "outputs/frames/batting",  "outputs/poses/batting"),
        ("bowling",  "outputs/frames/bowling",  "outputs/poses/bowling"),
        ("fielding", "outputs/frames/fielding", "outputs/poses/fielding"),
    ]

    os.makedirs("outputs", exist_ok=True)
    csv_path = "outputs/pose_data.csv"

    print("=" * 50)
    print("   🏏 Cricket Pose Detector")
    print("=" * 50)

    total_detected = 0
    total_frames = 0

    with open(csv_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow([
            "frame_id", "player_type",
            "left_elbow_angle", "right_elbow_angle",
            "left_knee_angle", "right_knee_angle",
            "left_hip_angle", "right_hip_angle"
        ])

        for player_type, input_folder, output_folder in players:
            os.makedirs(output_folder, exist_ok=True)

            frames = sorted([f for f in os.listdir(input_folder) if f.endswith(".jpg")])
            print(f"\n🎯 Processing {player_type.upper()} ({len(frames)} frames)...")

            detected = 0

            with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
                for i, frame_file in enumerate(frames):
                    img_path = os.path.join(input_folder, frame_file)
                    out_path = os.path.join(output_folder, frame_file)

                    image = cv2.imread(img_path)
                    if image is None:
                        continue

                    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    results = pose.process(rgb)

                    if results.pose_landmarks:
                        lm = results.pose_landmarks.landmark

                        def get(landmark):
                            return [lm[landmark.value].x, lm[landmark.value].y]

                        l_shoulder  = get(mp_pose.PoseLandmark.LEFT_SHOULDER)
                        r_shoulder  = get(mp_pose.PoseLandmark.RIGHT_SHOULDER)
                        l_elbow     = get(mp_pose.PoseLandmark.LEFT_ELBOW)
                        r_elbow     = get(mp_pose.PoseLandmark.RIGHT_ELBOW)
                        l_wrist     = get(mp_pose.PoseLandmark.LEFT_WRIST)
                        r_wrist     = get(mp_pose.PoseLandmark.RIGHT_WRIST)
                        l_hip       = get(mp_pose.PoseLandmark.LEFT_HIP)
                        r_hip       = get(mp_pose.PoseLandmark.RIGHT_HIP)
                        l_knee      = get(mp_pose.PoseLandmark.LEFT_KNEE)
                        r_knee      = get(mp_pose.PoseLandmark.RIGHT_KNEE)
                        l_ankle     = get(mp_pose.PoseLandmark.LEFT_ANKLE)
                        r_ankle     = get(mp_pose.PoseLandmark.RIGHT_ANKLE)

                        l_elbow_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
                        r_elbow_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)
                        l_knee_angle  = calculate_angle(l_hip,      l_knee,  l_ankle)
                        r_knee_angle  = calculate_angle(r_hip,      r_knee,  r_ankle)
                        l_hip_angle   = calculate_angle(l_shoulder, l_hip,   l_knee)
                        r_hip_angle   = calculate_angle(r_shoulder, r_hip,   r_knee)

                        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

                        cv2.putText(image, player_type.upper(), (10, 30),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                        cv2.imwrite(out_path, image)

                        writer.writerow([
                            f"{player_type}_{i:04d}", player_type,
                            l_elbow_angle, r_elbow_angle,
                            l_knee_angle,  r_knee_angle,
                            l_hip_angle,   r_hip_angle
                        ])

                        detected += 1

                    if (i + 1) % 10 == 0:
                        print(f"   ⏳ {i+1}/{len(frames)} frames...")

            rate = (detected/len(frames)*100) if frames else 0
            print(f"   ✅ Detected: {detected}/{len(frames)} ({rate:.1f}%)")
            total_detected += detected
            total_frames += len(frames)

    overall = (total_detected/total_frames*100) if total_frames else 0
    print("\n" + "=" * 50)
    print(f"✅ Done! Detection rate: {total_detected}/{total_frames} ({overall:.1f}%)")
    print(f"💾 Data saved → outputs/pose_data.csv")
    print(f"🖼️  Poses saved → outputs/poses/")
    print("=" * 50)

if __name__ == "__main__":
    process_all_players()