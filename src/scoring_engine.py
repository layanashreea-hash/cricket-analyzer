import pandas as pd
import numpy as np
import json
import os

# ============================================================
# REFERENCE ANGLES (Ideal technique for each player type)
# Based on cricket coaching standards
# ============================================================

REFERENCE_ANGLES = {
    "batting": {
        "left_elbow_angle":  120,
        "right_elbow_angle": 150,
        "left_knee_angle":   140,
        "right_knee_angle":  145,
        "left_hip_angle":    170,
        "right_hip_angle":   165
    },
    "bowling": {
        "left_elbow_angle":  170,
        "right_elbow_angle": 160,
        "left_knee_angle":   160,
        "right_knee_angle":  170,
        "left_hip_angle":    175,
        "right_hip_angle":   170
    },
    "fielding": {
        "left_elbow_angle":  90,
        "right_elbow_angle": 90,
        "left_knee_angle":   120,
        "right_knee_angle":  120,
        "left_hip_angle":    130,
        "right_hip_angle":   130
    }
}

# ============================================================
# ANGLE WEIGHTS (which joints matter most per player type)
# ============================================================

WEIGHTS = {
    "batting": {
        "left_elbow_angle":  0.20,
        "right_elbow_angle": 0.20,
        "left_knee_angle":   0.15,
        "right_knee_angle":  0.15,
        "left_hip_angle":    0.15,
        "right_hip_angle":   0.15
    },
    "bowling": {
        "left_elbow_angle":  0.25,
        "right_elbow_angle": 0.25,
        "left_knee_angle":   0.15,
        "right_knee_angle":  0.10,
        "left_hip_angle":    0.15,
        "right_hip_angle":   0.10
    },
    "fielding": {
        "left_elbow_angle":  0.15,
        "right_elbow_angle": 0.15,
        "left_knee_angle":   0.20,
        "right_knee_angle":  0.20,
        "left_hip_angle":    0.15,
        "right_hip_angle":   0.15
    }
}


def calculate_score_for_angle(actual, reference, max_deviation=45):
    """
    Score a single angle compared to reference.
    Returns a score between 0 and 100.
    """
    deviation = abs(actual - reference)
    # Perfect = 100, max deviation = 0
    score = max(0, 100 - (deviation / max_deviation) * 100)
    return round(score, 2), round(deviation, 2)


def generate_feedback(angle_name, deviation, score):
    """
    Generate human-readable feedback for a joint angle.
    """
    joint_map = {
        "left_elbow_angle":  "Left Elbow",
        "right_elbow_angle": "Right Elbow",
        "left_knee_angle":   "Left Knee",
        "right_knee_angle":  "Right Knee",
        "left_hip_angle":    "Left Hip",
        "right_hip_angle":   "Right Hip"
    }

    joint = joint_map.get(angle_name, angle_name)

    if score >= 90:
        return f"✅ {joint}: Excellent technique! ({deviation:.1f}° deviation)"
    elif score >= 75:
        return f"👍 {joint}: Good. Minor adjustment needed ({deviation:.1f}° deviation)"
    elif score >= 55:
        return f"⚠️  {joint}: Needs improvement ({deviation:.1f}° off from ideal)"
    else:
        return f"❌ {joint}: Significant correction needed ({deviation:.1f}° off from ideal)"


def score_player(player_type, player_data):
    """
    Score a single player based on their average joint angles.
    player_data = dict of average angles from CSV
    """
    reference = REFERENCE_ANGLES[player_type]
    weights   = WEIGHTS[player_type]

    angle_keys = [
        "left_elbow_angle", "right_elbow_angle",
        "left_knee_angle",  "right_knee_angle",
        "left_hip_angle",   "right_hip_angle"
    ]

    results   = {}
    feedbacks = []
    weighted_score = 0

    for angle in angle_keys:
        actual    = player_data.get(angle, 0)
        ref       = reference[angle]
        weight    = weights[angle]

        score, deviation = calculate_score_for_angle(actual, ref)
        weighted_score  += score * weight

        results[angle] = {
            "actual":    round(actual, 2),
            "reference": ref,
            "deviation": deviation,
            "score":     score
        }

        feedbacks.append(generate_feedback(angle, deviation, score))

    # Sub-scores
    elbow_score     = (results["left_elbow_angle"]["score"]  + results["right_elbow_angle"]["score"])  / 2
    knee_score      = (results["left_knee_angle"]["score"]   + results["right_knee_angle"]["score"])   / 2
    hip_score       = (results["left_hip_angle"]["score"]    + results["right_hip_angle"]["score"])    / 2
    overall_score   = round(weighted_score, 2)

    return {
        "player_type":   player_type,
        "overall_score": overall_score,
        "sub_scores": {
            "elbow_score": round(elbow_score, 2),
            "knee_score":  round(knee_score,  2),
            "hip_score":   round(hip_score,   2)
        },
        "angle_details": results,
        "feedback":      feedbacks
    }


def analyze_all_players():
    """
    Load pose_data.csv and score all 3 player types.
    """
    csv_path = "outputs/pose_data.csv"

    if not os.path.exists(csv_path):
        print("❌ pose_data.csv not found! Run pose_detector.py first.")
        return

    df = pd.read_csv(csv_path)

    print("=" * 55)
    print("   🏏 Cricket Performance Scoring Engine")
    print("=" * 55)

    all_results = {}

    for player_type in ["batting", "bowling", "fielding"]:
        player_df = df[df["player_type"] == player_type]

        if player_df.empty:
            print(f"\n⚠️  No data found for {player_type}")
            continue

        # Average angles across all frames
        avg_angles = {
            "left_elbow_angle":  player_df["left_elbow_angle"].mean(),
            "right_elbow_angle": player_df["right_elbow_angle"].mean(),
            "left_knee_angle":   player_df["left_knee_angle"].mean(),
            "right_knee_angle":  player_df["right_knee_angle"].mean(),
            "left_hip_angle":    player_df["left_hip_angle"].mean(),
            "right_hip_angle":   player_df["right_hip_angle"].mean()
        }

        result = score_player(player_type, avg_angles)
        all_results[player_type] = result

        # Print results
        print(f"\n{'='*55}")
        print(f"  🎯 Player Type : {player_type.upper()}")
        print(f"  ⭐ Overall Score: {result['overall_score']}/100")
        print(f"{'='*55}")
        print(f"  Sub-Scores:")
        print(f"    🦾 Elbow : {result['sub_scores']['elbow_score']}/100")
        print(f"    🦵 Knee  : {result['sub_scores']['knee_score']}/100")
        print(f"    🏃 Hip   : {result['sub_scores']['hip_score']}/100")
        print(f"\n  📋 Feedback:")
        for fb in result["feedback"]:
            print(f"    {fb}")

    # Save results to JSON
    os.makedirs("outputs", exist_ok=True)
    output_path = "outputs/scores.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=4)

    print(f"\n{'='*55}")
    print(f"✅ Scores saved → outputs/scores.json")
    print(f"{'='*55}")

    return all_results


if __name__ == "__main__":
    analyze_all_players()