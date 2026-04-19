import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import json
import os

os.makedirs("outputs/charts", exist_ok=True)

def plot_scores_bar_chart(scores_data):
    """Bar chart comparing all 3 player scores."""
    players     = list(scores_data.keys())
    overall     = [scores_data[p]["overall_score"]           for p in players]
    elbow       = [scores_data[p]["sub_scores"]["elbow_score"] for p in players]
    knee        = [scores_data[p]["sub_scores"]["knee_score"]  for p in players]
    hip         = [scores_data[p]["sub_scores"]["hip_score"]   for p in players]

    x     = range(len(players))
    width = 0.2

    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor("#1a1a2e")
    ax.set_facecolor("#16213e")

    bars1 = ax.bar([i - 1.5*width for i in x], overall, width, label="Overall",  color="#e94560", zorder=3)
    bars2 = ax.bar([i - 0.5*width for i in x], elbow,   width, label="Elbow",    color="#0f3460", zorder=3)
    bars3 = ax.bar([i + 0.5*width for i in x], knee,    width, label="Knee",     color="#533483", zorder=3)
    bars4 = ax.bar([i + 1.5*width for i in x], hip,     width, label="Hip",      color="#e94560", alpha=0.6, zorder=3)

    # Add value labels on bars
    for bars in [bars1, bars2, bars3, bars4]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f"{height:.0f}",
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom",
                        color="white", fontsize=8)

    ax.set_xlabel("Player Type", color="white", fontsize=12)
    ax.set_ylabel("Score (out of 100)", color="white", fontsize=12)
    ax.set_title("🏏 Cricket Performance Scores by Player Type", color="white", fontsize=15, pad=20)
    ax.set_xticks(list(x))
    ax.set_xticklabels([p.upper() for p in players], color="white", fontsize=11)
    ax.set_ylim(0, 115)
    ax.tick_params(colors="white")
    ax.yaxis.label.set_color("white")
    ax.spines[:].set_color("#444")
    ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
    ax.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=10)

    plt.tight_layout()
    path = "outputs/charts/scores_bar_chart.png"
    plt.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✅ Saved: {path}")


def plot_radar_chart(scores_data):
    """Radar chart showing all joint scores per player."""
    categories = ["L.Elbow", "R.Elbow", "L.Knee", "R.Knee", "L.Hip", "R.Hip"]
    N = len(categories)
    angles = [n / float(N) * 2 * 3.14159 for n in range(N)]
    angles += angles[:1]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5),
                             subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("#1a1a2e")
    fig.suptitle("🏏 Joint Angle Scores Radar", color="white", fontsize=15, y=1.02)

    colors = ["#e94560", "#0f9b8e", "#f5a623"]

    for idx, (player_type, color) in enumerate(zip(scores_data.keys(), colors)):
        ax = axes[idx]
        ax.set_facecolor("#16213e")

        details = scores_data[player_type]["angle_details"]
        values = [
            details["left_elbow_angle"]["score"],
            details["right_elbow_angle"]["score"],
            details["left_knee_angle"]["score"],
            details["right_knee_angle"]["score"],
            details["left_hip_angle"]["score"],
            details["right_hip_angle"]["score"],
        ]
        values += values[:1]

        ax.plot(angles, values, color=color, linewidth=2)
        ax.fill(angles, values, color=color, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, color="white", size=8)
        ax.set_ylim(0, 100)
        ax.set_yticks([25, 50, 75, 100])
        ax.set_yticklabels(["25", "50", "75", "100"], color="gray", size=7)
        ax.grid(color="gray", linestyle="--", linewidth=0.5, alpha=0.5)
        ax.spines["polar"].set_color("#444")
        ax.set_title(player_type.upper(), color=color,
                     size=12, pad=15, fontweight="bold")

    plt.tight_layout()
    path = "outputs/charts/radar_chart.png"
    plt.savefig(path, dpi=150, facecolor=fig.get_facecolor(),
                bbox_inches="tight")
    plt.close()
    print(f"  ✅ Saved: {path}")


def plot_angle_distribution(df):
    """Box plot showing angle distributions per player type."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.patch.set_facecolor("#1a1a2e")
    fig.suptitle("🏏 Joint Angle Distributions by Player Type",
                 color="white", fontsize=15)

    angle_cols = [
        "left_elbow_angle", "right_elbow_angle",
        "left_knee_angle",  "right_knee_angle",
        "left_hip_angle",   "right_hip_angle"
    ]
    titles = ["Left Elbow", "Right Elbow",
              "Left Knee",  "Right Knee",
              "Left Hip",   "Right Hip"]
    colors = ["#e94560", "#0f9b8e", "#f5a623"]

    for i, (col, title) in enumerate(zip(angle_cols, titles)):
        ax = axes[i // 3][i % 3]
        ax.set_facecolor("#16213e")

        data_to_plot = []
        labels = []

        for player_type, color in zip(["batting", "bowling", "fielding"], colors):
            player_data = df[df["player_type"] == player_type][col].dropna()
            if not player_data.empty:
                data_to_plot.append(player_data.values)
                labels.append(player_type.upper())

        bp = ax.boxplot(data_to_plot, labels=labels,
                        patch_artist=True, notch=False)

        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        for element in ["whiskers", "caps", "medians"]:
            for item in bp[element]:
                item.set_color("white")
        for flier in bp["fliers"]:
            flier.set(marker="o", color="white", alpha=0.5)

        ax.set_title(title, color="white", fontsize=11)
        ax.tick_params(colors="white")
        ax.set_ylabel("Angle (°)", color="white")
        ax.spines[:].set_color("#444")
        ax.grid(axis="y", linestyle="--", alpha=0.3)

    plt.tight_layout()
    path = "outputs/charts/angle_distribution.png"
    plt.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  ✅ Saved: {path}")


def generate_all_charts():
    print("=" * 50)
    print("   📊 Cricket Performance Visualizer")
    print("=" * 50)

    # Load scores
    scores_path = "outputs/scores.json"
    csv_path    = "outputs/pose_data.csv"

    if not os.path.exists(scores_path):
        print("❌ scores.json not found! Run scoring_engine.py first.")
        return
    if not os.path.exists(csv_path):
        print("❌ pose_data.csv not found! Run pose_detector.py first.")
        return

    with open(scores_path) as f:
        scores_data = json.load(f)

    df = pd.read_csv(csv_path)

    print("\n📈 Generating charts...")
    plot_scores_bar_chart(scores_data)
    plot_radar_chart(scores_data)
    plot_angle_distribution(df)

    print("\n" + "=" * 50)
    print("✅ All charts saved → outputs/charts/")
    print("=" * 50)


if __name__ == "__main__":
    generate_all_charts()