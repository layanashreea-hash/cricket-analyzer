# AI-Based Cricket Performance Analyzer — Architecture

## System Flow
Player Video Input
  → Frame Extraction (OpenCV)
  → Pose Detection (MediaPipe)
  → Joint Angle Computation
  → Technique Comparison (Reference Dataset)
  → Performance Scoring Engine
  → Feedback Generator
  → Streamlit Dashboard

## Folder Structure
- src/     → Python source code
- data/    → Input videos and reference datasets
- outputs/ → CSVs, annotated frames, PDF reports
- docs/    → Documentation

## Tech Stack
| Component         | Tool              |
|-------------------|-------------------|
| Video Processing  | OpenCV            |
| Pose Estimation   | MediaPipe         |
| ML / Scoring      | Scikit-learn      |
| Dashboard         | Streamlit         |
| Visualization     | Matplotlib/Plotly |
| Reports           | ReportLab         |