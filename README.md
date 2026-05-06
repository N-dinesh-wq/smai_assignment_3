# 🛣️ T5.5 — Lane-Line Detector using OpenCV and Hough Transform

## Statistical Methods in AI — Assignment 3  
IIIT Hyderabad (2025–26)

---

# 📌 Project Overview

This project implements a real-time lane-line detection system using classical Computer Vision techniques in OpenCV. The application processes dashcam video footage and detects road lane boundaries using edge detection, Region of Interest masking, Probabilistic Hough Transform, and polynomial regression-based lane averaging.

The project was developed as part of the **T5.5 — Lane-Line Detector** variant from the SMAI Assignment 3 project catalogue.

---

# 🚗 Problem Statement

Road lane detection is an important component of Advanced Driver Assistance Systems (ADAS) and autonomous driving systems. Detecting lane boundaries helps vehicles remain centered within driving lanes and improves road safety.

This project aims to build a lightweight and efficient lane detection pipeline without using deep learning models or labeled datasets.

---

# ⚙️ Features

- Real-time lane detection from uploaded video clips
- Canny Edge Detection
- Trapezoidal Region of Interest (ROI)
- Probabilistic Hough Transform
- Left/right lane separation using slope analysis
- Polynomial regression-based lane averaging
- Streamlit-based web interface
- Downloadable processed output video

---

# 🧠 Methodology

The lane detection pipeline follows these stages:

```text
Input Video
   ↓
Grayscale Conversion
   ↓
Gaussian Blur
   ↓
Canny Edge Detection
   ↓
Region of Interest Masking
   ↓
Probabilistic Hough Transform
   ↓
Slope Classification
   ↓
Polynomial Regression Averaging
   ↓
Lane Extrapolation
   ↓
Final Lane Overlay
