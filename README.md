# 📊 Crowd Dynamics & Real-Time Stampede Risk Analytics Engine

A real-time computer vision and machine learning pipeline designed to monitor human crowd density, detect spatio-temporal kinetic anomalies, and predict potential stampede structural hazards before they manifest. Powered by a dual-layer approach featuring localized micro-zone tracking and a macro Support Vector Machine (SVM) predictive core.

---

## 🚀 System Architecture Overview

This platform features a split visual processing and analytics stack:

- **Macro Predictive Layer:** A trained linear/RBF Support Vector Machine that reads global spatio-temporal physics features across consecutive frame buffers to classify current structural threat levels (`SAFE`, `DENSE`, `MEDIUM`, `HIGH`).
- **Micro Spatial Alert Grid:** A real-time transparent $2 \times 4$ analytical grid array that monitors discrete zones for immediate physical threats, localizing directional conflicts and crowd surges instantly.

---

## 🧠 Core Physics Master Indices

The feature fusion engine extracts four core structural tensors frame-by-frame:

1. **Spatial Density Vector:** Measures physical occupancy per unit area, dynamically filtered using texture-desensitized edge extraction algorithms.
2. **Kinetic Velocity Mass:** Tracks high-magnitude directional motion vectors using dense optical flow extraction.
3. **Directional Turbulence Chaos:** Measures high-frequency variance in displacement to isolate crowd clashing and localized panic.
4. **Structural Combined Hazard Index:** Evaluates critical anomaly events like crowd bottlenecks or sudden mass structural drops (falls).

---

## 💻 Tech Stack

- **Backend Core:** Python 3.x, OpenCV (`cv2`)
- **Machine Learning:** Scikit-Learn (SVM), Joblib, Pandas, NumPy
- **Web Architecture:** FastAPI, Uvicorn, Asynchronous WebSockets
- **Frontend Dashboard:** HTML5 Canvas, JavaScript (Async Event Stream Processing), Tailwind CSS UI

---

## ⚙️ Setup & Execution Instructions

### 1. Environment Configuration

Clone this repository to your local computer architecture, initialize a python virtual environment, and install all production-grade dependencies:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
