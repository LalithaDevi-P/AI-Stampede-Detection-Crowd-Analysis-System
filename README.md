# Stampede AI Command Center 🚨

An advanced, real-time computer vision and machine learning system designed to detect crowd crushes, dangerous bottlenecks, and fall events before they escalate into fatal stampedes. 

Unlike traditional security systems that merely count people, this AI extracts physical forces acting within a crowd—such as momentum, turbulence, and surge rates—to provide early-warning alerts for human safety.

## 🌟 Key Features

* **Physics-Based Crowd Dynamics:** Extracts 13 distinct physical metrics via Dense and Sparse Optical Flow (e.g., Severe Surge Rates, Multi-directional Turbulence, Opposing Flow).
* **Context-Aware Fall Detection:** Utilizes YOLOv8-Pose to monitor skeletal keypoints, detecting if a person has collapsed even when partially obscured by obstacles.
* **Smart Guardrails:** Implements logic filters to differentiate between a peacefully dense crowd (high occupancy, low movement) and an active threat (high occupancy + severe surge), drastically reducing false alarms.
* **Real-Time Command Dashboard:** A WebSocket-powered UI that streams processed video at 30 FPS alongside live JSON telemetry and instant emergency alerts.

## 🛠️ Technology Stack

* **Computer Vision:** YOLOv8 (`yolov8s-pose.pt`), OpenCV
* **Machine Learning:** Scikit-Learn (Support Vector Machine), NumPy, Pandas, Joblib
* **Backend API & Streaming:** FastAPI, Uvicorn, WebSockets (`asyncio`)
* **Frontend Dashboard:** HTML5, CSS3, Vanilla JavaScript

## 📊 Model Performance
The core SVM classification model was trained on diverse real-world footage (urban transit hubs, religious processions, etc.) and achieved the following metrics on the testing subset:
* **Overall Accuracy:** 93%
* **High-Risk Recall:** 96% *(Prioritized to ensure actual threats are rarely missed)*
* **High-Risk Precision:** 88% *(Minor AI over-caution is filtered by backend physics guardrails)*

---

## 🚀 Installation & Setup

**1. Clone the repository**
```bash
git clone [https://github.com/LalithaDevi-P/AI-Stampede-Detection-Crowd-Analysis-System.git](https://github.com/LalithaDevi-P/AI-Stampede-Detection-Crowd-Analysis-System.git)
cd AI-Stampede-Detection-Crowd-Analysis-System
2. Create a Virtual Environment

Bash
python -m venv venv
3. Activate the Environment

On Windows: venv\Scripts\activate

On Mac/Linux: source venv/bin/activate

4. Install Dependencies

Bash
pip install -r requirements.txt
📁 Dataset & Copyright Notice
Due to copyright restrictions and GitHub file size limitations, the raw video .mp4 dataset (sourced from public YouTube footage) is not included in this repository.

To recreate the training data under Fair Use for academic research:

Refer to data_sources.txt (or similar file) for a list of original YouTube URLs and the specific timestamps used to extract the crowd states.

Place your test videos inside a local dataset_raw/ directory.

The pre-trained production models (production_svm_model.pkl, production_scaler.pkl, etc.) are included in the models/ directory so the system can be run immediately without retraining.

💻 Usage
Running the Command Center (Live Inference)
To start the FastAPI server and open the real-time monitoring dashboard:

Bash
python run_server.py
(Navigate to http://localhost:8000 in your web browser to view the Command Center).

Re-training the Model (Optional)
If you have gathered your own video dataset and extracted the CSV features, you can re-train the SVM model by running:

Bash
python train_optimized_svm.py
📜 License
This project is developed for academic and research purposes to enhance public safety engineering.


***

### Your Final Quick Steps:
1. Save this into your `README.md`.
2. Open your VS Code terminal.
3. Run `git add README.md`
4. Run `git commit -m "Added comprehensive README with project details and dataset notice"`
5. Run `git push`
