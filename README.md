\# 🧍 Human Pose Estimation System



\## 🎯 Project Overview



This project is a \*\*multi-mode Human Pose Estimation System\*\* that integrates \*\*Computer Vision, Machine Learning, and Deep Learning\*\* to analyze human body movements in real time.



It supports three major functionalities:



\* 🧘 \*\*Yoga Pose Detection\*\*

&#x20; Classifies yoga poses using trained models from images or live video.



\* 🏋️ \*\*Fitness Exercise Recognition\*\*

&#x20; Detects and identifies different workout postures.



\* 🧍 \*\*Posture Correction\*\*

&#x20; Evaluates body alignment and provides correctness feedback.



\---



\## 🛠 Technologies Used



\* Python

\* OpenCV

\* MediaPipe

\* TensorFlow / Keras

\* Scikit-learn

\* NumPy



\---



\## 🧠 Key Features



\* Real-time human pose detection

\* Multi-person keypoint tracking

\* Angle-based posture evaluation

\* Machine learning + deep learning models

\* Low-light enhancement using Zero-DCE



\---



\## 📂 Project Structure



```

Human-Pose-Estimation/

│

├── datasets/

│   ├── fitness\_poses/

│   ├── yoga\_poses/

│   └── posture\_correction/

│

├── mediapipe\_utils/

│   ├── pose\_detection.py

│   ├── angle\_calculation.py

│   └── posture\_correction.py

│

├── enhancement/

│   ├── zero\_dce\_model.py

│   └── enhance\_image.py

│

├── models/

│   ├── train\_fitness\_model.py

│   ├── train\_yoga\_model.py

│   ├── fitness\_model.pkl

│   ├── yoga\_model.h5

│

├── main.py

├── visualize\_results.py

├── requirements.txt

└── README.md

```



\---



\## ▶️ How to Run



```bash

python -m venv venv

venv\\Scripts\\activate

pip install -r requirements.txt

python main.py

```



\---



\## 📊 Applications



\* Fitness tracking systems

\* Yoga training assistants

\* Healthcare posture monitoring

\* Sports analytics



\---





\## 🚀 Future Improvements



\* Mobile app integration

\* Real-time feedback UI

\* Deep learning model optimization



\---



\## 👨‍💻 Author



Chaitra M Soodi



