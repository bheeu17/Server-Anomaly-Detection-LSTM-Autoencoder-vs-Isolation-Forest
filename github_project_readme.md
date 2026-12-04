# Server Anomaly Detection: LSTM Autoencoder vs. Isolation Forest

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://www.tensorflow.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.x-yellow.svg)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-SMD%20(OmniAnomaly)-green.svg)](https://github.com/NetManAIOps/OmniAnomaly)

An unsupervised multivariate time-series anomaly detection study comparing deep temporal sequence reconstruction (**LSTM Autoencoder**) against a traditional tree-based isolation baseline (**Isolation Forest**) across 28 server machines.

*Developed by **Parmeshwar Singh**, School of Data Science, IISER Thiruvananthapuram.*

---

## 📌 Table of Contents
- [Overview & Motivation](#-overview--motivation)
- [Dataset](#-dataset)
- [Methodology & Pipeline](#-methodology--pipeline)
- [Model Architectures](#-model-architectures)
- [Experimental Setup](#-experimental-setup)
- [Results & Model Comparison](#-results--model-comparison)
- [Future Work](#-future-work)
- [Team & Contributions](#-team--contributions)
- [References](#-references)

---

## 🔍 Overview & Motivation

In modern server environments, system health is monitored via multivariate time-series data collected simultaneously across dozens of metrics. Abnormal server behavior often manifests as subtle changes in the **relationships between multiple features over time** rather than simple threshold violations on a single metric.

* **Research Question:** *Can an LSTM Autoencoder effectively detect anomalous server behavior by learning normal temporal dependencies, and how does its performance compare with Isolation Forest?*
* **Core Approach:** Train models strictly on normal operating data (unsupervised) and flag anomalies using a **99th-percentile threshold** derived from validation error/anomaly scores.

---

## 📊 Dataset

We utilize the **Server Machine Dataset (SMD)** introduced by Su et al. (2019) in the *OmniAnomaly* benchmark:
* **Scope:** 28 individual server machines (`machine-1-1` through `machine-3-11`).
* **Dimensionality:** 38 anonymized system metrics per machine recorded as multivariate time-series.
* **Splits:** Separate training sets (normal behavior) and labeled test sets for quantitative evaluation.
* **Source:** [NetManAIOps/OmniAnomaly](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset)

---

## ⚙️ Methodology & Pipeline

Each of the 28 machines is processed and modeled independently using the following pipeline:

1. **Preprocessing:** Remove constant (zero-variance) features per machine.
2. **Chronological Split:** Divide training data chronologically into **80% training** and **20% validation**.
3. **Window Generation:** Segment multivariate sequences into overlapping sliding windows of size `10`.
4. **Model Training:** Fit both the LSTM Autoencoder and Isolation Forest on the normal training partition.
5. **Thresholding:** Compute reconstruction error (MSE) / anomaly scores on the validation set and set the anomaly detection threshold at the **99th percentile**.
6. **Evaluation:** Evaluate test predictions against ground-truth labels using **Accuracy, Precision, Recall, F1-score, ROC-AUC, and PR-AUC**.

---

## 🧠 Model Architectures

### 1. LSTM Autoencoder (Temporal Reconstruction)
Designed to compress normal temporal windows into a latent representation and reconstruct them; high Mean Squared Error (MSE) indicates anomalous behavior.
* **Input:** `(WINDOW_SIZE = 10, n_features)`
* **Encoder:** `LSTM(32, activation="tanh")`
* **Bottleneck:** `RepeatVector(10)`
* **Decoder:** `LSTM(32, activation="tanh", return_sequences=True)`
* **Output:** `TimeDistributed(Dense(n_features))`

### 2. Isolation Forest (Point/Window Isolation Baseline)
An ensemble tree-based method that isolates anomalies by randomly partitioning feature space.
* **Configuration:** `n_estimators=100`, `contamination="auto"`, `random_state=42`

---

## 🛠️ Experimental Setup

* **Environment:** Google Colab
* **Libraries:** TensorFlow / Keras, Scikit-learn, NumPy, Pandas, Matplotlib
* **LSTM Training Hyperparameters:**
  * **Optimizer:** Adam
  * **Loss Function:** Mean Squared Error (MSE)
  * **Batch Size:** 128
  * **Max Epochs:** 30 (with Early Stopping, `patience=5`)

---

## 📈 Results & Model Comparison

### Average Performance Across All 28 Machines

| Metric | LSTM Autoencoder | Isolation Forest | Winner |
| :--- | :---: | :---: | :---: |
| **Accuracy** | 0.8599 | **0.8782** | Isolation Forest |
| **Precision** | **0.3505** | 0.2664 | LSTM Autoencoder |
| **Recall** | **0.5239** | 0.3601 | LSTM Autoencoder |
| **F1-Score** | **0.2522** | 0.2073 | LSTM Autoencoder |
| **ROC-AUC** | **0.8364** | 0.7706 | LSTM Autoencoder |
| **PR-AUC** | **0.4352** | 0.2760 | LSTM Autoencoder |

### Case Study: `machine-1-1` (LSTM Autoencoder)
* **Threshold (99th percentile MSE):** `0.000905`
* **Accuracy:** `0.9110` | **Precision:** `0.5301` | **Recall:** `0.5197` | **F1-Score:** `0.5248`
* **ROC-AUC:** `0.9123` | **PR-AUC:** `0.5773`

### Key Takeaways
* **Superior Overall Discrimination:** The LSTM Autoencoder outperformed Isolation Forest in **5 out of 6 evaluation metrics**, achieving notably higher ROC-AUC (`0.8364` vs `0.7706`) and PR-AUC (`0.4352` vs `0.2760`).
* **Machine-to-Machine Variance:** Detection performance varied substantially across individual machines (e.g., LSTM Autoencoder reached an F1-score of `~0.71` on `machine-2-7`, whereas Isolation Forest excelled on `machine-2-8`), reflecting diverse underlying anomaly dynamics across servers.

---

## 🚀 Future Work

* **Adaptive Thresholding:** Replace the static 99th-percentile cutoff with dynamic thresholding methods (e.g., POT / EVT) to reduce false positives.
* **Architectural Scaling:** Experiment with deeper stacked LSTMs, bidirectional layers, or hybrid adversarial autoencoders (e.g., USAD).
* **Feature Attribution:** Analyze feature-wise reconstruction errors to pinpoint root-cause metrics during server incidents.
* **Real-Time Inference:** Adapt the sliding-window pipeline for low-latency streaming telemetry.

---

## 👥 Team & Contributions

* **Nikhil Verma:** Dataset collection and exploration, data cleaning and feature selection, train/val/test splitting, and time-series window generation.
* **Rachit Srivastava:** LSTM Autoencoder architecture design and implementation, model training and hyperparameter tuning, reconstruction error calculation, and thresholding.
* **Parmeshwar Singh:** Isolation Forest baseline implementation, evaluation metric computation, model benchmarking, and result visualizations.
* **Joint Contributions:** Research planning, problem formulation, experimental analysis, and final documentation.

---

## 📚 References

1. F. T. Liu, K. M. Ting, and Z.-H. Zhou, *"Isolation Forest,"* in Proc. 8th IEEE International Conference on Data Mining (ICDM), 2008, pp. 413–422.
2. Y. Su, Y. Zhao, C. Niu, R. Liu, W. Sun, and D. Pei, *"Robust Anomaly Detection for Multivariate Time Series through Stochastic Recurrent Neural Network,"* in Proc. 25th ACM SIGKDD, 2019, pp. 2828–2837.
3. J. Audibert, P. Michiardi, F. Guyard, S. Marti, and M. A. Zuluaga, *"USAD: UnSupervised Anomaly Detection on Multivariate Time Series,"* in Proc. 26th ACM SIGKDD, 2020, pp. 3395–3404.
4. F. Pedregosa et al., *"Scikit-learn: Machine Learning in Python,"* Journal of Machine Learning Research, vol. 12, pp. 2825–2830, 2011.
