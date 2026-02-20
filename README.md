**Aircraft Predictive Maintenance System**

A deep learning–based predictive maintenance system built using NASA’s CMAPSS dataset.
The project trains an LSTM model on multivariate time-series engine sensor data to predict failure risk and provides an interactive dashboard for real-time monitoring.

**Overview:**
Aircraft engines degrade progressively over operational cycles. Predicting potential failures in advance enables proactive maintenance, reduces downtime, and improves safety.

This project implements:

1\. Time-series preprocessing of CMAPSS FD001 dataset

2\. LSTM-based binary classification for failure prediction

3\. Real-time inference simulation

4\. Interactive monitoring dashboard using Dash

**Problem Formulation:**

Given historical sensor readings for each engine:
- Compute Remaining Useful Life (RUL)
- Define a binary target indicating failure within 30 cycles
- Train a model to predict failure risk based on past 50 time steps
- The task is formulated as a supervised binary classification problem.

**Model Architecture:**

- Input: 50 time steps × 21 sensor features
- LSTM (100 units, return sequences)
- Dropout (0.2)
- LSTM (50 units)
- Dropout (0.2)
- Dense (1 unit, sigmoid activation)
- Loss Function: Binary Crossentropy
- Optimizer: Adam

**Project Structure:**
```bash
Aircraft_Predictive_Maintenance/
├── CMAPSSData
│   ├── train_FD001.txt
│   └── test_FD001.txt
│
├── train_model.py        # Model training pipeline
├── dashboard.py          # Real-time monitoring dashboard
├── model.h5              # Trained LSTM model
├── requirements.txt      # Project dependencies
├── README.md
└── .gitignore
```

**Dataset:**

NASA CMAPSS (Commercial Modular Aero-Propulsion System Simulation)
Subset used:

FD001 (single operating condition, single fault mode)
The dataset contains multivariate time-series sensor readings for multiple engines across operational cycles.


**Training Pipeline:**

1\. Load CMAPSS dataset

2\. Normalize sensor features using MinMaxScaler

3\. Compute Remaining Useful Life (RUL)

4\. Generate fixed-length sequences (window size = 50)

5\. Train LSTM model

6\. Evaluate using classification report and confusion matrix

7\. Save trained model as `model.h5`


**Dashboard Features:**

1\. Failure risk gauge

2\. Risk trend visualization (last 50 updates)

3\. Identification of top 5 critical sensors

4\. System health classification (Stable / Moderate / Critical)

5\. Estimated remaining operational cycles

The dashboard simulates real-time sensor inputs and performs live inference 
using the trained model.


**Future Improvements:**

- Incorporate saved scaler for production-level inference
- Hyperparameter tuning and cross-validation
- Deploy dashboard to cloud infrastructure
- Replace simulated inputs with streaming sensor data

**Author:**
Pavan Teja

