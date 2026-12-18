# anomaly_detection_svm_if_ship_engine

## Detecting Anomalous Activity in Ship Engines Using Machine Learning

### Aim:
To prevent costly breakdowns at sea, this project applies automated anomaly detection to maritime predictive maintenance. By continuously analyzing engine sensor metrics like temperature, pressure, and RPM, the system identifies early warning signs of mechanical failure before critical damage occurs.

### Overview

Two unsupervised machine learning models—One-Class Support Vector Machine (One-Class SVM) and Isolation Forest—were trained to establish a baseline of normal engine behavior and flag operational outliers, comparing their sensitivity and effectiveness in detecting mechanical anomalies against a traditional statistical benchmark.

### Data Source:  
- Devabrat, M., 2022. Predictive Maintenance on Ship's Main Engine using AI. https://dx.doi.org/10.21227/g3za-v415.


### Project Objectives

- **Explore & Audit:** Assess sensor data quality, feature distributions, missing values, duplicates, and extreme outliers.
- **Preprocess & Engineer Features:** Scale and prepare multivariate engine metrics to preserve anomaly signals.
- **Statistical Benchmarking:** Establish a univariate anomaly baseline using the Interquartile Range (IQR) method.
- **Unsupervised Modelling:** Train, tune, and compare One-Class SVM and Isolation Forest to capture multidimensional engine faults.
- **Report Findings:** Synthesise model trade-offs and operational insights into a comprehensive technical report.


### Analysis Workflow & Key Findings


  #### 1. Exploratory Data Analysis (EDA)

  - Assessed data quality, feature distributions, missing values, duplicates, and anomalies across all six input features.
  - Identified non-normal, heavy-tailed distributions with structural groupings, confirming that parametric thresholds (such as Z-scores) were unsuitable.

  #### 2. Statistical Baseline (IQR)

  - **Methodology:** Implemented the Interquartile Range (IQR) method as a univariate statistical baseline for each individual sensor metric. By anchoring normal operating limits
    to the middle 50% of values (Q_1 to Q_3) rather than averages, the baseline resists distortion from extreme historical outliers and flags
    observations outside calculated upper and lower fences (Q_1 - 1.5 * IQR) and (Q_3 + 1.5 * IQR) as anomalies.

  - **Findings:** Applying IQR across the dataset flagged 2% of observations as anomalous. However, while IQR reliably isolates single-variable extremes without being distorted
    by skewed distributions, it evaluates each feature independently and cannot capture non-linear interactions across multiple engine sensors—motivating the transition to
    unsupervised machine learning.

### Project Structure

```
.
anomaly_detection_svm_if_ship_engine
├── data/                        # Data storage layer
│   ├── ship_engine_data.csv     # Raw engine performance dataset
│
├── notebooks/                   # R&D and analysis environment
|   |___anomaly_detection_with_machine_learning.ipynb   # Notebook with full analysis & workflow
│ 
├── docs/                               # Generated insights, final documentation, and project findings
|    └── anomaly_detection_report.pdf   # Detailed technical report
└── README.md                    # Project documentation 
```
### Future Work 
- Validate findings with domain expert knowledge and operational data

### Getting Started
- Clone the repository
- Install required dependencies (see notebook for package requirements)
- Run the Jupyter notebook for step-by-step analysis
- Refer to the technical report for detailed methodology and results.


### Technologies Used
- Python 3
- Scikit-learn (PCA, One-Class SVM, Isolation Forest)
- Pandas, NumPy, SciPy (Data manipulation)
- Matplotlib, Seaborn, Networkx (Visualisation)
- Jupyter Notebook / Google Colab


### Acknowledgments
This project was completed as part of the Data Science Career Accelerator at the University of Cambridge (2024).

### What does this project demonstrates
This project demonstrates practical application of unsupervised machine learning for industrial anomaly detection, with potential applications across maritime and other heavy industry sectors.
