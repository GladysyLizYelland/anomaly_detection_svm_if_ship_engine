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

    ```text
anomaly_detection_svm_if_ship_engine/
├── data/
│   └── ship_engine_data.csv      # Raw engine performance dataset
├── notebooks/
│   └── anomaly_detection_with_machine_learning.ipynb   # Notebook with full analysis & workflow
└── docs/
    └── anomaly_detection_report.pdf      # Detailed technical report
```

.
├── bank_data/                   # Data storage layer
│   ├── raw/                     # Raw, unstructured transcripts and documents
│   ├── parsed/                  # Structured formats extracted from raw text
│   ├── preprocessed/            # Cleaned, tokenised text data optimized for NLP
│   ├── sentimented/             # Preprocessed data with sentiment scores/metrics added
│   └── topics/                  # Final processed text mapped with dominant themes/topics
│
├── notebooks/                   # R&D and analysis environment
|   |__ import/                  # import pdf transcripts and vides into the raw directory
│   ├── parser/                  # Raw text extraction and structured parsing pipelines
│   ├── eda/                     # Exploratory Data Analysis notebooks
│   ├── preprocessing/           # Text cleansing, tokenisation, and normalization routines
│   ├── sentiment_analysis/      # Sentiment scoring models and implementation i.e. Finbert
│   ├── topic_modeling/          # BERTopic pipelines optimised with FinTextSim vs. BGE baselines
│   ├── llm/                     # Prompt engineering and fine-tuning experiments (e.g., FinGPT, Gemini, Llama 3.3) 
│   ├── consolidate/             # Data merging, alignment, and schema aggregation
│   ├── summarisation.ipynb      # Text summarisation methods (extractive/abstractive)
│   └── visualization/           # Notebooks for generating analytical plots and charts
│
├── reports/                     # Generated insights, final documentation, and project findings
├── requirements.txt             # Python dependencies and library versions
|- Banks_Transcript_MetaData.json # Configurations for downloading bank transcripts to their target folders.
|
├── .gitignore                   # Specified files and directories hidden from version control
└── README.md                    # Project documentation 

### Getting Started
- Clone the repository
- Install required dependencies (see notebook for package requirements)
- Run the Jupyter notebook for step-by-step analysis
- Refer to the technical report for detailed methodology and results.


### Technologies Used
# Python 3
# Scikit-learn (PCA, One-Class SVM, Isolation Forest)
# Pandas, NumPy, SciPy (Data manipulation)
# Matplotlib, Seaborn, Networkx (Visualisation)
# Jupyter Notebook / Google Colab


### Acknowledgments
This project was completed as part of the Data Science Career Accelerator at the University of Cambridge (2024).


