### 8 Stages of ML Lifecycle

1) Problem definition and business analysis
2) data collection
3) data preprocessing and cleaning
4) feature engineering and feature selection
5) Model training
6) model evaluation and validation
7) deployment of model
8) monitoring and maintaining the model and retraining

---

### Experiment tracking is important and essential for even small teams because:

1) it saves time and computation time of already failed experiments
2) correct and good comparison of metrics of present and previous runs
3) prevent loss of knowledge between the developers
4) we can easily reproduce the configuration to work on all the systems

---

### Difference between Data Drift and Concept Drift

| **Feature** | **Data Drift** | **Concept Drift** |
| :--- | :--- | :--- |
| *Definition* | Input changes but the relationship which it is built on is same. | Relationship between the input and the target changes. |
| *Detection Target* | Track changes in feature value distributions. | Track real-world prediction errors. |
| *example* | House Price model is trained for urban house which has a drastic change when rural area data are given.| An e-commerce fraud detection detect high customer purchase in festival time detect them as fruad.|

---

### model perform well iin training and poor in production because 
1) the model is overfitted
2) difference in data transformation in training and production 
3) real world data differs from training data 
4) different environment and resource in training and production