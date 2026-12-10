# 🛡️ SMS Spam Detection Using Machine Learning

An end-to-end Machine Learning and Natural Language Processing (NLP) project that classifies SMS messages as **Spam** or **Ham (Normal)**.

Built using Python, Scikit-learn, TF-IDF, Complement Naive Bayes, and Streamlit, this project includes an interactive web application for analyzing SMS messages.

**📂 GitHub Repository:** [View Complete Project](https://github.com/nusratjahan-qbit/SMS-Spam-Detection)

**🚀 Live Application:** [Launch SMS Spam Detector](https://sms-spam-detection-qbit.streamlit.app/)

**💻 Application Source Code:** [View app.py](https://github.com/nusratjahan-qbit/SMS-Spam-Detection/blob/main/app.py)

---

## 🚀 Project Overview

The objective of this project is to develop a machine learning application capable of identifying potentially unwanted SMS messages.

The project covers the complete machine learning workflow, including:

- Dataset collection and exploration.
- Data cleaning and preprocessing.
- Text feature extraction using TF-IDF.
- Machine learning model training and comparison.
- Stratified 5-fold cross-validation.
- Model evaluation and selection.
- Model persistence using Joblib.
- Interactive web application development using Streamlit.

## 🖥️ Application Screenshots

### 1. Main Application Interface

The main dashboard displays the application header, model information, SMS input area, and prediction controls.

![Main Interface](screenshots/01-main-interface.png)

### 2. SMS Text Input

Users can type or paste an SMS message into the text area.

![SMS Text Input](screenshots/02-sms-textarea.png)

### 3. Spam Detection Result

Example of an SMS message classified as SPAM.

![Spam Detection Result](screenshots/03-spam-result.png)

### 4. Normal Message Detection

Example of an SMS message classified as HAM (Normal).

![Normal Message Detection](screenshots/04-ham-result.png)

---

## 📊 Dataset Information

**Dataset:** SMS Spam Collection

**Source:** UCI Machine Learning Repository

[https://archive.ics.uci.edu/dataset/228/sms+spam+collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

After loading and cleaning the downloaded dataset:

| Description               | Quantity |
| ------------------------- | -------: |
| Original records loaded   |    5,572 |
| Duplicate records removed |      403 |
| Cleaned messages          |    5,169 |
| Normal messages (Ham)     |    4,516 |
| Spam messages             |      653 |

The dataset contains two categories:

- **Ham:** Normal SMS messages.
- **Spam:** Unwanted or potentially fraudulent SMS messages.

### Dataset Attribution

Almeida, T. and Hidalgo, J. (2011).
SMS Spam Collection. UCI Machine Learning Repository.

[https://doi.org/10.24432/C5CC84](https://doi.org/10.24432/C5CC84)

Dataset license: Creative Commons Attribution 4.0 International (CC BY 4.0).

---

## 🧠 Machine Learning Methodology

### 1. Data Preprocessing

- Loaded the SMS dataset using Pandas.
- Checked for missing values.
- Identified and removed duplicate records.
- Reset the dataset index.
- Separated SMS messages and their corresponding labels.

### 2. Feature Extraction

Used **TF-IDF (Term Frequency–Inverse Document Frequency)** to convert SMS text into numerical features suitable for machine learning algorithms.

### 3. Training and Testing

The cleaned dataset was divided using stratified sampling:

- Training data: 80%
- Testing data: 20%

Random state: 42.

### 4. Machine Learning Algorithms

Two classification algorithms were implemented and compared:

**Multinomial Naive Bayes**

A probabilistic classification algorithm commonly used for text classification.

**Complement Naive Bayes**

A variation of Naive Bayes designed to address imbalanced class distributions and often effective for text classification.

### 5. Model Validation

Implemented stratified 5-fold cross-validation on the training dataset.

The models were compared using:

- Accuracy
- Precision
- Recall
- F1-score

The final model was selected based on its average spam F1-score across the five validation folds.

---

## 📈 Model Performance

### Cross-Validation Results

| Evaluation Metric | Multinomial NB | Complement NB |
| ----------------- | -------------: | ------------: |
| Accuracy          |         95.02% |    **97.58%** |
| Spam Precision    |        100.00% |        94.73% |
| Spam Recall       |         60.54% |    **85.63%** |
| Spam F1-score     |         75.38% |    **89.94%** |

**Selected Model:** Complement Naive Bayes.

Complement Naive Bayes achieved a higher spam F1-score and better spam recall during cross-validation.

### Final Test Dataset Results

The selected model was evaluated on a separate testing dataset containing 1,034 messages.

| Evaluation Metric |     Result |
| ----------------- | ---------: |
| Accuracy          | **97.58%** |
| Spam Precision    |        92% |
| Spam Recall       |        89% |
| Spam F1-score     |       0.90 |

### Confusion Matrix

| Actual / Predicted | Ham | Spam |
| ------------------ | --: | ---: |
| Ham                | 893 |   10 |
| Spam               |  15 |  116 |

These results show that the model correctly classified 116 out of 131 actual spam messages in the test dataset.

---

## 🛠️ Technologies and Tools

| Technology              | Purpose                         |
| ----------------------- | ------------------------------- |
| Python                  | Core programming language       |
| Pandas                  | Dataset loading and analysis    |
| Scikit-learn            | Machine learning and evaluation |
| TF-IDF                  | Text feature extraction         |
| Multinomial Naive Bayes | Classification                  |
| Complement Naive Bayes  | Classification                  |
| Joblib                  | Model saving and loading        |
| Streamlit               | Interactive web interface       |
| Git                     | Version control                 |
| GitHub                  | Source code hosting             |

---

## 📁 Project Structure

```text
SMS-Spam-Detection/
│
├── app.py
│
├── data/
│   └── SMSSpamCollection
│
├── models/
│   └── sms_spam_model.joblib
│
├── screenshots/
│   ├── 01-main-interface.png
│   ├── 02-sms-textarea.png
│   ├── 03-spam-result.png
│   └── 04-ham-result.png
│
├── src/
│   ├── train.py
│   └── predict.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/nusratjahan-qbit/SMS-Spam-Detection.git
```

### 2. Navigate to the project directory

```bash
cd SMS-Spam-Detection
```

### 3. Create a Python virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install the dependencies

```bash
python -m pip install -r requirements.txt
```

---

## ▶️ Running the Application

### Option 1: Launch the Streamlit Web Application

Run:

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal, usually:

[http://localhost:8501](http://localhost:8501)

The application allows users to:

1. Enter or paste an SMS message.
2. Click the Analyze Message button.
3. View the predicted category (SPAM or HAM).
4. View the model's spam score.
5. Clear the input and analyze another message.

### Option 2: Run the Command-Line Prediction Application

```bash
python src/predict.py
```

Enter an SMS message when prompted. Type `exit` to close the application.

### Option 3: Retrain the Machine Learning Models

```bash
python src/train.py
```

The training program will:

1. Load and clean the dataset.
2. Train and compare both algorithms.
3. Perform five-fold cross-validation.
4. Select the model based on spam F1-score.
5. Evaluate the selected model on the testing dataset.
6. Save the trained model in the `models` directory.

---

## ⚠️ Project Limitations

- Model performance depends on the quality and coverage of the training dataset.
- Spelling mistakes and unfamiliar vocabulary can affect predictions.
- The model has limited understanding of sentence meaning and context.
- New and region-specific phishing patterns may not be recognized.
- Spam scores are uncalibrated model estimates, not verified real-world probabilities.

This is an educational machine learning application, not a production-grade cybersecurity solution.

Users should never share passwords, OTPs, or UAE Pass credentials in response to an SMS request.

---

## 🔮 Future Improvements

- Expand the training dataset with more recent SMS messages.
- Improve text preprocessing and spelling normalization.
- Experiment with additional machine learning algorithms.
- Investigate probability calibration.
- Explore multilingual SMS spam detection.
- Improve the web application's features and user experience.
- Deploy the application online.

---

## 👩‍💻 Author

**Nusrat Jahan**

GitHub: [@nusratjahan-qbit](https://github.com/nusratjahan-qbit)

This self-directed project was developed to strengthen practical knowledge of Python programming, Natural Language Processing, machine learning algorithms, model evaluation, and application development.

---

**Project:** SMS Spam Detection Using Machine Learning and NLP
**Repository:** [https://github.com/nusratjahan-qbit/SMS-Spam-Detection](https://github.com/nusratjahan-qbit/SMS-Spam-Detection)
