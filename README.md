
# SMS Spam Detection Using Machine Learning

## 1. Project Overview

This project uses Natural Language Processing (NLP) and Machine Learning to classify SMS messages into two categories:

- Ham: Normal SMS messages.
- Spam: Unwanted or potentially fraudulent SMS messages.

The objective is to build and evaluate machine learning models that can automatically identify spam messages.

## 2. Dataset

Dataset: SMS Spam Collection

Source: UCI Machine Learning Repository

https://archive.ics.uci.edu/dataset/228/sms+spam+collection

Dataset statistics:

- Original messages: 5,572
- Duplicate records removed: 403
- Final messages: 5,169
- Normal messages: 4,516
- Spam messages: 653

## 3. Technologies Used

- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Complement Naive Bayes
- Joblib

## 4. Machine Learning Workflow

1. Load the SMS dataset.
2. Explore and clean the data.
3. Remove duplicate records.
4. Separate input features and target labels.
5. Split data into training and testing sets.
6. Convert text into numerical features using TF-IDF.
7. Train and compare two Naive Bayes algorithms.
8. Perform five-fold stratified cross-validation.
9. Select the model using spam F1-score.
10. Evaluate the selected model on the testing dataset.
11. Save the trained model using Joblib.

## 5. Model Performance

Two machine learning algorithms were compared.

| Metric | Multinomial NB | Complement NB |
|---|---:|---:|
| Cross-validation accuracy | 95.02% | 97.58% |
| Spam precision | 100.00% | 94.73% |
| Spam recall | 60.54% | 85.63% |
| Spam F1-score | 75.38% | 89.94% |

Complement Naive Bayes was selected based on its average spam F1-score across five-fold cross-validation.

### Final Test Results

Selected algorithm: Complement Naive Bayes

- Accuracy: 97.58%
- Spam precision: 92%
- Spam recall: 89%
- Spam F1-score: 0.90

Confusion Matrix:

[[893, 10],
 [15, 116]]

## 6. Project Structure

SMS-Spam-Detection/
|
|-- data/
|   |-- SMSSpamCollection
|
|-- models/
|   |-- sms_spam_model.joblib
|
|-- src/
|   |-- train.py
|   |-- predict.py
|
|-- requirements.txt
|-- .gitignore
|-- README.md

## 7. Installation and Setup

Clone the repository:

git clone YOUR_GITHUB_REPOSITORY_URL

Navigate to the project folder:

cd SMS-Spam-Detection

Create a virtual environment:

python -m venv venv

Activate the environment on Windows:

.\venv\Scripts\Activate.ps1

Install the required libraries:

python -m pip install -r requirements.txt

## 8. Train the Model

Run:

python src/train.py

The training program will:

- Clean the dataset.
- Train and compare machine learning models.
- Perform cross-validation.
- Evaluate the selected model.
- Save the trained model in the models folder.

## 9. Run the Prediction Application

Run:

python src/predict.py

Enter an SMS message when prompted.

The application predicts whether the message is HAM or SPAM and displays the model's spam score.

Type exit to close the application.

## 10. Limitations

- Model performance depends on the quality and coverage of the training dataset.
- Spelling mistakes and unfamiliar vocabulary can affect predictions.
- The model does not fully understand sentence context.
- UAE-specific phishing patterns may not be adequately represented.
- Spam scores are not calibrated probabilities.

This project is an educational machine learning application, not a production-grade security or phishing detection system.

## 11. Future Improvements

- Expand the dataset with more recent and diverse spam messages.
- Improve text preprocessing and spelling normalization.
- Experiment with additional machine learning algorithms.
- Evaluate probability calibration.
- Develop a simple web interface for SMS classification.
- Investigate multilingual SMS spam detection.

## 12. Author

Developed as a personal Machine Learning and Natural Language Processing project.
