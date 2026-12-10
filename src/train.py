
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import (
    MultinomialNB,
    ComplementNB
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)


# ==========================================
# STEP 1: PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "SMSSpamCollection"

MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "sms_spam_model.joblib"


# ==========================================
# STEP 2: LOAD DATASET
# ==========================================

#========== SMS SPAM DETECTION =============
print("\n"+"#" * 50)
print(f"{'#'*15} SMS SPAM DETECTION {'#'*15}")
print("#" * 50)


data = pd.read_csv(
    DATA_PATH,
    sep="\t",
    header=None,
    names=["label", "message"],
    encoding="utf-8"
)

print("\nOriginal dataset shape:", data.shape)


# ==========================================
# STEP 3: DATA CLEANING
# ==========================================

# Check missing values
print("\nMissing values:")
print(data.isnull().sum())

# Remove missing records
data = data.dropna(subset=["label", "message"])

# Normalize labels
data["label"] = data["label"].str.strip().str.lower()

# Remove duplicate records
duplicate_count = data.duplicated().sum()

print("\nDuplicate records:", duplicate_count)

data = data.drop_duplicates()

data = data.reset_index(drop=True)

print("\nCleaned dataset shape:", data.shape)

print("\nMessage distribution:")
print(data["label"].value_counts())


# ==========================================
# STEP 4: SEPARATE FEATURES AND TARGET
# ==========================================

X = data["message"]
y = data["label"]

print("\nFeatures (X): SMS messages")
print("Target (y): Message labels")


# ==========================================
# STEP 5: TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining messages:", len(X_train))
print("Testing messages:", len(X_test))


# ==========================================
# STEP 6: DEFINE MACHINE LEARNING MODELS
# ==========================================

models = {

    "Multinomial Naive Bayes": Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", MultinomialNB())
    ]),

    "Complement Naive Bayes": Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", ComplementNB())
    ])

}


# ==========================================
# STEP 7: FIVE-FOLD CROSS VALIDATION
# ==========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",

    "spam_precision": make_scorer(
        precision_score,
        pos_label="spam",
        zero_division=0
    ),

    "spam_recall": make_scorer(
        recall_score,
        pos_label="spam",
        zero_division=0
    ),

    "spam_f1": make_scorer(
        f1_score,
        pos_label="spam",
        zero_division=0
    )
}

cv_results = {}

# =========== CROSS VALIDATION RESULTS ============
print("\n"+"#" * 50)
print(f"{'#'*12} CROSS VALIDATION RESULTS {'#'*12}")
print("#" * 50)


for name, pipeline in models.items():

    print(f"\nEvaluating: {name}")

    results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    cv_results[name] = results

    for metric in scoring:

        scores = results[f"test_{metric}"]

        print(
            f"{metric}: "
            f"{scores.mean() * 100:.2f}% "
            f"(+/- {scores.std() * 100:.2f}%)"
        )


# ==========================================
# STEP 8: SELECT THE BEST MODEL
# ==========================================

best_model_name = max(
    cv_results,
    key=lambda name: cv_results[name]["test_spam_f1"].mean()
)

best_model = models[best_model_name]

# ============ MODEL SELECTION ==========
print("\n"+"#" * 50)
print(f"{'#'*16} MODEL SELECTION  {'#'*16}")
print("#" * 50+"\n")

print("Selected model:", best_model_name)

print(
    "Cross-validation Spam F1:",
    f"{cv_results[best_model_name]['test_spam_f1'].mean() * 100:.2f}%"
)


# ==========================================
# STEP 9: TRAIN AND EVALUATE SELECTED MODEL
# ==========================================

best_model.fit(X_train, y_train)

y_pred = best_model.predict(X_test)

# ========== FINAL TEST RESULTS ============
print("\n"+"#" * 50)
print(f"{'#'*15} FINAL TEST RESULTS {'#'*15}")
print("#" * 50+"\n")

print(
    "Accuracy:",
    f"{accuracy_score(y_test, y_pred) * 100:.2f}%"
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=["ham", "spam"]
    )
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=["ham", "spam"],
        target_names=["Normal (Ham)", "Spam"],
        zero_division=0
    )
)


# ==========================================
# STEP 10: TRAIN FINAL MODEL ON FULL DATASET
# ==========================================

best_model.fit(X, y)

MODEL_DIR.mkdir(parents=True, exist_ok=True)

joblib.dump(best_model, MODEL_PATH)

# =========== PROJECT COMPLETED ===========
print("\n"+"#" * 50)
print(f"{'#'*15} PROJECT COMPLETED  {'#'*15}")
print("#" * 50+"\n")

print("Selected model:", best_model_name)

print("Final model saved successfully!")

print("Model location:", MODEL_PATH)
