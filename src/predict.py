
import joblib
from pathlib import Path


# ==========================================
# STEP 1: LOAD TRAINED MODEL
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "sms_spam_model.joblib"

model = joblib.load(MODEL_PATH)

# Access the TF-IDF vectorizer
vectorizer = model.named_steps["tfidf"]

# print("\n===== SMS SPAM DETECTION SYSTEM =====")
print("\n\n"+"#" * 50)
print(f"{'#'*11}  SMS SPAM DETECTION SYSTEM {'#'*11}")
print("#" * 50)

print("\nModel loaded successfully!")

print(
    "Algorithm:",
    model.named_steps["classifier"].__class__.__name__
)


# ==========================================
# STEP 2: INTERACTIVE SMS PREDICTION
# ==========================================

while True:

    message = input(
        "\nEnter an SMS message (or type 'exit'): "
    ).strip()

    # Exit application
    if message.lower() == "exit":
        print("\nThank you for using SMS Spam Detection!")
        break

    # Validate empty input
    if not message:
        print("Please enter a valid message.")
        continue

    # Check recognized vocabulary
    message_vector = vectorizer.transform([message])

    if message_vector.nnz == 0:
        print("Warning: No recognized words found.")
        print("Prediction may be unreliable.")
        continue

    # Predict message category
    prediction = model.predict([message])[0]

    # Calculate model scores
    scores = model.predict_proba([message])[0]

    # Find spam class position
    spam_index = list(model.classes_).index("spam")

    spam_score = scores[spam_index]

    # Display results
    print("\nPrediction:", prediction.upper())

    print(f"Model spam score: {spam_score:.2%}")
