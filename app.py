
import streamlit as st
import joblib

from pathlib import Path


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="SMS Spam Detector",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="expanded"
)


# ==================================================
# 2. CUSTOM CSS DESIGN
# ==================================================

st.markdown("""
<style>

/* Main application background */
.stApp {
    background: linear-gradient(
        135deg,
        #F4F7FC 0%,
        #EAF0F8 100%
    );
}

/* Main content width */
.block-container {
    max-width: 900px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Main heading */
h1, h2, h3 {
    color: #183153;
    font-weight: 750;
}

/* Hero section */
.hero {
    background: linear-gradient(
        120deg,
        #142E52,
        #2764A5
    );
    padding: 32px;
    border-radius: 20px;
    margin-bottom: 25px;
    color: white;
    box-shadow: 0 8px 25px rgba(20, 46, 82, 0.15);
}

.hero h1 {
    color: white !important;
    font-size: 2.3rem;
    margin: 10px 0;
}

.hero p {
    color: #DCEBFA !important;
    font-size: 1rem;
    margin-bottom: 0;
}

.hero-label {
    color: #A9D7FF;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 2px;
}

/* Information cards */
.info-card {
    background: white;
    border: 1px solid #E0E8F2;
    border-radius: 14px;
    padding: 18px;
    margin-bottom: 10px;
}

.info-card-title {
    color: #718096;
    font-size: 0.8rem;
    font-weight: 600;
    margin-bottom: 7px;
}

.info-card-value {
    color: #183153;
    font-size: 1.1rem;
    font-weight: 750;
}

/* Text input */
[data-testid="stTextArea"] textarea {
    background: white;
    border: 1px solid #C9D6E5;
    border-radius: 12px;
    font-size: 1rem;
    padding: 14px;
}

[data-testid="stTextArea"] textarea:focus {
    border-color: #2764A5;
    box-shadow: 0 0 0 1px #2764A5;
}

/* Buttons */
div.stButton > button {
    border-radius: 11px;
    min-height: 3rem;
    font-weight: 650;
    transition: all 0.2s ease;
}

div.stButton > button[kind="primary"] {
    background: #245C9B;
    border: none;
    color: white;
}

div.stButton > button[kind="primary"]:hover {
    background: #183F70;
    border: none;
    color: white;
}

/* Result metrics */
[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E0E8F2;
    border-radius: 14px;
    padding: 18px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #EDF3FA;
}

/* Divider */
hr {
    border-color: #DCE5EF;
}

/* Footer */
.footer {
    text-align: center;
    color: #718096;
    font-size: 0.82rem;
    padding-top: 20px;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 3. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "sms_spam_model.joblib"


# ==================================================
# 4. LOAD TRAINED MODEL
# ==================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    model = load_model()

except FileNotFoundError:
    st.error(
        "Trained model not found. "
        "Please run src/train.py first."
    )
    st.stop()

except Exception as error:
    st.error(f"Unable to load the trained model: {error}")
    st.stop()


# Access the TF-IDF vectorizer
vectorizer = model.named_steps["tfidf"]

# Get the algorithm name
algorithm_name = model.named_steps["classifier"].__class__.__name__


# ==================================================
# 5. SESSION STATE
# ==================================================

if "sms_input" not in st.session_state:
    st.session_state.sms_input = ""

if "analysis_result" not in st.session_state:
    st.session_state.analysis_result = None


def clear_message():
    st.session_state.sms_input = ""
    st.session_state.analysis_result = None


def clear_previous_result():
    st.session_state.analysis_result = None


# ==================================================
# 6. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🛡️ SMS Detector")

    st.markdown("---")

    st.subheader("About the Model")

    st.write("**Algorithm**")
    st.code(algorithm_name)

    st.write("**Text Processing**")
    st.code("TF-IDF Vectorization")

    st.write("**Library**")
    st.code("Scikit-learn")

    st.markdown("---")

    st.subheader("How to use")

    st.markdown("""
    1. Enter or paste an SMS.
    2. Click Analyze Message.
    3. Review the prediction.
    4. Click Clear to test another message.
    """)

    st.markdown("---")

    st.caption(
        "Developed as a Machine Learning "
        "and Natural Language Processing project."
    )




# ==================================================
# 7. APPLICATION HEADER
# ==================================================

st.html("""
<style>
.hero {
    background: linear-gradient(120deg, #142E52, #2764A5);
    padding: 35px;
    border-radius: 20px;
    margin-bottom: 20px;
    color: white;
    box-shadow: 0 8px 25px rgba(20, 46, 82, 0.15);
}

.hero-label {
    color: #A9D7FF;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-bottom: 16px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 36px;
    font-weight: 800;
    margin: 0 0 12px 0;
}

.hero p {
    color: #E1ECF8;
    font-size: 16px;
    margin: 0;
}
</style>

<div class="hero">
    <div class="hero-label">
        MACHINE LEARNING · NATURAL LANGUAGE PROCESSING
    </div>

    <h1>🛡️ SMS Spam Detector</h1>

    <p>
        Identify suspicious SMS messages using machine learning.
    </p>
</div>
""")

st.divider()


# ==================================================
# 8. INFORMATION CARDS
# ==================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="info-card">
        <div class="info-card-title">MODEL</div>
        <div class="info-card-value">Complement NB</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="info-card">
        <div class="info-card-title">TEST ACCURACY</div>
        <div class="info-card-value">97.58%</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="info-card">
        <div class="info-card-title">TECHNOLOGY</div>
        <div class="info-card-value">Python + NLP</div>
    </div>
    """, unsafe_allow_html=True)


st.markdown("### Analyze an SMS message")

st.write(
    "Enter a message below. Our trained model will "
    "analyze its text and classify it as SPAM or HAM."
)


# ==================================================
# 9. SMS TEXT INPUT
# ==================================================

message = st.text_area(
    "Your SMS message",
    placeholder=(
        "Example: Congratulations! "
        "You have won a free iPhone!"
    ),
    height=150,
    key="sms_input",
    on_change=clear_previous_result
)


st.caption(
    "Tip: You can type a message or copy and paste "
    "an existing SMS here."
)


# ==================================================
# 10. ANALYZE AND CLEAR BUTTONS
# ==================================================

col_analyze, col_clear = st.columns([2, 1])

with col_analyze:

    analyze_clicked = st.button(
        "🔍  Analyze Message",
        type="primary",
        use_container_width=True
    )

with col_clear:

    st.button(
        "🗑️  Clear Message",
        type="secondary",
        use_container_width=True,
        on_click=clear_message
    )


# ==================================================
# 11. MACHINE LEARNING PREDICTION
# ==================================================

if analyze_clicked:

    current_message = message.strip()

    if not current_message:

        st.session_state.analysis_result = {
            "status": "warning",
            "text": "Please enter an SMS message first."
        }

    else:

        # Convert SMS into numerical features
        message_vector = vectorizer.transform(
            [current_message]
        )

        # Check vocabulary
        if message_vector.nnz == 0:

            st.session_state.analysis_result = {
                "status": "warning",
                "text": (
                    "No recognized words were found in "
                    "the training vocabulary. "
                    "The model cannot make a meaningful prediction."
                )
            }

        else:

            # Predict message category
            prediction = str(
                model.predict([current_message])[0]
            )

            # Calculate model scores
            scores = model.predict_proba(
                [current_message]
            )[0]

            # Find spam class position
            spam_index = list(
                model.classes_
            ).index("spam")

            # Extract spam score
            spam_score = float(
                scores[spam_index]
            )

            # Store result
            st.session_state.analysis_result = {
                "status": "success",
                "prediction": prediction,
                "spam_score": spam_score,
                "message": current_message
            }


# ==================================================
# 12. DISPLAY ANALYSIS RESULTS
# ==================================================

result = st.session_state.analysis_result

if result is not None:

    st.markdown("---")

    st.markdown("### Analysis Results")

    if result["status"] == "warning":

        st.warning(result["text"])

    else:

        prediction = result["prediction"]
        spam_score = result["spam_score"]

        if prediction == "spam":

            st.error(
                "🚨 SPAM DETECTED — "
                "This message was classified as spam."
            )

        else:

            st.success(
                "✅ NORMAL MESSAGE (HAM) — "
                "This message was classified as normal."
            )

        # Result metrics
        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.metric(
                "Predicted Category",
                prediction.upper()
            )

        with result_col2:

            st.metric(
                "Spam Score",
                f"{spam_score:.2%}"
            )

        # Visual progress indicator
        st.write("**Spam Score Visualization**")

        st.progress(spam_score)

        if spam_score >= 0.5:

            st.caption(
                "The model's estimated spam score is "
                "at or above its spam classification threshold."
            )

        else:

            st.caption(
                "The model's estimated spam score is "
                "below its spam classification threshold."
            )

        with st.expander("View analyzed SMS message"):

            st.write(result["message"])


# ==================================================
# 13. SAFETY INFORMATION
# ==================================================

st.markdown("---")

with st.expander("Important information and limitations"):

    st.write("""
    This is an educational machine learning application.

    - Predictions are based on patterns learned from the SMS training dataset.
    - The model may incorrectly classify some messages.
    - Spelling mistakes, unfamiliar words and sentence context may affect results.
    - The spam score is an uncalibrated model estimate, not a verified probability.
    - Never share passwords, OTPs or UAE Pass credentials based on an SMS request.
    - Do not rely on this application as a production security system.
    """)


# ==================================================
# 14. FOOTER
# ==================================================

st.markdown("""
<div class="footer">

    <b>SMS Spam Detector</b><br>

    Developed with Python • Streamlit • Scikit-learn • NLP<br>

    Educational Machine Learning Project

</div>
""", unsafe_allow_html=True)
