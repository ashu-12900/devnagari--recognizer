import os

import streamlit as st
import requests

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="Devanagari Recognizer",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

TEST_ACCURACY = "98.9%"      # held-out test accuracy
MODEL_NAME = "ResNet18 (fine-tuned)"
NUM_CLASSES = 46             # 36 letters + 10 digits

LETTERS = ["क", "ख", "ग", "घ", "ङ", "च", "छ", "ज", "झ", "ञ", "ट", "ठ", "ड", "ढ", "ण",
           "त", "थ", "द", "ध", "न", "प", "फ", "ब", "भ", "म", "य", "र", "ल", "व", "श",
           "ष", "स", "ह", "क्ष", "त्र", "ज्ञ"]
DIGITS = "०१२३४५६७८९"


def to_devanagari(class_name):
    parts = class_name.split("_")
    try:
        if parts[0] == "character":
            return LETTERS[int(parts[1]) - 1]
        if parts[0] == "digit":
            return DIGITS[int(parts[1])]
    except (IndexError, ValueError):
        pass
    return class_name


def local_css():
    st.markdown(
        """
        <style>
        :root {
            --primary: #2e8540;
            --primary-dark: #246b33;
            --tint: #e8f5e9;
            --bg-soft: #f4f6f8;
            --white: #ffffff;
            --text-700: #1f2a37;
            --text-500: #6b7280;
            --shadow: 0 10px 30px rgba(4, 120, 87, .08);
        }

        .stApp { background: var(--bg-soft); }

        /* headings colored, body text stays dark and readable */
        h1, h2, h3 { font-weight: 800 !important; color: var(--primary) !important; }
        p, li, label, .stMarkdown { color: var(--text-700); }
        .stFileUploader label { font-size: 1.1rem; font-weight: 600; }

        /* buttons */
        .stButton>button {
            border-radius: 14px; border: 1px solid var(--primary);
            background: linear-gradient(135deg, var(--primary), var(--primary-dark));
            color: var(--white); padding: 12px 24px; font-weight: 700;
            box-shadow: var(--shadow);
        }

        /* hero */
        .hero { text-align: center; padding: 1rem 0 0.5rem 0; }
        .hero h1 { font-size: 3rem; margin-bottom: 0.25rem; }
        .hero p { font-size: 1.2rem; color: var(--text-500); max-width: 700px; margin: auto; }

        /* section headers */
        .section-header { text-align: center; margin: 3rem 0 2rem 0; }
        .section-header h2 { font-size: 2.2rem; margin-bottom: 0.25rem; }
        .section-header p { font-size: 1.05rem; color: var(--text-500); }

        /* cards */
        .feature-card, .how-card, .result-card {
            background: var(--white); border-radius: 20px;
            box-shadow: var(--shadow); padding: 2rem; height: 100%;
        }
        .feature-card, .how-card { text-align: center; }
        .feature-card .icon { font-size: 3rem; }
        .feature-card h3, .how-card h3 { margin: 0.5rem 0; }
        .feature-card p, .how-card p { color: var(--text-500); margin: 0; }

        .how-card .step-number {
            font-size: 1.8rem; font-weight: 700; color: var(--primary);
            border: 2px solid var(--primary); border-radius: 50%;
            width: 60px; height: 60px; margin: 0 auto 1rem auto;
            display: flex; align-items: center; justify-content: center;
        }

        .result-card { text-align: center; border: 1px solid #e5e7eb; border-radius: 18px; }
        .result-card .glyph { font-size: 110px; line-height: 1.15; color: var(--primary); }
        .result-card .classname { color: var(--text-500); font-size: 1rem; }
        .badge {
            display: inline-block; padding: 6px 12px; border-radius: 999px;
            background: var(--tint); color: var(--primary-dark);
            font-weight: 700; font-size: .85rem; margin-bottom: .5rem;
        }

        [data-testid="stMetric"] { background: var(--tint); border-radius: 16px; padding: 1rem; }
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"] { color: var(--primary-dark); }

        .footer { text-align: center; color: var(--text-500); margin: 3rem 0 1rem 0; }
        </style>
        """,
        unsafe_allow_html=True,
    )


local_css()

# ---------------- HERO ----------------
st.markdown(
    """
    <div class="hero">
        <h1>✍️ Devanagari Recognizer</h1>
        <p>Upload a handwritten Devanagari character or digit and the CNN will guess it.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------- DIAGNOSIS / PREDICT ----------------
st.markdown(
    '<div class="section-header"><h2>Try it now</h2>'
    "<p>Upload a clear image of one handwritten character.</p></div>",
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader("Choose a file", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.image(uploaded_file, caption="Your upload", use_container_width=True)

    with col2:
        try:
            with st.spinner("Model is thinking... (the first request can take a minute if the server is asleep)"):
                response = requests.post(f"{BACKEND_URL}/predict", files=files, timeout=120)

            if response.status_code == 200:
                predictions = response.json()["predictions"]
                top = predictions[0]

                # one single markdown string so the card really wraps its content
                st.markdown(
                    f"""
                    <div class="result-card">
                        <span class="badge">Prediction</span>
                        <div class="glyph">{to_devanagari(top['prediction_class'])}</div>
                        <div class="classname">{top['prediction_class']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.metric(label="Confidence", value=f"{top['probability']:.1%}")

                with st.expander("📊 Top predictions", expanded=True):
                    for p in predictions:
                        st.write(f"{to_devanagari(p['prediction_class'])}  {p['prediction_class']}")
                        st.progress(p["probability"], text=f"{round(p['probability'] * 100, 1)}%")
            elif response.status_code in (502, 503, 504):
                st.warning("The prediction server is waking up. Please try again in about 30 seconds.")
            else:
                try:
                    detail = str(response.json()["detail"])
                except (ValueError, KeyError):
                    detail = f"unexpected response ({response.status_code})"
                st.error("Prediction failed: " + detail)
        except requests.exceptions.ConnectionError:
            st.error("Can't reach the prediction server. Please try again in a moment.")
        except requests.exceptions.Timeout:
            st.error("The prediction server took too long to respond.")

# ---------------- FEATURES ----------------
st.markdown(
    '<div class="section-header"><h2>Why this app?</h2>'
    "<p>A small, focused deep learning project, end to end.</p></div>",
    unsafe_allow_html=True,
)
f1, f2, f3 = st.columns(3, gap="large")
f1.markdown(
    '<div class="feature-card"><span class="icon">📸</span><h3>Instant Prediction</h3>'
    "<p>Upload an image and get the character back in a moment.</p></div>",
    unsafe_allow_html=True,
)
f2.markdown(
    '<div class="feature-card"><span class="icon">🧠</span><h3>Fine-tuned ResNet18</h3>'
    f"<p>A pretrained ResNet18, fine-tuned on {NUM_CLASSES} Devanagari character and digit classes.</p></div>",
    unsafe_allow_html=True,
)
f3.markdown(
    '<div class="feature-card"><span class="icon">📊</span><h3>Top Predictions</h3>'
    "<p>See the model's confidence across its best guesses, not just one answer.</p></div>",
    unsafe_allow_html=True,
)

# ---------------- HOW IT WORKS ----------------
st.markdown(
    '<div class="section-header"><h2>How it works</h2>'
    "<p>Three simple steps.</p></div>",
    unsafe_allow_html=True,
)
h1, h2, h3 = st.columns(3, gap="large")
h1.markdown(
    '<div class="how-card"><div class="step-number">01</div><h3>Upload</h3>'
    "<p>Pick a clear image of one handwritten character or digit.</p></div>",
    unsafe_allow_html=True,
)
h2.markdown(
    '<div class="how-card"><div class="step-number">02</div><h3>Predict</h3>'
    "<p>The image is sent to a FastAPI backend, resized and run through the ResNet18.</p></div>",
    unsafe_allow_html=True,
)
h3.markdown(
    '<div class="how-card"><div class="step-number">03</div><h3>Result</h3>'
    "<p>You get the predicted character with its confidence score.</p></div>",
    unsafe_allow_html=True,
)

# ---------------- MODEL STATS ----------------
st.markdown(
    '<div class="section-header"><h2>About the model</h2>'
    "<p>Real numbers from my own evaluation.</p></div>",
    unsafe_allow_html=True,
)
s1, s2, s3 = st.columns(3, gap="large")
s1.metric("Test accuracy", TEST_ACCURACY)
s2.metric("Classes", str(NUM_CLASSES), "36 letters + 10 digits")
s3.metric("Architecture", MODEL_NAME)

st.markdown(
    '<div class="footer">Built with PyTorch, FastAPI and Streamlit.</div>',
    unsafe_allow_html=True,
)