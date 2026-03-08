import streamlit as st
import joblib
import numpy as np
import re
import pandas as pd
from datetime import datetime

# ----------------------------
# Page Configuration
# ----------------------------
st.set_page_config(
    page_title="Lordin's Review Sentiment Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------
# Custom CSS
# ----------------------------
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #424242;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stButton > button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        font-weight: 500;
    }
    .positive-badge {
        background-color: #d4edda;
        color: #155724;
        border: 1px solid #c3e6cb;
    }
    .negative-badge {
        background-color: #f8d7da;
        color: #721c24;
        border: 1px solid #f5c6cb;
    }
    .neutral-badge {
        background-color: #fff3cd;
        color: #856404;
        border: 1px solid #ffeeba;
    }
    </style>
""", unsafe_allow_html=True)

# ----------------------------
# Initialize session state
if "review_input" not in st.session_state:
    st.session_state["review_input"] = ""

# ----------------------------
# Load saved objects with caching
# ----------------------------
@st.cache_resource
def load_models():
    try:
        model = joblib.load("Lutalo_best_model.pkl")
        tfidf = joblib.load("tfidf_vectorizer.pkl")
        svd = joblib.load("svd_transformer.pkl")
        encoder = joblib.load("label_encoder.pkl")
        return model, tfidf, svd, encoder
    except FileNotFoundError as e:
        st.error(f"Model files not found: {e}")
        st.error("Please ensure all model files are in the correct directory.")
        st.stop()

model, tfidf, svd, encoder = load_models()

# ----------------------------
# Text Cleaning
# ----------------------------
def clean_text(text):
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def extract_features(cleaned_text):
    words = cleaned_text.split()
    return {
        'word_count': len(words),
        'avg_word_length': np.mean([len(word) for word in words]) if words else 0
    }

# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:
    st.markdown("## About")
    st.info(
        """
        This application uses a machine learning model to analyze 
        product reviews and predict their sentiment.
        
        **Model Features:**
        - TF-IDF Vectorization
        - SVD Dimensionality Reduction
        - Trained on product reviews dataset
        """
    )

    st.markdown("## Instructions")
    st.markdown(
        """
        1. **Enter a review** - Type or paste your product review in the text area
        2. **Click Analyze** - Press the 'Analyze Sentiment' button
        3. **View results** - See the predicted sentiment and confidence score
        4. **Try examples** - Use the example buttons to test the model
        """
    )

    st.markdown("## Help")
    with st.expander("Understanding Sentiments"):
        st.markdown(
            """
            - **😊 Positive**: Review expresses satisfaction and positive experiences
            - **😠 Negative**: Review expresses dissatisfaction and negative experiences
            - **😐 Neutral**: Review is balanced or doesn't express strong sentiment
            """
        )
    with st.expander("Tips for Best Results"):
        st.markdown(
            """
            - Write reviews in English
            - Include specific details about the product
            - Avoid excessive typos or special characters
            - Be clear about your opinion
            """
        )

# ----------------------------
# Main Content
# ----------------------------
st.markdown('<h1 class="main-header">Customer Review Sentiment Analyzer</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Analyze the sentiment of your product reviews with AI-powered predictions</p>', unsafe_allow_html=True)

# ----------------------------
# Example Reviews
# ----------------------------
example_reviews = {
    "pos": "This product works perfectly and the battery life is amazing! I've been using it for three months now and it still performs like new. The build quality is excellent and it arrived well-packaged. Highly recommended to anyone looking for reliability and value.",
    "neg": "Terrible product. The charger stopped working after just two days of normal use. Poor build quality and a complete waste of money. Customer service was unhelpful and refused to issue a refund. I would strongly advise others to avoid this.",
    "neu": "The product is okay but nothing particularly special. It does the job it's supposed to do, though the instructions were a bit unclear. Delivery was on time. Might be worth it at a lower price point, but I'm on the fence about recommending it."
}

st.markdown("### Try an Example Review")
st.markdown("Click any example below to load it into the review box:")

ex_col1, ex_col2, ex_col3 = st.columns(3)

with ex_col1:
    st.markdown("**😊 Positive Example**")
    st.caption(example_reviews["pos"][:80] + "...")
    if st.button("Load Positive", key="load_pos", use_container_width=True):
        # Write directly to the textarea's own key to load the example without needing to manage state or trigger reruns
        st.session_state["review_input"] = example_reviews["pos"]

with ex_col2:
    st.markdown("**😠 Negative Example**")
    st.caption(example_reviews["neg"][:80] + "...")
    if st.button("Load Negative", key="load_neg", use_container_width=True):
        st.session_state["review_input"] = example_reviews["neg"]

with ex_col3:
    st.markdown("**😐 Neutral Example**")
    st.caption(example_reviews["neu"][:80] + "...")
    if st.button("Load Neutral", key="load_neu", use_container_width=True):
        st.session_state["review_input"] = example_reviews["neu"]

st.markdown("---")

# ----------------------------
# Review Input
# key="review_input" makes this widget read/write directly from
# st.session_state["review_input"]
# No value= parameter, no manual sync, no del, no rerun.
# ----------------------------
col1, col2 = st.columns([3, 1])

with col1:
    review_input = st.text_area(
        "Enter your product review:",
        height=150,
        placeholder="Type or paste your review here, or load an example above...",
        help="Enter the product review you want to analyze",
        key="review_input"
    )

    if review_input:
        words = review_input.split()
        st.caption(f"Characters: {len(review_input)} | Words: {len(words)}")

with col2:
    st.markdown("### ✨ Quick Tips")
    st.markdown(
        """
        • Be specific about features
        
        • Mention product quality
        
        • Describe your experience
        
        • Include both pros/cons
        """
    )

st.markdown("---")

# ----------------------------
# Prediction
# ----------------------------
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_button = st.button(
        "Analyze Sentiment",
        key="predict",
        use_container_width=True,
        type="primary"
    )

if predict_button and review_input:
    with st.spinner("Analyzing review..."):
        cleaned = clean_text(review_input)
        features = extract_features(cleaned)

        text_features = tfidf.transform([cleaned])
        text_reduced = svd.transform(text_features)

        structured = np.array([[
            features['word_count'],
            features['word_count'] // 2,
            datetime.now().year,
            6
        ]])

        X = np.hstack((text_reduced, structured))

        prediction = model.predict(X)
        probabilities = model.predict_proba(X)

        label = encoder.inverse_transform(prediction)[0]
        confidence = np.max(probabilities) * 100

        with st.container():
            st.markdown("### 📊 Analysis Results")

            res_col1, res_col2, res_col3, res_col4 = st.columns(4)

            with res_col1:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                if label == "Positive":
                    st.markdown("**Sentiment**  \n😊 **Positive**")
                elif label == "Negative":
                    st.markdown("**Sentiment**  \n😠 **Negative**")
                else:
                    st.markdown("**Sentiment**  \n😐 **Neutral**")
                st.markdown('</div>', unsafe_allow_html=True)

            with res_col2:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Confidence", f"{confidence:.1f}%")
                st.markdown('</div>', unsafe_allow_html=True)

            with res_col3:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Word Count", features['word_count'])
                st.markdown('</div>', unsafe_allow_html=True)

            with res_col4:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Review Length", f"{len(review_input)} chars")
                st.markdown('</div>', unsafe_allow_html=True)

            st.markdown("### Probability Distribution")
            for sentiment, prob in zip(encoder.classes_, probabilities[0]):
                if sentiment == "Positive":
                    st.progress(float(prob), text=f"😊 {sentiment}: {prob:.1%}")
                elif sentiment == "Negative":
                    st.progress(float(prob), text=f"😠 {sentiment}: {prob:.1%}")
                else:
                    st.progress(float(prob), text=f"😐 {sentiment}: {prob:.1%}")

            st.markdown("### Interpretation")
            if confidence > 80:
                interpretation = "The model is **very confident** about this prediction."
            elif confidence > 60:
                interpretation = "The model is **moderately confident** about this prediction."
            else:
                interpretation = "The model is **uncertain** about this prediction. Consider providing more detailed feedback."

            st.info(interpretation)

elif predict_button and not review_input:
    st.warning("⚠️ Please enter a review to analyze.")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666; padding: 1rem;'>
        Lordin's Model - Model trained on Amazon's product reviews dataset
    </div>
    """,
    unsafe_allow_html=True
)