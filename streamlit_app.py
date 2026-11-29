
import streamlit as st
from PIL import Image
import torch
import joblib
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

st.set_page_config(page_title="DocuMind AI", page_icon="📄", layout="wide")

st.title("📄 DocuMind AI")
st.subheader("AI-Powered Document Intelligence System")
st.write("Upload a document image to extract text and predict its category.")

@st.cache_resource
def load_models():
    processor = TrOCRProcessor.from_pretrained(
        "microsoft/trocr-base-printed"
    )
    ocr_model = VisionEncoderDecoderModel.from_pretrained(
        "microsoft/trocr-base-printed"
    )
    classifier = joblib.load("Models/document_classifier.joblib")
    vectorizer = joblib.load("Models/tfidf_vectorizer.joblib")
    ocr_model.eval()
    return processor, ocr_model, classifier, vectorizer

uploaded_file = st.file_uploader(
    "Upload a document image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded document", use_container_width=True)

    if st.button("Extract Text & Classify", type="primary"):
        try:
            with st.spinner("Loading AI models and analyzing document..."):
                processor, ocr_model, classifier, vectorizer = load_models()

                pixels = processor(
                    images=image, return_tensors="pt"
                ).pixel_values

                with torch.no_grad():
                    generated_ids = ocr_model.generate(
                        pixels, max_new_tokens=256
                    )

                extracted_text = processor.batch_decode(
                    generated_ids, skip_special_tokens=True
                )[0].strip()

                st.subheader("1. Extracted Text")
                if extracted_text:
                    st.text_area(
                        "OCR Output", extracted_text, height=150
                    )
                else:
                    st.warning("No readable text was extracted.")

                st.subheader("2. Document Classification")
                if extracted_text:
                    features = vectorizer.transform([extracted_text])
                    prediction = classifier.predict(features)[0]
                    st.success(f"Predicted Category: {prediction}")

                    if hasattr(classifier, "predict_proba"):
                        probabilities = classifier.predict_proba(features)[0]
                        st.metric(
                            "Prediction Confidence",
                            f"{max(probabilities) * 100:.2f}%"
                        )
                        st.caption(
                            "Confidence is the classifier's estimated probability, "
                            "not a guarantee of correctness."
                        )
                else:
                    st.warning(
                        "Classification skipped because OCR returned no text."
                    )

        except Exception as error:
            st.error(f"Processing failed: {error}")
            st.info(
                "Check that both trained model files are present "
                "in the Models folder and dependencies are installed."
            )

st.divider()
st.caption(
    "DocuMind AI | Transformer-based OCR + Machine Learning Classification"
)
