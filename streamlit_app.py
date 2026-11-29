
import streamlit as st
from pathlib import Path

import joblib
import torch
from PIL import Image, ImageOps
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


# --------------------------------------------------
# 1. APP CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📄",
    layout="wide"
)

st.title("📄 DocuMind AI")
st.subheader("AI-Powered Document Intelligence System")

st.write(
    "Upload a document image to extract text using Transformer-based OCR "
    "and classify it into a document category."
)

BASE_DIR = Path(__file__).resolve().parent

CLASSIFIER_PATH = BASE_DIR / "document_classifier.joblib"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.joblib"

CONFIDENCE_THRESHOLD = 0.60
MIN_TEXT_LENGTH = 10


# --------------------------------------------------
# 2. DEVICE CONFIGURATION
# --------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------
# 3. LOAD MODELS
# --------------------------------------------------
@st.cache_resource
def load_models():
    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError(
            f"Classifier not found: {CLASSIFIER_PATH}"
        )

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            f"TF-IDF vectorizer not found: {VECTORIZER_PATH}"
        )

    processor = TrOCRProcessor.from_pretrained(
        "microsoft/trocr-base-printed"
    )

    ocr_model = VisionEncoderDecoderModel.from_pretrained(
        "microsoft/trocr-base-printed"
    )

    classifier = joblib.load(CLASSIFIER_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    ocr_model.to(DEVICE)
    ocr_model.eval()

    return processor, ocr_model, classifier, vectorizer


# --------------------------------------------------
# 4. OCR TEXT EXTRACTION
# --------------------------------------------------
def extract_text(image, processor, ocr_model):
    image = ImageOps.exif_transpose(image).convert("RGB")

    pixel_values = processor(
        images=image,
        return_tensors="pt"
    ).pixel_values.to(DEVICE)

    with torch.inference_mode():
        generated_ids = ocr_model.generate(
            pixel_values,
            max_new_tokens=256
        )

    extracted_text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=True
    )[0]

    return " ".join(extracted_text.split()).strip()


# --------------------------------------------------
# 5. DOCUMENT CLASSIFICATION
# --------------------------------------------------
def classify_document(text, classifier, vectorizer):
    features = vectorizer.transform([text])

    if hasattr(classifier, "predict_proba"):
        probabilities = classifier.predict_proba(features)[0]
        best_index = int(probabilities.argmax())

        prediction = classifier.classes_[best_index]
        confidence = float(probabilities[best_index])

        return prediction, confidence

    # Fallback for classifiers without predict_proba
    prediction = classifier.predict(features)[0]

    return prediction, None


# --------------------------------------------------
# 6. FILE UPLOAD
# --------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload a document image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        image = ImageOps.exif_transpose(image).convert("RGB")

        st.image(
            image,
            caption="Uploaded document",
            use_container_width=True
        )

        if st.button("Extract Text & Classify", type="primary"):
            try:
                with st.spinner(
                    "Loading AI models and analyzing the document..."
                ):
                    processor, ocr_model, classifier, vectorizer = (
                        load_models()
                    )

                    extracted_text = extract_text(
                        image,
                        processor,
                        ocr_model
                    )

                # ------------------------------------------
                # 7. DISPLAY OCR OUTPUT
                # ------------------------------------------
                st.subheader("1. Extracted Text")

                st.text_area(
                    "OCR Output",
                    value=extracted_text,
                    height=180
                )

                if not extracted_text:
                    st.error(
                        "No text was extracted. Try a clearer, "
                        "higher-resolution image."
                    )

                elif len(extracted_text) < MIN_TEXT_LENGTH:
                    st.warning(
                        "The extracted text is too short for a reliable "
                        "classification. Try a clearer image."
                    )

                else:
                    # --------------------------------------
                    # 8. CLASSIFICATION
                    # --------------------------------------
                    st.subheader("2. Document Classification")

                    prediction, confidence = classify_document(
                        extracted_text,
                        classifier,
                        vectorizer
                    )

                    if confidence is not None:
                        st.metric(
                            "Prediction Confidence",
                            f"{confidence:.2%}"
                        )

                        if confidence < CONFIDENCE_THRESHOLD:
                            st.warning(
                                f"Low-confidence prediction: {prediction}. "
                                "Please verify the category manually."
                            )
                        else:
                            st.success(
                                f"Predicted Category: {prediction}"
                            )

                        st.caption(
                            "Confidence is the classifier's estimated "
                            "probability, not a guarantee of correctness."
                        )

                    else:
                        st.info(
                            f"Predicted Category: {prediction}"
                        )

                        st.caption(
                            "This classifier does not provide prediction "
                            "probabilities."
                        )

                    # --------------------------------------
                    # 9. DISPLAY KNOWN MODEL CLASSES
                    # --------------------------------------
                    if hasattr(classifier, "classes_"):
                        with st.expander("View supported categories"):
                            st.write(
                                [
                                    str(category)
                                    for category in classifier.classes_
                                ]
                            )

            except Exception as error:
                st.error(f"Processing failed: {error}")

                st.info(
                    "Verify that both model files are present in the "
                    "repository root and that requirements.txt contains "
                    "the required dependencies."
                )

    except Exception as error:
        st.error(
            f"Could not open the uploaded image: {error}"
        )


# --------------------------------------------------
# 10. FOOTER
# --------------------------------------------------
st.divider()

st.caption(
    "DocuMind AI | Transformer-based OCR + Machine Learning Classification"
)
