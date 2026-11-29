
import streamlit as st
import torch
import joblib

from pathlib import Path
from PIL import Image, ImageOps
from transformers import AutoProcessor, AutoModelForCausalLM


# =====================================================
# 1. APP CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="DocuMind AI",
    page_icon="📄",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

CLASSIFIER_PATH = BASE_DIR / "document_classifier.joblib"
VECTORIZER_PATH = BASE_DIR / "tfidf_vectorizer.joblib"

OCR_MODEL_NAME = "microsoft/Florence-2-base"

st.title("📄 DocuMind AI")
st.subheader("AI-Powered Document Intelligence System")

st.markdown(
    """
    Upload a document image to:
    1. Extract text using Transformer-based OCR.
    2. Preprocess the extracted text.
    3. Predict a category using the trained ML classifier.
    4. Review the prediction and its confidence.
    """
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =====================================================
# 2. LOAD OCR AND CLASSIFICATION MODELS
# =====================================================
@st.cache_resource
def load_models():
    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError(
            f"Missing classifier file: {CLASSIFIER_PATH.name}"
        )

    if not VECTORIZER_PATH.exists():
        raise FileNotFoundError(
            f"Missing vectorizer file: {VECTORIZER_PATH.name}"
        )

    processor = AutoProcessor.from_pretrained(
        OCR_MODEL_NAME,
        trust_remote_code=True
    )

    ocr_model = AutoModelForCausalLM.from_pretrained(
        OCR_MODEL_NAME,
        trust_remote_code=True,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )

    ocr_model.to(DEVICE)
    ocr_model.eval()

    classifier = joblib.load(CLASSIFIER_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)

    return processor, ocr_model, classifier, vectorizer


# =====================================================
# 3. FULL-IMAGE TRANSFORMER OCR
# =====================================================
def extract_document_text(image, processor, ocr_model):
    image = ImageOps.exif_transpose(image).convert("RGB")

    # Florence-2 OCR task for text in the image
    prompt = "<OCR>"

    inputs = processor(
        text=prompt,
        images=image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in inputs.items()
    }

    with torch.inference_mode():
        generated_ids = ocr_model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3
        )

    generated_text = processor.batch_decode(
        generated_ids,
        skip_special_tokens=False
    )[0]

    result = processor.post_process_generation(
        generated_text,
        task=prompt,
        image_size=(image.width, image.height)
    )

    extracted_text = result.get("<OCR>", "")

    if isinstance(extracted_text, list):
        extracted_text = " ".join(map(str, extracted_text))

    return " ".join(str(extracted_text).split()).strip()


# =====================================================
# 4. DOCUMENT CLASSIFICATION
# =====================================================
def classify_document(text, classifier, vectorizer):
    features = vectorizer.transform([text])

    if hasattr(classifier, "predict_proba"):
        probabilities = classifier.predict_proba(features)[0]
        best_index = int(probabilities.argmax())

        prediction = str(classifier.classes_[best_index])
        confidence = float(probabilities[best_index])

        return prediction, confidence

    prediction = str(classifier.predict(features)[0])
    return prediction, None


# =====================================================
# 5. UPLOAD DOCUMENT
# =====================================================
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

        st.caption(
            f"Image dimensions: {image.width} × {image.height}"
        )

        if st.button("Extract Text & Classify", type="primary"):
            try:
                with st.spinner(
                    "Loading Transformer model and processing document..."
                ):
                    processor, ocr_model, classifier, vectorizer = (
                        load_models()
                    )

                    extracted_text = extract_document_text(
                        image,
                        processor,
                        ocr_model
                    )

                # -----------------------------------------
                # 6. SHOW OCR OUTPUT
                # -----------------------------------------
                st.header("1. Extracted Text")

                if extracted_text:
                    st.text_area(
                        "OCR Output",
                        value=extracted_text,
                        height=220
                    )

                    st.caption(
                        f"Extracted characters: {len(extracted_text)}"
                    )
                else:
                    st.warning(
                        "No text was detected. Try a clearer image "
                        "or a higher-resolution scan."
                    )

                # -----------------------------------------
                # 7. CLASSIFICATION
                # -----------------------------------------
                st.header("2. Document Classification")

                if len(extracted_text) < 10:
                    st.warning(
                        "Insufficient OCR text. Classification was skipped "
                        "to avoid an unreliable prediction."
                    )

                else:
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

                        if confidence < 0.60:
                            st.warning(
                                f"Low-confidence prediction: {prediction}. "
                                "Manual verification is recommended."
                            )
                        else:
                            st.success(
                                f"Predicted Category: {prediction}"
                            )
                    else:
                        st.info(f"Predicted Category: {prediction}")

                    if hasattr(classifier, "classes_"):
                        with st.expander(
                            "View classifier's supported categories"
                        ):
                            st.write(
                                [
                                    str(label)
                                    for label in classifier.classes_
                                ]
                            )

                    st.caption(
                        "The classifier predicts from OCR text. "
                        "Its output depends on the quality and correctness "
                        "of its training data and labels."
                    )

            except Exception as error:
                st.error(f"Document processing failed: {error}")

                st.info(
                    "Check the application logs for model-loading, "
                    "dependency, or memory errors."
                )

    except Exception as error:
        st.error(f"Could not open the uploaded image: {error}")


# =====================================================
# 8. FOOTER
# =====================================================
st.divider()

st.caption(
    "DocuMind AI | Transformer OCR + Text Preprocessing "
    "+ Machine Learning Classification"
)
