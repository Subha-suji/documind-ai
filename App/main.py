
from pathlib import Path
import io
import re

import joblib
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from transformers import TrOCRProcessor, VisionEncoderDecoderModel


# ==================================================
# 1. PROJECT PATHS AND API CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "Models"

app = FastAPI(
    title="DocuMind AI",
    description="Transformer-based OCR and document classification API",
    version="1.1.0",
)


# ==================================================
# 2. DEVICE CONFIGURATION
# ==================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==================================================
# 3. LOAD CLASSIFICATION MODELS
# ==================================================

try:
    vectorizer = joblib.load(
        MODELS_DIR / "tfidf_vectorizer.joblib"
    )
    classifier = joblib.load(
        MODELS_DIR / "document_classifier.joblib"
    )
except Exception as exc:
    raise RuntimeError(
        f"Failed to load classification models: {type(exc).__name__}"
    ) from exc


# ==================================================
# 4. LOAD TRANSFORMER OCR MODEL
# ==================================================

OCR_MODEL_NAME = "microsoft/trocr-base-printed"

try:
    processor = TrOCRProcessor.from_pretrained(OCR_MODEL_NAME)

    ocr_model = VisionEncoderDecoderModel.from_pretrained(
        OCR_MODEL_NAME
    )

    ocr_model.to(device)
    ocr_model.eval()

except Exception as exc:
    raise RuntimeError(
        f"Failed to load OCR model: {type(exc).__name__}"
    ) from exc


# ==================================================
# 5. TEXT-LINE SEGMENTATION
# ==================================================

def segment_text_lines(image: Image.Image) -> list[Image.Image]:
    """
    Detect approximate horizontal text bands using grayscale
    pixel projections.

    This is a lightweight baseline, not a general-purpose
    document layout detection model.
    """

    gray = ImageOps.grayscale(image)
    gray_array = np.asarray(gray)

    height, width = gray_array.shape

    # Avoid excessive processing on very large uploads.
    # Preserve the original aspect ratio.
    max_dimension = 2400

    if max(height, width) > max_dimension:
        scale = max_dimension / max(height, width)

        gray = gray.resize(
            (
                max(1, int(width * scale)),
                max(1, int(height * scale)),
            ),
            Image.Resampling.LANCZOS,
        )

        gray_array = np.asarray(gray)
        height, width = gray_array.shape

    # Identify dark pixels that may belong to printed text.
    dark_pixels = gray_array < 190

    # Count dark pixels in each row.
    row_counts = dark_pixels.sum(axis=1)

    # Ignore rows containing only a few isolated dark pixels.
    active_threshold = max(3, int(width * 0.005))
    active_rows = row_counts >= active_threshold

    # Join nearby active rows into horizontal bands.
    row_indices = np.flatnonzero(active_rows)

    if len(row_indices) == 0:
        return []

    groups = []
    start = previous = int(row_indices[0])

    max_gap = max(2, int(height * 0.008))

    for row in row_indices[1:]:
        row = int(row)

        if row - previous > max_gap + 1:
            groups.append((start, previous + 1))
            start = row

        previous = row

    groups.append((start, previous + 1))

    # Join adjacent bands when the gap is small.
    # Filter very short bands to reduce noise.
    min_line_height = max(4, int(height * 0.004))

    valid_groups = [
        (top, bottom)
        for top, bottom in groups
        if bottom - top >= min_line_height
    ]

    if not valid_groups:
        return []

    # Add vertical padding to each detected band.
    padding = max(3, int(height * 0.005))
    line_images = []

    for top, bottom in valid_groups:
        top = max(0, top - padding)
        bottom = min(height, bottom + padding)

        # Crop the horizontal band.
        line_mask = dark_pixels[top:bottom, :]

        # Find the horizontal extent of dark pixels.
        column_indices = np.flatnonzero(line_mask.any(axis=0))

        if len(column_indices) == 0:
            continue

        left = max(0, int(column_indices[0]) - padding)
        right = min(width, int(column_indices[-1]) + padding + 1)

        if right <= left:
            continue

        crop = gray.crop((left, top, right, bottom)).convert("RGB")

        # Skip extremely narrow noise regions.
        if crop.width < 12 or crop.height < 4:
            continue

        line_images.append(crop)

    # Prevent extremely large numbers of crops from exhausting
    # CPU time and memory. This is a practical prototype limit.
    return line_images[:60]


# ==================================================
# 6. OCR TEXT EXTRACTION
# ==================================================

def recognize_text(image: Image.Image) -> str:
    """
    Recognize detected text lines individually using TrOCR.
    Fall back to full-image OCR if line segmentation fails.
    """

    line_images = segment_text_lines(image)

    # Fallback: TrOCR can still attempt the original image.
    # This fallback is not guaranteed to recognize full pages well.
    images_to_process = line_images if line_images else [image]

    recognized_lines = []

    for line_image in images_to_process:
        pixel_values = processor(
            images=line_image,
            return_tensors="pt",
        ).pixel_values.to(device)

        with torch.inference_mode():
            generated_ids = ocr_model.generate(
                pixel_values,
                max_new_tokens=64,
                num_beams=2,
            )

        text = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
        )[0].strip()

        if text:
            recognized_lines.append(text)

    return "\n".join(recognized_lines).strip()


# ==================================================
# 7. HOME ENDPOINT
# ==================================================

@app.get("/")
def home():
    return {
        "project": "DocuMind AI",
        "message": "Document Intelligence API is running",
        "status": "ready",
    }


# ==================================================
# 8. HEALTH ENDPOINT
# ==================================================

@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(device),
        "classifier_loaded": (
            vectorizer is not None and classifier is not None
        ),
        "ocr_model_loaded": (
            processor is not None and ocr_model is not None
        ),
    }


# ==================================================
# 9. DOCUMENT PREDICTION ENDPOINT
# ==================================================

@app.post("/predict")
async def predict_document(file: UploadFile = File(...)):

    if (
        not file.content_type
        or not file.content_type.startswith("image/")
    ):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file.",
        )

    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(
                status_code=400,
                detail="The uploaded file is empty.",
            )

        # Protect the endpoint from unreasonably large uploads.
        if len(image_bytes) > 15 * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail="Image exceeds the 15 MB upload limit.",
            )

        image = Image.open(
            io.BytesIO(image_bytes)
        )

        # Apply EXIF orientation and normalize color mode.
        image = ImageOps.exif_transpose(image).convert("RGB")

    except HTTPException:
        raise

    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not a readable image.",
        )

    finally:
        await file.close()

    # ---------------- OCR ----------------

    try:
        extracted_text = recognize_text(image)

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"OCR processing failed: {type(exc).__name__}",
        ) from exc

    # ---------------- TEXT VALIDATION ----------------

    normalized_text = re.sub(
        r"\s+",
        " ",
        extracted_text,
    ).strip()

    word_count = len(normalized_text.split())

    if word_count < 5:
        return {
            "filename": file.filename,
            "extracted_text": extracted_text,
            "predicted_category": None,
            "confidence": None,
            "warning": (
                "OCR extracted insufficient text for reliable "
                "classification. Review the image or OCR output."
            ),
        }

    # ---------------- CLASSIFICATION ----------------

    try:
        text_features = vectorizer.transform([normalized_text])

        probabilities = classifier.predict_proba(
            text_features
        )[0]

        predicted_index = int(np.argmax(probabilities))

        predicted_category = str(
            classifier.classes_[predicted_index]
        )

        confidence = float(probabilities[predicted_index])

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Classification failed: {type(exc).__name__}",
        ) from exc

    # ---------------- API RESPONSE ----------------

    return {
        "filename": file.filename,
        "extracted_text": extracted_text,
        "predicted_category": predicted_category,
        "confidence": round(confidence, 4),
        "warning": None,
    }
