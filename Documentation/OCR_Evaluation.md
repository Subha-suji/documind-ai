# DocuMind AI — OCR Module Evaluation Report

## 1. Objective

Evaluate the Transformer-based OCR component of DocuMind AI, which extracts text from document images and passes the extracted text to a document classification model through a FastAPI endpoint.

## 2. Technology Stack

- OCR model: microsoft/trocr-base-printed
- Deep learning framework: PyTorch
- Model integration: Hugging Face Transformers
- Image processing: Pillow and NumPy
- API framework: FastAPI
- Classification: TF-IDF vectorizer and trained document classifier

## 3. OCR Workflow

Document image
→ Image validation and preprocessing
→ Text-line segmentation
→ TrOCR text recognition
→ Text reconstruction
→ Text-based document classification
→ Prediction validation
→ FastAPI response

The current implementation uses image-row projections to identify candidate text lines before recognition.

## 4. Initial OCR Evaluation

The first detailed evaluation used image 92094751.png and its associated JSON annotations.

| Metric | Result |
|---|---:|
| Annotation regions | 71 |
| Ground-truth characters | 1,159 |
| OCR output characters | 827 |
| Character Error Rate (CER) | 61.35% |
| Word Error Rate (WER) | 79.90% |
| Predicted category | document |
| Classifier confidence | 0.3438 |

### Interpretation

The initial evaluation indicates substantial text-recognition errors and missing text. The predicted category did not match the expected form category.

The image was located in the form test directory, while its matching-named annotation JSON was located in the train directory. The image-annotation correspondence should be verified before treating this result as a definitive benchmark.

Additionally, sorting annotation regions by vertical and horizontal coordinates may not reproduce the true reading order of a multi-column form. Therefore, the reported CER and WER may be affected by reading-order differences.

## 5. Four-Category API Smoke Test

Four representative images were submitted to the FastAPI /predict endpoint.

| Expected category | Predicted category | Extracted characters | Runtime | Outcome |
|---|---|---:|---:|---|
| form | document | 827 | 167.46 s | Incorrect category |
| document | None | 8 | 2.70 s | Insufficient OCR text |
| invoice | invoice | 566 | 126.77 s | Correct category |
| real_life | None | 3 | 1.55 s | Insufficient OCR text |

### API observations

- All four requests returned HTTP 200.
- The invoice sample produced sufficient text for classification and was assigned the expected category.
- The form sample produced substantial text but was assigned the wrong category.
- The document and real_life samples produced insufficient text for reliable classification.
- Two samples had long response times exceeding two minutes.

The observed category match rate was 1 out of 4 samples (25%). This is a small smoke-test result, not a statistically reliable estimate of overall classification accuracy.

HTTP 200 confirms that the requests were processed by the endpoint; it does not establish OCR correctness.

## 6. Limitations

1. Recognition quality varies significantly across document images.
2. Simple row-projection segmentation may fail on complex forms, multiple columns, checkboxes, and irregular layouts.
3. The printed-text OCR model may not handle all text styles or document conditions reliably.
4. Reading-order reconstruction can affect OCR evaluation metrics.
5. CPU inference is slow for some images.
6. The four-image smoke test is too small to establish dataset-wide OCR or classification performance.
7. The OCR metrics and classification metrics measure different aspects of system performance and must not be conflated.

## 7. Recommended Improvements

- Verify image-annotation pairs and preserve the correct reading order.
- Evaluate CER and WER on multiple verified, independent images.
- Improve segmentation and text-region handling for complex layouts.
- Benchmark inference time and memory usage.
- Evaluate classification separately using verified labels.
- Consider a document-oriented OCR pipeline if the current line-based approach remains inadequate.

## 8. Conclusion

The OCR component is integrated with the FastAPI application and accepts image requests. However, the current evaluation reveals inconsistent text extraction, unreliable classification on some samples, and slow inference on certain images.

The current implementation should be described as a working prototype requiring further optimization. The available results do not support claims of high OCR accuracy or production readiness.
