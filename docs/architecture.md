# System Architecture

> Export the diagram below to PNG (e.g., via Mermaid Live Editor or `mmdc -i docs/architecture.md -o docs/architecture.png`) for submission.

```mermaid
flowchart TD
    Upload["Client POST /extract (Multipart Upload)"] --> ValidateFile["Ingest & File Validation (app/ingest.py)"]

    ValidateFile -->|"0 bytes"| Err400["HTTP 400: Empty upload"]
    ValidateFile -->|"> 5 MB"| Err413["HTTP 413: File too large"]
    ValidateFile -->|"Missing %PDF magic bytes"| Err415["HTTP 415: Not a PDF"]
    ValidateFile -->|"Corrupt, encrypted, 0 or > 10 pages"| Err422["HTTP 422: Unprocessable PDF"]

    ValidateFile -->|"Valid PDF (<= 10 pages)"| Detect["Per-Page Text vs Scanned Detection (app/extract_text.py)"]

    Detect -->|">= 50 chars in text layer"| TextExtract["Extract Text in Reading Order (PyMuPDF sort=True)"]
    Detect -->|"< 50 chars in text layer"| RenderPNG["Render Page to 200 DPI PNG"]
    RenderPNG --> VisionOCR["Gemini Vision OCR Transcription (app/llm.py)"]

    VisionOCR -->|"429 / 5xx / Timeout after 2 retries"| Err503["HTTP 503: Gemini unavailable"]
    TextExtract --> Combine["Combine Page Texts & Set text_source"]
    VisionOCR --> Combine

    Combine --> LLMExtract["Gemini Structured Output (temperature=0, LLMResumeData)"]
    LLMExtract -->|"429 / 5xx / Timeout after 2 retries"| Err503

    LLMExtract --> ParseCheck{"Valid Pydantic Schema?"}
    ParseCheck -->|"No (1st failure)"| RepairCall["Single Repair Call with ValidationError"]
    RepairCall -->|"429 / 5xx / Timeout after 2 retries"| Err503
    RepairCall -->|"Still invalid JSON / schema"| Err502["HTTP 502: Invalid model output twice"]
    RepairCall -->|"Valid"| Validate["Deterministic Grounding & Field Rules (app/validate.py)"]
    ParseCheck -->|"Yes"| Validate

    Validate -->|"Quote/value missing or rule failed"| MarkInvalid["Set field status=invalid, value=null, add warning"]
    Validate -->|"Grounded & rules pass"| BuildResp["Build ExtractionResponse + Summary + JSON Log"]
    MarkInvalid --> BuildResp

    BuildResp --> Resp200["HTTP 200: Validated ExtractionResponse"]
```
