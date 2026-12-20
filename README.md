
# Edge Document AI SDK

An offline-first, modular document intelligence framework designed for edge applications. It provides document classification, verification, structured information extraction and validation through a standardized processing pipeline.

## Overview

Edge Document AI SDK is designed to integrate with applications running on different operating systems and edge devices.

The SDK receives standardized OCR output from an external OCR router and performs document intelligence operations independently of the OCR engine.

The application identifies the device, and the external router selects an appropriate OCR engine from the engines already installed on that device.

The SDK does not manage device identification, OCR engine selection or OCR engine installation.

## Architecture

```text
Application / Device
        |
        v
External OCR Router
        |
        v
Selected Installed OCR Engine
        |
        v
OCR Text and Metadata
        |
        v
Standardized OCRResult
        |
        v
Edge Document AI SDK
        |
        v
Document Classification
        |
        v
Expected Document Verification
        |
        v
Structured Information Extraction
        |
        v
Required Field Validation
        |
        v
Standardized DocumentResult
```

## Core Features

- OCR-engine-independent processing pipeline
- Modular document classification
- Expected document type verification
- Configurable required fields
- Structured information extraction
- Strict extraction completeness validation
- Standardized input and output schemas
- Custom exception handling
- Optional Tesseract OCR integration
- Offline-first edge processing architecture

## Project Structure

```text
edge-document-ai-sdk/
├── benchmarks/
├── dist/
├── examples/
├── src/
│   └── edge_document_ai/
│       ├── classification/
│       │   └── manager.py
│       ├── configuration/
│       │   └── manager.py
│       ├── core/
│       │   ├── interfaces.py
│       │   └── pipeline.py
│       ├── exceptions/
│       │   └── errors.py
│       ├── extraction/
│       │   └── manager.py
│       ├── ocr/
│       │   ├── manager.py
│       │   └── tesseract_provider.py
│       ├── plugins/
│       ├── schemas/
│       │   └── document.py
│       ├── verification/
│       │   └── validator.py
│       └── __init__.py
├── tests/
├── pyproject.toml
└── README.md
```

## Requirements

- Python 3.10 or later
- pip

Tesseract is an optional integration and requires a separate system installation.

## Installation

Install the core SDK:

```bash
pip install .
```

Recommended installation with standard dependencies:

```bash
pip install ".[standard]"
```

Install specific optional integrations when needed:

```bash
pip install ".[tesseract]"
pip install ".[paddleocr]"
pip install ".[classification]"
pip install ".[minilm]"
pip install ".[mobilenet]"
```

Install development dependencies:

```bash
pip install ".[dev]"
```

Tesseract also requires a separate system-level installation.

## Core Components

### 1. Classification Manager

Manages document classification components.

Responsibilities:

- Register classifiers
- Retrieve registered classifiers
- Execute classification
- Validate classifier output
- Handle model execution errors

A classifier must implement the `DocumentClassifier` interface.

Expected output:

```python
{
    "document_type": "aadhaar",
    "confidence": 0.98
}
```

### 2. Configuration Manager

Manages document-specific required fields.

Required fields are configurable rather than hardcoded into the SDK.

Example:

```python
sdk.configuration_manager.register(
    "aadhaar",
    ["uid", "name", "dob"]
)

sdk.configuration_manager.register(
    "pan",
    ["pan_number", "name", "dob"]
)
```

### 3. Document Verification

Compares the detected document type against the expected document type supplied by the application.

Possible outcomes:

- Matching document: Continue processing.
- Mismatched document: Reject the document.
- Failed classification: Reject the document.

### 4. Extraction Manager

Manages information extraction components.

Responsibilities:

- Register extractors
- Retrieve registered extractors
- Execute extraction
- Validate extracted output
- Handle model execution errors

An extractor must implement the `InformationExtractor` interface.

### 5. OCR Integration

The main SDK pipeline accepts an `OCRResult` object.

OCR engines are selected and executed by the external OCR router.

The SDK consumes the standardized OCR result without depending on a particular OCR engine.

An optional Tesseract provider is included for local testing.

### 6. Validation Layer

Checks whether all configured required fields have been extracted.

A document is rejected if any required field is missing or empty.

The SDK does not return partial success.

### 7. Pipeline Orchestration

The `DocumentAI` class coordinates the complete processing workflow:

1. Receive OCR results.
2. Validate input.
3. Classify the document.
4. Verify the expected document type.
5. Retrieve document-specific configuration.
6. Extract structured information.
7. Validate required fields.
8. Return a standardized result.

## Integration Guide

### Step 1: Import the SDK

```python
from edge_document_ai import (
    DocumentAI,
    OCRResult,
    DocumentClassifier,
    InformationExtractor
)
```

### Step 2: Implement a Classifier

```python
class MyClassifier(DocumentClassifier):

    def classify(self, text: str) -> dict:
        return {
            "document_type": "aadhaar",
            "confidence": 0.98
        }
```

### Step 3: Implement an Extractor

```python
class MyExtractor(InformationExtractor):

    def extract(self, text: str, document_type: str) -> dict:
        return {
            "uid": "XXXX XXXX XXXX",
            "name": "Rahul Sharma",
            "dob": "01-01-2000"
        }
```

### Step 4: Initialize the SDK

```python
sdk = DocumentAI()
```

### Step 5: Register Components

```python
sdk.classification_manager.register(
    "default_classifier",
    MyClassifier()
)

sdk.extraction_manager.register(
    "default_extractor",
    MyExtractor()
)
```

### Step 6: Configure Required Fields

```python
sdk.configuration_manager.register(
    "aadhaar",
    ["uid", "name", "dob"]
)
```

### Step 7: Supply OCR Results

The application or external OCR router supplies the extracted text and metadata.

```python
ocr_result = OCRResult(
    engine="external_engine",
    full_text="Aadhaar Number: XXXX XXXX XXXX",
    regions=[],
    language="eng",
    processing_time_ms=250
)
```

### Step 8: Process the Document

```python
result = sdk.process(
    ocr_result=ocr_result,
    expected_document="aadhaar",
    classifier="default_classifier",
    extractor="default_extractor"
)
```

### Step 9: Access the Result

```python
response = result.to_dict()

print(response)
```

## Standardized Output

The SDK returns a `DocumentResult` containing:

| Field | Description |
|---|---|
| status | Processing status |
| expected_document | Expected document type |
| detected_document | Classified document type |
| document_match | Whether the document types match |
| reason | Rejection reason, if applicable |
| classification_confidence | Classification confidence |
| fields | Extracted information |
| missing_fields | Required fields not extracted |
| ocr_result | Original OCR result and metadata |
| message | Processing message |

### Processing Status

**Success**

Returned when:

- The document matches the expected type.
- All configured required fields are extracted.

**Rejected**

Returned when:

- The uploaded document does not match the expected type.
- Classification fails.
- Required information cannot be extracted completely.

### Rejection Reasons

| Reason | Description |
|---|---|
| `document_mismatch` | Uploaded document is not the expected type |
| `classification_failed` | Document classification could not be completed |
| `extraction_incomplete` | One or more required fields are missing |

## Error Handling

The SDK defines custom exceptions:

- `EdgeDocumentAIError`
- `ComponentNotFoundError`
- `ModelExecutionError`
- `InvalidModelOutputError`
- `InvalidInputError`

These provide structured error handling for invalid inputs, missing components, model failures and invalid model outputs.

## Development and Testing

Run the test suite:

```bash
python -m pytest -v
```

Build the package:

```bash
python -m build
```

Generated distribution files are available in the `dist/` directory.

## Current Development Status

Implemented:

- Core SDK interfaces
- OCR result schema
- Classification manager
- Configuration manager
- Document verification
- Extraction manager
- Validation and pipeline orchestration
- Standardized document result
- Custom exception handling
- Initial Python package distribution
- Unit and integration tests

Future development:

- Production ML model integration
- Improved classification and extraction accuracy
- Native platform adapters
- Android integration
- iOS integration
- Windows integration
- macOS integration
- Linux integration
- Cross-platform SDK packaging
- Performance and memory optimization

## Design Principles

- Offline-first processing
- Edge-device execution
- OCR-engine independence
- Modular and replaceable components
- Configurable document requirements
- Cross-platform integration
- Minimal vendor lock-in
- Consistent input and output contracts

## License

Proprietary. All rights reserved.
