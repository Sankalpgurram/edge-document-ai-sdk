
from importlib import import_module


_PROVIDERS = {
    "TesseractOCR": ".tesseract_provider",
    "PaddleOCREngine": ".paddleocr_provider",
    "AppleVisionOCR": ".apple_vision_provider",
    "PDFJSProvider": ".pdfjs_provider"
}

__all__ = list(_PROVIDERS)


def __getattr__(name):
    if name not in _PROVIDERS:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        )

    module = import_module(_PROVIDERS[name], __name__)
    provider = getattr(module, name)
    globals()[name] = provider

    return provider


def __dir__():
    return sorted(set(globals()) | set(__all__))
