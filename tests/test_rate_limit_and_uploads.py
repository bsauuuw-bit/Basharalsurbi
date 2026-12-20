import pytest
from fastapi import HTTPException
from app.core.rate_limit import InMemoryRateLimiter
from app.routers.conversations import MAX_IMAGE_UPLOAD_BYTES, MAX_UPLOAD_BYTES, _validate_document_bytes, _validate_image_bytes

def test_rate_limiter_enforces_limit_and_retry_after():
    rl = InMemoryRateLimiter(cleanup_interval_seconds=60, max_keys=100)
    rl.check("user:1", limit=2, window_seconds=60)
    rl.check("user:1", limit=2, window_seconds=60)
    with pytest.raises(HTTPException) as exc_info:
        rl.check("user:1", limit=2, window_seconds=60)
    assert exc_info.value.status_code == 429
    assert "Retry-After" in (exc_info.value.headers or {})

def test_rate_limiter_enforces_max_keys():
    rl = InMemoryRateLimiter(cleanup_interval_seconds=120, max_keys=5)
    for i in range(20):
        rl.check(f"key:{i}", limit=2, window_seconds=60)
    assert len(rl._buckets) == 5

def test_validate_image_bytes_valid_png():
    assert _validate_image_bytes(".png", b"\x89PNG\r\n\x1a\n" + b"\x00" * 32) == "image/png"

def test_validate_image_bytes_rejects_mismatched_extension():
    with pytest.raises(HTTPException) as exc_info:
        _validate_image_bytes(".jpg", b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    assert exc_info.value.status_code == 400

def test_validate_image_bytes_rejects_empty_and_oversized():
    with pytest.raises(HTTPException) as exc_empty:
        _validate_image_bytes(".png", b"")
    assert exc_empty.value.status_code == 422
    with pytest.raises(HTTPException) as exc_size:
        _validate_image_bytes(".png", b"\x89PNG\r\n\x1a\n" + b"\x00" * MAX_IMAGE_UPLOAD_BYTES)
    assert exc_size.value.status_code == 413

def test_validate_document_bytes_pdf_and_docx():
    _validate_document_bytes(".pdf", b"%PDF-1.7 sample content")
    _validate_document_bytes(".docx", b"PK\x03\x04 sample content")
    with pytest.raises(HTTPException) as exc_pdf:
        _validate_document_bytes(".pdf", b"NOT-A-PDF")
    assert exc_pdf.value.status_code == 400

def test_validate_document_bytes_rejects_binary_text_and_oversized():
    with pytest.raises(HTTPException) as exc_bin:
        _validate_document_bytes(".txt", b"hello\x00world")
    assert exc_bin.value.status_code == 400
    with pytest.raises(HTTPException) as exc_size:
        _validate_document_bytes(".txt", b"a" * (MAX_UPLOAD_BYTES + 1))
    assert exc_size.value.status_code == 413
