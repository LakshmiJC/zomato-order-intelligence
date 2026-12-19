"""PII masking and URL allow-list enforcement for assistant responses."""
from __future__ import annotations
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com", "www.zomato.com", "support.zomato.com"}

EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
MOBILE_RE = re.compile(r"(?<!\d)(?:\+91[-\s]?)?([6-9]\d{9})(?!\d)")
URL_RE = re.compile(r"https?://[^\s)\]>]+|www\.[^\s)\]>]+", re.I)

def _allowed_url(url: str) -> bool:
    candidate = url if url.lower().startswith(("http://", "https://")) else "https://" + url
    host = (urlparse(candidate).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)

def sanitize_response(text: str) -> str:
    result = str(text)
    result = CARD_RE.sub("[CARD REDACTED]", result)
    result = EMAIL_RE.sub("[EMAIL REDACTED]", result)
    result = MOBILE_RE.sub("[MOBILE REDACTED]", result)
    result = URL_RE.sub(lambda m: m.group(0) if _allowed_url(m.group(0)) else "[LINK REMOVED]", result)
    return result
