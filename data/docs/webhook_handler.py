"""Webhook signature verification and event dispatch handler."""

import hashlib
import hmac
import json
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

MAX_TIMESTAMP_SKEW_SECONDS = 300


class WebhookVerificationError(Exception):
    """Raised when a webhook signature or timestamp fails validation."""


def verifyWebhookSignature(
    payload: bytes,
    signature_header: str,
    secret: str,
    tolerance_seconds: int = MAX_TIMESTAMP_SKEW_SECONDS,
) -> bool:
    """Verify HMAC-SHA256 webhook signature with replay-attack protection.

    Expected header format: ``t=<unix_ts>,v1=<hex_hmac>``
    """
    if not signature_header or not secret:
        raise WebhookVerificationError("Missing signature header or signing secret.")

    parts: dict[str, str] = {}
    for item in signature_header.split(","):
        if "=" in item:
            key, value = item.split("=", 1)
            parts[key.strip()] = value.strip()

    timestamp_str = parts.get("t")
    provided_sig = parts.get("v1")
    if not timestamp_str or not provided_sig:
        raise WebhookVerificationError("Malformed signature header; expected t and v1.")

    try:
        timestamp = int(timestamp_str)
    except ValueError as exc:
        raise WebhookVerificationError("Invalid webhook timestamp.") from exc

    if abs(time.time() - timestamp) > tolerance_seconds:
        raise WebhookVerificationError("Webhook timestamp outside allowed tolerance window.")

    signed_payload = f"{timestamp}.{payload.decode('utf-8')}".encode("utf-8")
    expected_sig = hmac.new(
        secret.encode("utf-8"),
        signed_payload,
        hashlib.sha256,
    ).hexdigest()

    if not hmac.compare_digest(expected_sig, provided_sig):
        raise WebhookVerificationError("Webhook HMAC signature mismatch.")

    return True


def handle_webhook_event(raw_body: bytes, signature_header: str, secret: str) -> dict[str, Any]:
    """Validate and parse an incoming payment webhook event."""
    try:
        verifyWebhookSignature(raw_body, signature_header, secret)
        event = json.loads(raw_body.decode("utf-8"))
        event_type = event.get("type", "unknown")
        logger.info("Processed verified webhook event: %s", event_type)
        return {"status": "accepted", "event_type": event_type}
    except WebhookVerificationError as exc:
        logger.warning("Webhook rejected: %s", exc)
        return {"status": "rejected", "error": str(exc)}
    except json.JSONDecodeError as exc:
        logger.error("Invalid JSON payload in webhook: %s", exc)
        return {"status": "error", "error": "Malformed JSON payload"}
