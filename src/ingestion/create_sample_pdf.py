"""Generate a multi-page system architecture specification PDF for RAG ingestion testing."""

from pathlib import Path
import fitz  # PyMuPDF


PAGES = [
    (
        "System Architecture Specification - Page 1: Service Topology",
        [
            "1. Core Service Topology",
            "",
            "The platform follows a multi-tier microservice architecture deployed on Kubernetes:",
            "  - Edge API Gateway (Envoy): Terminates TLS, enforces rate limits, routes /v1/payments.",
            "  - Auth Middleware Service (Node.js): Validates JWT bearer tokens and HMAC webhook signatures.",
            "  - Payment Service (Node.js): Processes payment intents, interacts with Redis and PostgreSQL.",
            "  - Webhook Dispatcher (Python): Async worker consuming Kafka events for partner callbacks.",
            "",
            "Environment Isolation:",
            "  - Production (prod): Namespace 'payments-prod', TLS-enforced Redis cluster, 6-12 replicas.",
            "  - Staging (staging): Namespace 'payments-staging', single-node Redis, 2 replicas.",
            "",
            "Traffic Flow:",
            "  Client -> Envoy Gateway -> Auth Middleware -> Payment Service -> Redis / Postgres Primary.",
        ],
    ),
    (
        "System Architecture Specification - Page 2: Failover & Resilience",
        [
            "2. Failover & High-Availability Specifications",
            "",
            "Database & Cache Failover:",
            "  - PostgreSQL Primary (us-east-1a) replicates synchronously to Standby (us-east-1b).",
            "  - Automatic failover via Patroni completes within 15 seconds (RTO <= 15s, RPO = 0).",
            "  - Redis Sentinel monitors primary health; quorum=2 triggers promotion on 5s heartbeat loss.",
            "",
            "Circuit Breaking & Error Handling:",
            "  - Envoy returns HTTP 502 (ECONNRESET_502) if upstream Payment Service resets TCP sockets.",
            "  - Connection pools must enforce maxSockets=100 and idleTimeoutMillis=30000 to prevent leaks.",
            "  - Pod memory limits are set to 6Gi in prod with NODE_OPTIONS='--max-old-space-size=4096'.",
        ],
    ),
    (
        "System Architecture Specification - Page 3: Observability & Escalation",
        [
            "3. Observability, SLOs & Incident Escalation",
            "",
            "Service Level Objectives (SLOs):",
            "  - Payment API Availability: 99.95% monthly.",
            "  - p99 Latency: < 450ms for payment intent creation.",
            "",
            "Alerting & Escalation Matrix:",
            "  - PagerDuty Sev-1: Triggered when ECONNRESET_502 rate > 1% for 2 consecutive minutes.",
            "  - PagerDuty Sev-2: Triggered when pod OOMKilled events > 2 in 10 minutes.",
            "  - Primary On-Call: @oncall-payments; Secondary Escalation: @platform-infra.",
        ],
    ),
]


def create_sample_pdf(output_path: Path) -> None:
    """Create a multi-page PDF document at output_path using PyMuPDF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for title, lines in PAGES:
        page = doc.new_page()
        y = 56
        page.insert_text((50, y), title, fontsize=15, fontname="helv")
        y += 28
        for line in lines:
            page.insert_text((50, y), line, fontsize=10.5, fontname="helv")
            y += 18
    doc.save(output_path)
    doc.close()


if __name__ == "__main__":
    target = Path(__file__).resolve().parents[2] / "data" / "docs" / "system_architecture_spec.pdf"
    create_sample_pdf(target)
    print(f"Generated {target}")
