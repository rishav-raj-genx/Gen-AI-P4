# Payment Service Incident Runbook

## Overview
This runbook covers triage, diagnosis, and remediation for `payment-service` across **production (`prod`)** and **staging (`staging`)** environments.

---

## Error Code: `ECONNRESET_502`

### Symptoms
- Upstream API Gateway returns HTTP `502 Bad Gateway` with internal code `ECONNRESET_502`.
- Payment intent confirmation and webhook dispatch latencies spike above 15s before connection reset.
- Kubernetes pod events show exit code `137` (`OOMKilled`).

### Root Cause
**`OOMKilled due to Redis connection leak`**: Unbounded Redis client connections are opened during retry storms when the payment gateway times out, exhausting container memory limits and causing the kernel OOM killer to terminate the pod mid-request (`ECONNRESET_502`).

---

## Environment: `prod` (Production)

> **CRITICAL:** Production changes require an active incident ticket (`INC-XXXX`) and `@oncall-payments` approval. Never run staging flush commands against `prod`.

### Diagnostics (`prod`)
```bash
# Inspect pod restarts and OOMKilled status in prod
kubectl get pods -n payments-prod -l app=payment-service -o wide

# Tail error logs for ECONNRESET_502 in prod
kubectl logs -n payments-prod deploy/payment-service --tail=200 | grep "ECONNRESET_502"

# Check active Redis client connections on prod primary
redis-cli -h redis-prod.internal -p 6379 --tls CLIENT LIST | wc -l
```

### Remediation (`prod`)
```bash
# 1. Perform a controlled rolling restart to clear leaked Redis sockets without dropping traffic
kubectl rollout restart deployment/payment-service -n payments-prod

# 2. Verify rollout health and readiness probes
kubectl rollout status deployment/payment-service -n payments-prod --timeout=180s

# 3. Temporarily scale replicas if queue depth exceeds 5,000
kubectl scale deployment/payment-service -n payments-prod --replicas=12
```

---

## Environment: `staging` (Staging)

> **NOTE:** `staging` uses shared Redis instances with lower memory caps (512Mi) and relaxed rate limits.

### Diagnostics (`staging`)
```bash
# Inspect pod restarts and OOMKilled status in staging
kubectl get pods -n payments-staging -l app=payment-service -o wide

# Tail error logs for ECONNRESET_502 in staging
kubectl logs -n payments-staging deploy/payment-service --tail=200 | grep "ECONNRESET_502"

# Check active Redis client connections on staging
redis-cli -h redis-staging.internal -p 6379 CLIENT LIST | wc -l
```

### Remediation (`staging`)
```bash
# 1. Force delete pods to reset immediately in staging
kubectl delete pods -n payments-staging -l app=payment-service --force --grace-period=0

# 2. Flush staging Redis idle connections if leak persists during load testing
redis-cli -h redis-staging.internal -p 6379 CLIENT KILL TYPE normal
```
