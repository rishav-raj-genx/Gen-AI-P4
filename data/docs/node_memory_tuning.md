# Node.js Memory Tuning & Garbage Collection Troubleshooting

## Purpose
Guide for diagnosing V8 heap exhaustion, tuning Node.js memory flags in containerized services, and resolving garbage collection (GC) pause spikes.

## Heap Size Configuration

By default, Node.js caps the V8 old-space heap below container limits, or conversely allows V8 to grow beyond cgroup limits if misconfigured. Always align `--max-old-space-size` with ~75% of the Kubernetes container memory limit.

### Recommended `NODE_OPTIONS` Flags
For a container with `6Gi` memory limit:
```bash
export NODE_OPTIONS="--max-old-space-size=4096 --heapsnapshot-signal=SIGUSR2"
```

| Container Limit | `--max-old-space-size` | Reserved for Off-Heap / Buffers |
| --- | --- | --- |
| `2Gi` | `1536` | `512Mi` |
| `4Gi` | `3072` | `1024Mi` |
| `6Gi` | `4096` | `2048Mi` |

## Garbage Collection Troubleshooting

### Symptoms of GC Thrashing
- Event loop lag > 500ms.
- CPU usage pinned at 100% while request throughput drops.
- Repeated `Mark-Compact` pauses in GC logs.

### Enabling GC Trace Logs
Start the service with `--trace-gc` and `--trace-gc-verbose` in `staging` only (avoid in `prod` due to stdout overhead):
```bash
node --max-old-space-size=4096 --trace-gc dist/server.js
```

### Capturing a Heap Snapshot
Send `SIGUSR2` to the Node.js process when `--heapsnapshot-signal=SIGUSR2` is enabled:
```bash
kubectl exec -n payments-staging deploy/payment-service -- kill -SIGUSR2 1
```
Inspect the generated `.heapsnapshot` file in Chrome DevTools Memory tab to identify retained closures, unclosed `EventEmitter` listeners, or leaked `ioredis` client instances.
