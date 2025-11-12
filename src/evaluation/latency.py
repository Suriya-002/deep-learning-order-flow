"""Latency profiling for production deployment."""

import time
import numpy as np
import torch


def profile_model(model, input_shape, n_warmup=10, n_runs=100, device='cpu'):
    model.to(device).eval()
    x = torch.randn(*input_shape).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(x)

    # Profile
    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            start = time.perf_counter()
            _ = model(x)
            times.append((time.perf_counter() - start) * 1000)

    return {
        'mean_ms': np.mean(times),
        'p50_ms': np.percentile(times, 50),
        'p95_ms': np.percentile(times, 95),
        'p99_ms': np.percentile(times, 99),
        'std_ms': np.std(times)
    }
