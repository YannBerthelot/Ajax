"""What a train call cost: its wall time and the memory it reached, for
sizing the next job (ActorCritic.run_stats)."""

from __future__ import annotations

import inspect
import sys
import time
from functools import wraps
from typing import Any, Callable, Optional

import jax


def peak_host_gb() -> Optional[float]:
    """The most host memory the process has held, in GB; None where the
    platform does not say (Windows has no resource module)."""
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Bytes on macOS, kilobytes on Linux (getrusage(2)).
    return peak / (2**30 if sys.platform == "darwin" else 2**20)


def peak_device_gb() -> Optional[float]:
    """The most memory JAX has held on its default device, in GB; None on a
    device that keeps no such count (the CPU)."""
    stats = jax.devices()[0].memory_stats() or {}
    peak = stats.get("peak_bytes_in_use")
    return None if peak is None else peak / 2**30


def records_run_stats(train: Callable) -> Callable:
    """train, an agent's method, leaving on the agent what the call cost
    (run_stats): seconds, its wall time, compilation and evaluations
    included; steps, the env steps it trained, summed over its runs;
    seconds_per_step (None for a call of no step); and the process's memory peaks so far, peak_host_gb
    and peak_device_gb. A call that raises leaves the earlier stats."""
    signature = inspect.signature(train)

    @wraps(train)
    def timed(self: Any, *args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = jax.block_until_ready(train(self, *args, **kwargs))
        seconds = time.perf_counter() - start
        call = signature.bind(self, *args, **kwargs)
        call.apply_defaults()
        steps = int(call.arguments["n_timesteps"]) * max(1, len(self.members))
        self.run_stats = {
            "seconds": seconds,
            "steps": steps,
            "seconds_per_step": seconds / steps if steps else None,
            "peak_host_gb": peak_host_gb(),
            "peak_device_gb": peak_device_gb(),
        }
        return result

    return timed
