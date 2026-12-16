"""A run in four train calls of one process, as a study's segments: a
fresh call, then three resumed calls of the same length, the run's horizon
fixed (total_timesteps) so its replay keeps its size. Prints how many
programs each call compiled, as JSON: the persistent cache's misses (Ajax
caches every compile, ajax._compile_cache). The second resume, the first
from a resumed state, compiles a few again (2 on Pendulum, 2026-12-16);
the third repeats it exactly. Run with AJAX_JAX_COMPILE_CACHE_DIR set to an empty
folder: a warm cache would answer the second call with programs another
process compiled, as a Warp run's fresh process repeats its call_ids.

usage: python -m tests.gpu.repeated_call pendulum|warp
"""

import json
import sys

import jax

MISSES = "/jax/compilation_cache/cache_misses"


def main(env_name: str) -> None:
    from tests.gpu.test_smoke import tiny_sac, warp_hopper

    compiled: list[str] = []
    jax.monitoring.register_event_listener(
        lambda event, **_: compiled.append(event) if event == MISSES else None
    )
    agent = tiny_sac(warp_hopper() if env_name == "warp" else "Pendulum-v1")
    counts, state = [], None
    for _ in range(4):
        before = len(compiled)
        state, _ = agent.train(
            seed=[0, 1],
            n_timesteps=32,
            total_timesteps=128,
            logging_config=None,
            initial_state=state,
        )
        counts.append(len(compiled) - before)
    print(
        json.dumps(
            dict(
                zip(
                    ["fresh", "resumed", "from_resumed", "repeated"],
                    counts,
                    strict=True,
                )
            )
        )
    )


if __name__ == "__main__":
    main(sys.argv[1])
