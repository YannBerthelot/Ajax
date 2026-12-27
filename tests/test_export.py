"""ajax.export.export_policy: a trained policy as jax.export bytes.

Contract (the function's docstring and docs/guide/deploy.md): the bytes,
loaded with plain jax.export.deserialize, map a batch of observations of
any size, each of the observation space's shape, to agent.predict's actions
for seed seed_index; path also receives the bytes; a policy carrying memory
is refused. Oracle: agent.predict on the same state and observations.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import export

from ajax import PPO
from ajax.export import export_policy
from ajax.networks.memory import MemoryConfig
from tests.test_policy import NETS, build

#: The exported program holds the parameters as constants, which XLA may fold
#: and fuse apart from predict's program: the continuous actions may differ
#: in their last float32 bits (CI runs Linux x86, not macOS ARM).
RTOL = 1e-6


@pytest.mark.parametrize(("name", "obs_size"), [("SAC", 3), ("DQN", 4)])
def test_the_loaded_program_acts_as_predict_on_any_batch(name, obs_size, tmp_path):
    """Catches exporting another seed than seed_index (two seeds trained)
    or freezing the batch size at export (two batch sizes called)."""
    agent, steps = build(name)
    state, _ = agent.train(seed=[0, 1], n_timesteps=steps, logging_config=None)
    path = tmp_path / "policy.jaxexport"
    observations = jax.random.normal(jax.random.PRNGKey(0), (5, obs_size))

    written = export_policy(agent, state, path, seed_index=1)
    program = export.deserialize(bytearray(path.read_bytes()))

    assert written == path.read_bytes()
    assert program.in_avals[0].shape[1:] == (obs_size,)
    for batch in (observations, observations[:1]):
        expected = agent.predict(state, batch, seed_index=1)
        np.testing.assert_allclose(program.call(batch), expected, rtol=RTOL)


def test_a_policy_carrying_memory_is_refused():
    """Catches exporting a recurrent actor whose program would restart its
    memory at every call, acting unlike the trained policy."""
    agent = PPO(
        "Pendulum-v1",
        n_envs=2,
        n_steps=8,
        memory=MemoryConfig(kind="gru", hidden_size=4),
        **NETS,
    )
    state, _ = agent.train(seed=0, n_timesteps=0, logging_config=None)

    with pytest.raises(ValueError, match="carries memory"):
        export_policy(agent, state)


def test_the_program_runs_with_jax_alone():
    """Catches a program that still calls back into Python (Ajax's code)
    rather than holding the whole policy: it is run in a fresh interpreter
    that cannot import ajax."""
    import subprocess
    import sys

    agent, steps = build("DQN")
    state, _ = agent.train(seed=0, n_timesteps=steps, logging_config=None)
    blob = export_policy(agent, state)
    script = (
        "import sys; sys.modules['ajax'] = None\n"
        "import jax.numpy as jnp; from jax import export\n"
        "program = export.deserialize(bytearray(sys.stdin.buffer.read()))\n"
        "print(program.call(jnp.zeros((2, 4))).tolist())"
    )
    out = subprocess.run(
        [sys.executable, "-c", script], input=blob, capture_output=True, check=True
    )

    assert out.stdout.decode().strip() == str(
        agent.predict(state, jnp.zeros((2, 4))).tolist()
    )


def test_a_missing_flatbuffers_names_the_export_extra():
    """Catches JAX's bare 'install flatbuffers' error reaching a user who
    has not installed the export extra: in a fresh interpreter where
    flatbuffers fails to import, export_policy names the extra."""
    import subprocess
    import sys

    script = (
        "import sys; sys.modules['flatbuffers'] = None\n"
        "from ajax import DQN\n"
        "from ajax.export import export_policy\n"
        "agent = DQN('CartPole-v1', n_envs=1)\n"
        "state, _ = agent.train(seed=0, n_timesteps=0, logging_config=None)\n"
        "try:\n"
        "    export_policy(agent, state)\n"
        "except ImportError as error:\n"
        "    print(error)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    assert "ajax-rl[export]" in result.stdout, result.stdout + result.stderr
