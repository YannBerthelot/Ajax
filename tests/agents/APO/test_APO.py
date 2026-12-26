import distrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax.agents.APO.APO import APO, compute_policy_loss, valid_mean
from ajax.agents.PPO.PPO import PPO, PPO_HIDDEN_INIT
from ajax.state import LOG_STD_BOUNDS


def test_APO_defaults_to_its_reference_codes_mujoco_rollout_and_targets():
    """xtma/apo @bfcd997, apo/experiments/configs/mujoco/apg/mujoco_appo.py:
    batch_B 10 envs of batch_T 200 steps (:27-28), cut into minibatches=20
    for epochs=10 (:12-13), lr_eta 0.1, rm_vbias_coeff 1.0 (:6-7),
    gae_lambda 0.95 (:11), ratio_clip 0.2 (:14), advantages not normalised
    (:15)."""
    agent = APO(env_id="Pendulum-v1")
    assert agent.env_args.n_envs == 10
    assert (agent.n_steps, agent.num_minibatches, agent.n_epochs) == (200, 20, 10)
    assert (agent.alpha, agent.nu, agent.gae_lambda) == (0.1, 1.0, 0.95)
    assert (agent.clip_range, agent.normalize_advantage) == (0.2, False)


def test_APO_rejects_a_rollout_its_minibatches_do_not_divide():
    """The rollout's n_steps * n_envs samples split into num_minibatches
    equal minibatches; without num_minibatches, into max(n_steps,
    batch_size) // min(...), so the two must divide one another."""
    with pytest.raises(ValueError, match="multiple of num_minibatches"):
        APO(env_id="Pendulum-v1", n_envs=2, n_steps=48)  # 96 samples, 20
    APO(env_id="Pendulum-v1", n_envs=2, n_steps=50)  # 100 samples, 20
    with pytest.raises(ValueError, match="must divide"):
        APO(env_id="Pendulum-v1", n_steps=48, batch_size=32, num_minibatches=0)
    APO(env_id="Pendulum-v1", n_steps=48, batch_size=32, num_minibatches=2)


def test_a_minibatch_of_cut_rows_averages_to_zero() -> None:
    """Catches rlpyt's 0 / 0, which would turn every parameter NaN: a
    minibatch can hold only rows a time limit cut."""
    assert float(valid_mean(jnp.ones(4), jnp.zeros(4))) == 0.0


def test_APO_records_and_builds_its_log_std_bounds():
    """APO's default, no clip (its reference code's), is recorded in its run
    config and reaches its network config, as do explicit bounds;
    test_networks.py tests the clip."""
    agent = APO(env_id="Pendulum-v1")
    assert agent.config["log_std_bounds"] is None
    assert agent.network_args.log_std_bounds is None
    clipped = APO(env_id="Pendulum-v1", log_std_bounds=LOG_STD_BOUNDS)
    assert clipped.config["log_std_bounds"] == LOG_STD_BOUNDS
    assert clipped.network_args.log_std_bounds == LOG_STD_BOUNDS


def test_APO_builds_its_reference_codes_actor_head():
    """APO's initial actor is xtma/apo's (rlpyt's MujocoFfModel): an
    unsquashed Gaussian, std 1 in every dimension, whose mean is tanh of the
    mean layer; a large layer output (kernel 0, bias 5) stays inside
    [-1, 1]."""
    agent = APO(env_id="Pendulum-v1", n_envs=2)
    state = agent.init(jax.random.PRNGKey(0), agent.make_context(1)[1])
    actor = state.actor_state
    params = actor.params["params"]
    np.testing.assert_array_equal(params["log_std_param"], 0.0)
    mean = {
        "kernel": jnp.zeros_like(params["mean"]["kernel"]),
        "bias": jnp.full_like(params["mean"]["bias"], 5.0),
    }
    obs = jnp.zeros((3, 3))
    pi = actor.apply_fn({"params": {**params, "mean": mean}}, obs)
    assert type(pi) is distrax.Normal
    np.testing.assert_allclose(pi.stddev(), 1.0)
    np.testing.assert_allclose(pi.mean(), np.tanh(5.0), rtol=1e-6)


def test_APO_builds_its_reference_codes_hidden_layers():
    """APO's actor and critic are xtma/apo's MLPs (rlpyt's MujocoFfModel):
    two hidden layers of 64 tanh units each, starting as torch's nn.Linear
    (kernel and bias uniform in +-1/sqrt(fan_in)). The networks' outputs
    equal the mean and the value computed by hand from their parameters.
    PPO has the same layers, ppo2's mlp (baselines common/models.py:75), but
    keeps its own initialisation."""
    agent = APO(env_id="Pendulum-v1", n_envs=2)
    state = agent.init(jax.random.PRNGKey(0), agent.make_context(1)[1])
    obs = jax.random.normal(jax.random.PRNGKey(1), (5, 3))

    def hidden(params):
        h, fan_in = obs, 3
        for name in ("layers_0", "layers_2"):
            layer = params["encoder"]["network"][name]
            for w in (layer["kernel"], layer["bias"]):
                assert w.shape[-1] == 64
                assert 0.8 / np.sqrt(fan_in) < np.abs(w).max() <= 1 / np.sqrt(fan_in)
            h, fan_in = jnp.tanh(h @ layer["kernel"] + layer["bias"]), 64
        return h

    actor = state.actor_state.params["params"]
    pi = state.actor_state.apply_fn({"params": actor}, obs)
    mean = jnp.tanh(hidden(actor) @ actor["mean"]["kernel"] + actor["mean"]["bias"])
    np.testing.assert_allclose(pi.mean(), mean, rtol=1e-5, atol=1e-6)
    critic = jax.tree.map(lambda x: x[0], state.critic_state.params["params"])
    critic = critic["ensemble"]  # one critic
    value = hidden(critic) @ critic["model"]["kernel"] + critic["model"]["bias"]
    out = state.critic_state.apply_fn(state.critic_state.params, obs)
    np.testing.assert_allclose(out[0], value, rtol=1e-5, atol=1e-6)
    ppo = PPO(env_id="Pendulum-v1")
    assert ppo.config["actor_architecture"] == ("64", "tanh", "64", "tanh")
    assert ppo.network_args.encoder_kernel_init == PPO_HIDDEN_INIT


def test_the_logged_policy_diagnostics_leave_out_the_rows_the_losses_do():
    """Bug caught: APO averaged its clip fraction, entropy, log-probabilities
    and KL estimate over every row while its losses leave out the rows cut
    by a time limit, so on such tasks the diagnostics read rows no update
    trained on. Contract (rlpyt's valid_mean, as APO's losses): every logged
    policy mean is over the valid rows. The two valid rows have std 1 and
    ratio 1: nothing clipped, KL 0, entropy 0.5 log(2 pi e); the two cut
    rows have std e and ratio e, which would move each mean."""
    std = jnp.array([[1.0], [1.0], [np.e], [np.e]])
    policy = distrax.Normal(jnp.zeros((4, 1)), std)
    actions = jnp.zeros((4, 1))
    new_log_probs = policy.log_prob(actions)
    old_log_probs = new_log_probs - jnp.array([[0.0], [0.0], [1.0], [1.0]])
    valid = jnp.array([1.0, 1.0, 0.0, 0.0])
    _, (aux, _) = compute_policy_loss(
        policy, actions, old_log_probs, jnp.ones((4, 1)), 0.2, 0.0, valid=valid
    )
    unit_gaussian_log_prob = -0.5 * np.log(2 * np.pi)
    assert float(aux.clip_fraction) == 0.0
    assert float(aux.approx_kl) == pytest.approx(0.0, abs=1e-7)
    assert float(aux.entropy) == pytest.approx(0.5 * np.log(2 * np.pi * np.e))
    assert float(aux.log_probs) == pytest.approx(unit_gaussian_log_prob)
    assert float(aux.old_log_probs) == pytest.approx(unit_gaussian_log_prob)
