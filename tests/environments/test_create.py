import brax.envs
import jax
import jax.numpy as jnp
import mujoco
import pytest
from gymnax import make as make_gymnax_env

import ajax.environments.create as create
from ajax.environments.create import (
    add_ajax_wrappers,
    build_env_from_id,
    prepare_env,
    register_brax_builder,
    register_playground_builder,
    strip_ajax_wrappers,
)
from ajax.environments.utils import wrapper_chain
from ajax.wrappers import (
    ClipAction,
    EpisodeKeyedAutoResetWrapper,
    InitialStateWrapper,
    NormalizeVecObservationBrax,
    NormalizeVecObservationGymnax,
)


@pytest.mark.parametrize(
    "env_id,expected_params",
    [
        ("CartPole-v1", True),  # Gymnax discrete environment
        ("Pendulum-v1", True),  # Gymnax continuous environment
        ("fast", False),  # Brax environment
    ],
)
def test_build_env_from_id(env_id, expected_params):
    env, env_params = build_env_from_id(env_id)
    assert env is not None
    assert (env_params is not None) == expected_params


@pytest.mark.parametrize("env_id", ["unknown_env", "NotARealPlaygroundEnv"])
def test_unknown_env_id_raises(env_id):
    with pytest.raises(ValueError):
        build_env_from_id(env_id)


def test_a_package_that_is_installed_but_fails_to_import_raises(tmp_path, monkeypatch):
    (tmp_path / "ajax_test_broken").mkdir()
    (tmp_path / "ajax_test_broken" / "__init__.py").write_text(
        "import ajax_test_missing_dependency\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    assert create._installed("ajax_test_absent.registry") is None
    with pytest.raises(ModuleNotFoundError, match="ajax_test_missing_dependency"):
        create._installed("ajax_test_broken")


def test_a_key_error_inside_a_brax_env_is_not_reported_as_an_unknown_id(
    monkeypatch,
):
    def env_failing_inside(env_name, **kwargs):
        raise KeyError("a key the env reads")

    monkeypatch.setattr(brax.envs, "get_environment", env_failing_inside)
    with pytest.raises(KeyError, match="a key the env reads"):
        build_env_from_id("ant")


@pytest.mark.parametrize(
    "env_input,normalize_obs,normalize_reward,expected_continuous,mode",
    [
        ("CartPole-v1", True, False, False, "gymnax"),  # Gymnax discrete environment
        ("Pendulum-v1", True, True, True, "gymnax"),  # Gymnax continuous environment
        ("fast", False, True, True, "brax"),  # Brax environment
    ],
)
def test_prepare_env(
    env_input, normalize_obs, normalize_reward, expected_continuous, mode
):
    env, env_params, env_id_out, continuous = prepare_env(
        env_input,
        normalize_obs=normalize_obs,
        normalize_reward=normalize_reward,
        gamma=0.99 if normalize_reward else None,
    )
    assert env_id_out == env_input
    assert continuous == expected_continuous
    if mode == "gymnax":
        assert env_params == make_gymnax_env(env_input)[1]
    normaliser = {
        "gymnax": NormalizeVecObservationGymnax,
        "brax": NormalizeVecObservationBrax,
    }[mode]
    assert any(isinstance(layer, normaliser) for layer in wrapper_chain(env))


def test_build_brax_env_preserves_final_obs():
    env, _ = build_env_from_id("inverted_pendulum", n_envs=2, episode_length=5)
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    assert "final_obs" in state.info
    step_fn = jax.jit(env.step)
    for _ in range(5):
        state = step_fn(state, jnp.zeros((2, env.action_size)))
    assert "truncation" in state.info


def test_strip_ajax_wrappers_reads_back_the_layers_prepare_env_added():
    """The evaluation rebuild's two halves: the task under prepare_env's
    layers (a user's wrapper kept) and the keywords that rebuild them."""
    env, _ = make_gymnax_env("Pendulum-v1")
    task = InitialStateWrapper(env, lambda key, state, params: state)
    trained, *_ = prepare_env(task, normalize_obs=True)
    stripped, layers = strip_ajax_wrappers(trained)
    # The task, its resets keyed by episode under the user's wrapper.
    assert (
        type(stripped) is InitialStateWrapper
        and stripped.init_state_fn is task.init_state_fn
    )
    assert (
        type(stripped._env) is EpisodeKeyedAutoResetWrapper
        and stripped._env._env is env
    )
    assert strip_ajax_wrappers(task) == (task, {})
    assert layers == {
        "normalize_obs": True,
        "normalize_reward": False,
        "gamma": None,
    }
    rebuilt = add_ajax_wrappers(stripped, **layers)
    assert list(map(type, wrapper_chain(rebuilt))) == list(
        map(type, wrapper_chain(trained))
    )


@pytest.mark.parametrize("normalize", [False, True])
def test_prepare_env_clips_continuous_actions_to_their_space(normalize):
    """Whatever the normalisation flags: a discrete env is never clipped, a
    continuous one always, to its own bounds (Pendulum's torque is 2)."""
    env, *_ = prepare_env("CartPole-v1", normalize_obs=normalize)
    assert not any(isinstance(layer, ClipAction) for layer in wrapper_chain(env))
    env, params, *_ = prepare_env("Pendulum-v1", normalize_obs=normalize)
    assert isinstance(env, ClipAction)
    key = jax.random.PRNGKey(0)
    _, state = env.reset(key, params)

    def reward(a: float) -> float:
        return float(env.step(key, state, jnp.array([a]), params)[2])

    assert reward(3.0) == reward(2.0) != reward(1.0)


def test_an_agent_hands_the_reward_normaliser_its_discount():
    """reward_normalization_gamma reaches the normaliser, the agent's gamma
    when it is not given; it means nothing without normalize_rewards, so
    that raises."""
    from ajax.agents.DQN.DQN import DQN

    agent = DQN("CartPole-v1", normalize_rewards=True, reward_normalization_gamma=0.9)
    assert strip_ajax_wrappers(agent.env_args.env)[1]["gamma"] == 0.9
    default = DQN("CartPole-v1", normalize_rewards=True, gamma=0.95)
    assert strip_ajax_wrappers(default.env_args.env)[1]["gamma"] == 0.95
    with pytest.raises(ValueError, match="normalize_rewards=True"):
        DQN("CartPole-v1", reward_normalization_gamma=0.9)


def test_env_params_given_with_a_string_id_are_kept():
    """gymnax params passed next to an env id are the env's params (they
    were silently replaced by the defaults); an agent built from the id
    trains on them, and TD-MPC2 derives its episode length from them.
    brax / playground ids take no params: passing some raises."""
    from ajax import SAC, TDMPC2

    _, default = make_gymnax_env("Pendulum-v1")
    params = default.replace(max_steps_in_episode=10, max_torque=1.0)
    _, kept, _, _ = prepare_env("Pendulum-v1", env_params=params)
    assert kept == params
    _, none, _, _ = prepare_env("Pendulum-v1")
    assert none == default
    assert SAC("Pendulum-v1", env_params=params).env_args.env_params == params
    assert TDMPC2("Pendulum-v1", env_params=params).agent_episode_length == 10
    with pytest.raises(ValueError, match="env_params"):
        prepare_env("fast", env_params=params)


@pytest.mark.parametrize(
    "register", [register_brax_builder, register_playground_builder]
)
def test_a_registered_builder_builds_its_env_id(register, monkeypatch):
    """An id registered with register_brax_builder or
    register_playground_builder (as downstream projects do) is built by its
    builder, called with the env count and the episode length, and takes
    no env params."""
    monkeypatch.setattr(create, "_BRAX_BUILDERS", {})
    monkeypatch.setattr(create, "_PLAYGROUND_BUILDERS", {})
    built, calls = object(), []

    def builder(n_envs, episode_length):
        calls.append((n_envs, episode_length))
        return built

    register("my-task", builder)
    assert build_env_from_id("my-task", n_envs=3, episode_length=7) == (built, None)
    assert calls == [(3, 7)]


@pytest.mark.parametrize("env_id", ["ReacherEasy", "ReacherHard"])
def test_playground_reacher_builds_and_steps_on_the_locked_mujoco(env_id):
    """Catches Playground 0.2's Reacher failing to build from MuJoCo 3.10
    (AttributeError: 'MjSpec' object has no attribute 'find_body', from its
    string version compare) once the extra allows MuJoCo 3.10 and later."""
    env, _ = build_env_from_id(env_id, n_envs=2)
    state = env.reset(jax.random.split(jax.random.PRNGKey(0), 2))
    state = env.step(state, jnp.zeros((2, env.action_size)))
    assert state.obs.shape[0] == 2
    assert bool(jnp.all(jnp.isfinite(state.obs)))


def test_playground_reacher_patch_stays_off_when_the_builder_is_fixed():
    """Catches the workaround replacing a Playground release that already
    compares versions as numbers (upstream 33f1b284), which would then carry
    Ajax's copy instead of its own."""
    import types

    def _make_model(xml_path, target_size, assets):
        if mujoco.mj_version() >= 3_003_000:
            return "upstream"

    fixed = types.SimpleNamespace(_make_model=_make_model)
    assert create._patch_playground_reacher(fixed) is False
    assert fixed._make_model is _make_model


@pytest.mark.parametrize("physics", ["jax", "warp"])
def test_physics_on_an_env_outside_playground_is_refused(physics):
    """Bug caught: physics= was ignored on gymnax, Brax, octax and Gymnasium
    ids, and "warp" on them raised a GPU error unrelated to the env."""
    with pytest.raises(ValueError, match="Playground"):
        build_env_from_id("CartPole-v1", physics=physics)
