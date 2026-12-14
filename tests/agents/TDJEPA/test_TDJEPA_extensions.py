"""TD-JEPA's predictors under the extensions' phases, as SAC's critics are.

Contract (ajax.extensions.base's phases; ajax.agents.TDJEPA.wiring.PREDICTOR_TARGET_KEYS):

- on_target runs once per predictor and update, T_phi's then T_psi's (T_phi's alone in the
  symmetric variant), at the parameters its step starts from. Its target is the predictor's
  regression target [B, D], target_latents + gamma (1 - dones) next_values; member_predictions()
  is [members, B, D] and member_features() [members, B, hidden], which the output layer (kernel
  and bias at PREDICTOR_OUTPUT_BIAS) maps to the predictions. The predictor regresses on the
  target on_target returns.
- critic_objective(predictions [members, B, D], targets [B, D]) replaces the regression loss of
  both predictors; the orthonormality terms stay.
- optimizer_settings' "critic" reaches both predictors' optimisers, not the encoders'; post_update
  may then step what they leave alone.
- With no extension TD-JEPA trains as before (checked bit for bit against main when the hook
  landed); an extension that only reads leaves its training as it was.
- A metric both predictors' folds log under one name is their mean.
"""

from __future__ import annotations

import functools
import operator
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ajax import TDJEPA
from ajax.agents.TDJEPA.networks import PREDICTOR_OUTPUT_BIAS
from ajax.extensions.base import Extension
from ajax.extensions.capabilities import MissingCapability
from ajax.extensions.evarest import EVarEst
from tests.agents.TDJEPA.test_TDJEPA import SMALL, rows
from tests.conformance import kit

SEEN: dict[str, Any] = {}  # what the phases saw, recorded at trace time
HEAD_PATH = ("params", *PREDICTOR_OUTPUT_BIAS.split("/")[:-1])


def predictor_of(agent_state: Any, name: str) -> Any:
    return agent_state.critic_state if name == "phi" else agent_state.task_state


def output_layer(params: Any) -> Any:
    return functools.reduce(operator.getitem, HEAD_PATH, params)


def map_output_bias(params: Any, change: Any) -> Any:
    suffix = tuple(PREDICTOR_OUTPUT_BIAS.split("/"))

    def visit(path: Any, leaf: jax.Array) -> jax.Array:
        names = tuple(str(getattr(key, "key", key)) for key in path)
        return change(leaf) if names[-len(suffix) :] == suffix else leaf

    return jax.tree_util.tree_map_with_path(visit, params)


def assert_leaves_close(a: Any, b: Any) -> None:
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-7)


@dataclass(frozen=True)
class Reader(Extension):
    """Logs, per predictor, the regression loss its residuals give, how far its output layer is
    from mapping member_features to member_predictions, and how far the target is from the
    documented sum; adds shift to the target it returns."""

    shift: float = 0.0
    name: str = "reader"

    def on_target(self, agent_state, ext_state, batch, target, context):
        p = batch["predictor"]
        predictions, features = (
            batch["member_predictions"](),
            batch["member_features"](),
        )
        SEEN.setdefault("predictors", []).append(p)
        SEEN[p] = (target.shape, predictions.shape, features.shape)
        layer = output_layer(predictor_of(agent_state, p).params)
        mapped = jnp.einsum("mbh,mhd->mbd", features, layer["kernel"])
        mapped = mapped + layer["bias"][:, None]
        cut = batch["gamma"] * (1.0 - batch["dones"])
        documented = batch["target_latents"] + cut * batch["next_values"]
        shifted = target + self.shift
        return shifted, {
            f"reader/{p}/loss": jnp.mean(jnp.sum((predictions - shifted) ** 2, -1)),
            f"reader/{p}/output_layer": jnp.max(jnp.abs(mapped - predictions)),
            f"reader/{p}/target": jnp.max(jnp.abs(target - documented)),
        }


def one_update(
    extensions: tuple = (), updates: int = 1, **options: Any
) -> tuple[Any, Any, Any]:
    """The state before an update, the state it makes and its logs: the first of a fresh run's
    updates, or a later one, where the targets differ from the online networks."""
    agent = TDJEPA("Pendulum-v1", **{**SMALL, **options}, extensions=extensions)
    step = kit.capture_step(agent, 10, offline_data=rows())
    agent_update = step.update
    assert agent_update is not None  # a replay agent's train hands its update
    update = jax.jit(lambda s: agent_update(s, None))
    after = step.fresh(jax.random.PRNGKey(0))
    for _ in range(updates):
        before = after
        after, logs = update(before)
    return before, after, logs


@pytest.mark.parametrize(
    "options, widths",
    [({}, {"phi": 4, "psi": 8}), ({"psi_architecture": None}, {"phi": 8})],
    ids=["asymmetric", "symmetric"],
)
def test_on_target_reads_each_predictors_residuals_where_its_step_starts(
    options, widths
):
    """Catches residuals read after the step or against another target than the loss's, a
    predictor left out (or a symmetric run folding T_psi), or member_features that are not what
    the output layer at PREDICTOR_OUTPUT_BIAS reads."""
    SEEN.clear()
    _, _, logs = one_update((Reader(),), updates=2, **options)

    # Two members, 16 rows, an 8-wide hidden layer; T_phi predicts psi's 4 features, T_psi phi's 8.
    assert SEEN["predictors"] == list(widths)
    for p, width in widths.items():
        assert SEEN[p] == ((16, width), (2, 16, width), (2, 16, 8))
        logged = logs.extensions
        np.testing.assert_allclose(
            logged[f"reader/{p}/loss"],
            getattr(logs.representation, f"{p}_loss"),
            rtol=1e-6,
        )
        assert logged[f"reader/{p}/output_layer"] < 1e-5  # float32 sums of 8 products
        assert logged[f"reader/{p}/target"] < 1e-6


def test_the_predictors_regress_on_the_target_on_target_returns():
    """Catches the adjusted target dropped: the logged losses would be the unshifted ones."""
    _, _, logs = one_update((Reader(shift=1.0),))
    for p in ("phi", "psi"):
        np.testing.assert_allclose(
            logs.extensions[f"reader/{p}/loss"],
            getattr(logs.representation, f"{p}_loss"),
            rtol=1e-6,
        )


def test_an_extension_that_only_reads_leaves_training_as_it_was():
    """Catches the phase drawing on the agent's key stream or handing back another target."""
    agent = TDJEPA("Pendulum-v1", **SMALL)
    plain, _ = agent.train_offline(rows(), n_updates=4, seed=0)
    read, _ = TDJEPA("Pendulum-v1", **SMALL, extensions=(Reader(),)).train_offline(
        rows(), n_updates=4, seed=0
    )
    # The readers' passes join the program, which XLA may fuse with the step's own: float32
    # rounding may move, not the update.
    for name in ("critic_state", "task_state", "actor_state", "task_covariance"):
        assert_leaves_close(getattr(plain, name), getattr(read, name))


@dataclass(frozen=True)
class Objective(Extension):
    """The predictors' loss: their own (mean over members and rows of the squared error summed
    over the latent), or zero."""

    zero: bool = False
    name: str = "objective"

    def critic_objective(self, predictions, targets, ext_state, context):
        SEEN.setdefault("objective", []).append((predictions.shape, targets.shape))
        own = jnp.mean(jnp.sum((predictions - targets) ** 2, -1))
        return 0.0 * jnp.sum(predictions) if self.zero else own


def test_an_objective_replaces_both_predictors_regression_loss():
    """Catches the objective ignored (the predictors would step on the agent's loss) or bound to
    one predictor only; the encoders still step on their orthonormality terms."""
    SEEN.clear()
    before, after, logs = one_update((Objective(zero=True),))

    assert SEEN["objective"] == [((2, 16, 4), (16, 4)), ((2, 16, 8), (16, 8))]
    for name in ("critic_state", "task_state"):
        old, new = getattr(before, name).params, getattr(after, name).params
        for a, b in zip(
            jax.tree.leaves(old["params"]["predictor"]),
            jax.tree.leaves(new["params"]["predictor"]),
            strict=True,
        ):
            np.testing.assert_array_equal(a, b)
        encoder = zip(
            jax.tree.leaves(old["params"]["encoder"]),
            jax.tree.leaves(new["params"]["encoder"]),
            strict=True,
        )
        assert not all(np.array_equal(a, b) for a, b in encoder)
    assert logs.representation.phi_loss == 0.0 == logs.representation.psi_loss


def test_an_objective_equal_to_the_agents_loss_trains_as_the_agent():
    """Catches the objective handed other predictions or targets than the agent's loss reads."""
    _, plain, _ = one_update()
    _, replaced, _ = one_update((Objective(),))
    for name in ("critic_state", "task_state"):
        assert_leaves_close(getattr(plain, name), getattr(replaced, name))


@dataclass(frozen=True)
class LevelHead(Extension):
    """Each predictor's output bias out of Adam (rate scale 0), stepped after each update by
    beta times its batch-mean residual per member and dimension, measured in on_target."""

    beta: float = 0.0
    name: str = "level_head"

    def init_state(self, agent_state, rng):
        return {
            p: jnp.zeros_like(output_layer(predictor_of(agent_state, p).params)["bias"])
            for p in ("phi", "psi")
        }

    def optimizer_settings(self):
        return {"critic": {"rate_scales": ((PREDICTOR_OUTPUT_BIAS, 0.0),)}}

    def on_target(self, agent_state, ext_state, batch, target, context):
        residuals = batch["member_predictions"]() - target
        return (
            target,
            {},
            {**ext_state, batch["predictor"]: jnp.mean(residuals, axis=1)},
        )

    def post_update(self, agent_state, ext_state, context):
        for p, field in (("phi", "critic_state"), ("psi", "task_state")):
            state = getattr(agent_state, field)
            params = map_output_bias(
                state.params, lambda b, p=p: b - self.beta * ext_state[p]
            )
            agent_state = agent_state.replace(**{field: state.replace(params=params)})
        return agent_state, ext_state


def test_a_rate_scale_freezes_the_predictors_output_bias_and_post_update_steps_it():
    """Catches the critic's optimiser settings missing a predictor's optimiser (its bias would
    step on Adam) or reaching the encoders, and a post_update whose change is lost."""
    before, after, _ = one_update((LevelHead(),))
    for name in ("critic_state", "task_state"):
        old, new = getattr(before, name).params, getattr(after, name).params
        np.testing.assert_array_equal(
            output_layer(old)["bias"], output_layer(new)["bias"]
        )
        assert not np.array_equal(
            output_layer(old)["kernel"], output_layer(new)["kernel"]
        )
        encoder = zip(
            jax.tree.leaves(old["params"]["encoder"]),
            jax.tree.leaves(new["params"]["encoder"]),
            strict=True,
        )
        assert not all(np.array_equal(a, b) for a, b in encoder)

    frozen, _ = TDJEPA("Pendulum-v1", **SMALL, extensions=(LevelHead(),)).train_offline(
        rows(), n_updates=1, seed=0
    )
    stepped, _ = TDJEPA(
        "Pendulum-v1", **SMALL, extensions=(LevelHead(beta=0.5),)
    ).train_offline(rows(), n_updates=1, seed=0)
    for p, name in (("phi", "critic_state"), ("psi", "task_state")):
        start = output_layer(getattr(frozen, name).params)["bias"]
        residual = stepped.ext_state[0][p]  # measured at the start: one update
        assert np.abs(residual).max() > 0
        np.testing.assert_allclose(
            output_layer(getattr(stepped, name).params)["bias"],
            start - 0.5 * residual,
            rtol=1e-6,
        )


def test_evarest_is_refused_on_vector_targets():
    """Catches EVarEst running on TD-JEPA, where its one bias per critic would pool the
    dimensions of a row's target."""
    with pytest.raises(MissingCapability, match="value_critic"):
        TDJEPA("Pendulum-v1", **SMALL, extensions=(EVarEst(alpha=0.0),))


@dataclass(frozen=True)
class SameName(Extension):
    name: str = "same_name"

    def on_target(self, agent_state, ext_state, batch, target, context):
        level = jnp.mean(target)
        return target, {
            "same_name/level": level,
            f"same_name/{batch['predictor']}": level,
        }


def test_a_name_both_predictors_log_is_their_mean():
    """Catches T_psi's metric silently overwriting T_phi's of the same name (an update logs the
    mean of its folds, as PPO's minibatches')."""
    logged = one_update((SameName(),))[2].extensions
    np.testing.assert_allclose(
        logged["same_name/level"],
        (logged["same_name/phi"] + logged["same_name/psi"]) / 2,
        rtol=1e-6,
    )
