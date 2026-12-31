from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Optional,
    Tuple,
    Union,
)

import flashbax as fbx
import flax
import jax
import jax.numpy as jnp
import optax
from flax import struct
from flax.training.train_state import TrainState
from gymnax import EnvParams

from ajax.environments.utils import get_env_type
from ajax.networks.memory import MemoryConfig
from ajax.random_keys import split_carry_first
from ajax.schedule import progress
from ajax.types import EnvStateType, EnvType, InitializationFunction, Replaceable
from ajax.wrappers import NormalizationInfo

if TYPE_CHECKING:
    from ajax.modules.pid_actor import PIDPolicy
    from ajax.networks.networks import CNNSpec


@struct.dataclass
class Transition(Replaceable):
    obs: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    terminated: jnp.ndarray
    truncated: jnp.ndarray
    next_obs: jnp.ndarray
    raw_obs: Optional[jnp.ndarray] = None
    log_prob: Optional[jnp.ndarray] = None
    # Pre-tanh sample of a squashed policy; lets on-policy agents recompute
    # log_prob without arctanh (which is unstable as |action| -> 1).
    raw_action: Optional[jnp.ndarray] = None
    # Expert action computed at collection time, with the correct (stateful)
    # expert internal state. None for methods that don't need it. Read by
    # the residual-RL actor loss so the actor's Q-gradient evaluates at
    # the same a_expert the critic was trained on, instead of recomputing
    # the expert with a fresh zero state on a buffer-sampled obs.
    a_expert: Optional[jnp.ndarray] = None
    # Expert action at the *next* observation s_{t+1}. Needed by the
    # residual-RL TD target so the bootstrap Q is evaluated on the same
    # residual-transformed action distribution the critic was trained
    # on (clip(a_expert + scale * a_pi, -1, 1)). Without this the target
    # is OOD for the critic and training diverges.
    next_a_expert: Optional[jnp.ndarray] = None
    # The environment's own observation at s_{t+1} (the final one where an
    # episode ended), as raw_obs is at s_t: what an expert reads there.
    raw_next_obs: Optional[jnp.ndarray] = None
    # A dataset row's discounted return to its episode's end (-inf where
    # unknown: a collected row), for an extension that reads it (Cal-QL).
    return_to_go: Optional[jnp.ndarray] = None
    # A dataset row's next action, its episode's next row's (NaN where
    # unknown: an episode's end, a collected row), for ReBRAC's TargetBC.
    next_action: Optional[jnp.ndarray] = None
    # 1 where an expert acted at the row, for a replay that stores it (a run
    # with an expert): the share SAC logs.
    is_expert: Optional[jnp.ndarray] = None
    # The action the policy chose where it differs from the executed one
    # (a residual policy's), for a replay that stores it: IQL's actor fits it.
    policy_action: Optional[jnp.ndarray] = None
    # The action the step executed, as a replay row stores it (action): a
    # residual policy's executed one, the expert's where an extension handed
    # it the step, gain mode's gains. For an agent learning from the step
    # itself (AVG), whose critic scores it; action holds the policy's.
    executed_action: Optional[jnp.ndarray] = None
    # gamma to the power of the steps an n-step row sums, which its target's
    # bootstrap takes in place of gamma (ajax.buffers.utils.n_step_rows).
    bootstrap_discount: Optional[jnp.ndarray] = None
    # A replayed row's place in the replay (ajax.buffers.utils.REPLAY_SLOT).
    replay_slot: Optional[jnp.ndarray] = None
    # The probability a prioritised replay drew the row with
    # (ajax.buffers.utils.REPLAY_PROBABILITY), and the weight of the row in
    # the critics' loss that corrects for it (Extension.importance_weights).
    replay_probability: Optional[jnp.ndarray] = None
    importance_weight: Optional[jnp.ndarray] = None
    # The distribution a replayed row's action was drawn from
    # (ajax.buffers.utils.BEHAVIOUR_FIELDS).
    behaviour_loc: Optional[jnp.ndarray] = None
    behaviour_log_scale: Optional[jnp.ndarray] = None
    behaviour_log_prob: Optional[jnp.ndarray] = None
    # Q(s_t, .) from the acting pass of a greedy Q-network policy
    # (ActionPipelineResult.q_values), for an on-policy value agent's
    # bootstrap (PQN's bootstrap_q_max).
    q_values: Optional[jnp.ndarray] = None

    def __len__(self):
        return self.obs.shape[0] if self.obs.ndim > 0 else 1


def zeros_like_abstract_pytree(abstract_tree: Any) -> Any:
    """Allocate a concrete zero-filled pytree mirroring the per-leaf
    shape/dtype of an abstract pytree (as returned by jax.eval_shape).

    Used by the on-policy agents (PPO / PQN / APO / AVG) to pre-allocate
    the last_rollout placeholder on BaseAgentState so the
    JIT-traced scan body sees a stable pytree carry from iteration zero
    — see BaseAgentState.last_rollout.
    """
    return jax.tree_util.tree_map(
        lambda leaf: jnp.zeros(leaf.shape, dtype=leaf.dtype),
        abstract_tree,
    )


@struct.dataclass
class EnvironmentConfig(Replaceable):
    env: EnvType
    env_params: EnvParams
    n_envs: int
    continuous: bool
    # Simulator steps per agent step (brax / playground EpisodeWrapper, see
    # ajax.environments.create). Static: it fixes shapes and schedules
    # (episode length in agent steps), never a traced value.
    action_repeat: int = struct.field(pytree_node=False, default=1)
    # The agent normalises the observations itself (normalize_observations):
    # the env passes them raw and the collector keeps running statistics
    # (CollectorState.obs_norm_info). A replay agent's networks apply the
    # current ones to raw observations (ajax.environments.obs_norm).
    normalize_obs_in_agent: bool = struct.field(pytree_node=False, default=False)
    # The bound of the observations the collector stores normalised
    # (store_normalized_obs); None leaves them unclipped.
    observation_clip: Optional[float] = struct.field(pytree_node=False, default=None)
    # An on-policy agent's collector stores each observation normalised with
    # the statistics of its collection, updated with it after the env step,
    # and its networks read them as stored (openai/baselines ppo2's
    # VecNormalize).
    store_normalized_obs: bool = struct.field(pytree_node=False, default=False)
    # The replay's next observation after a termination is the terminal one,
    # not the reset one (interaction.bootstrap_obs): the agent's target
    # encodes the state each step reached (ActorCritic.keeps_terminal_obs).
    keep_terminal_obs: bool = struct.field(pytree_node=False, default=False)
    # A time limit's step keeps its bootstrap (the agent's
    # bootstrap_truncations); False stores it as a termination, as an env
    # reporting its time limits so would (collect_experience).
    bootstrap_truncations: bool = struct.field(pytree_node=False, default=True)
    # The extensions appending features to every observation, in column
    # order (ajax.controller.observers_of): the agent sees the env's
    # observation followed by their columns.
    observers: tuple = struct.field(pytree_node=False, default=())
    # The extension transforming the action (ajax.controller.transforms_of):
    # residual RL's, or gain mode's, through the agent's expert.
    transforms: tuple = struct.field(pytree_node=False, default=())
    # The extension choosing the warm-up's actions (ajax.controller.warmups_of):
    # ExpertWarmup's expert mix; none, the uniform ones.
    warmups: tuple = struct.field(pytree_node=False, default=())
    # The extension choosing the action a replay row stores
    # (ajax.controller.replay_action_choosers_of): StorePolicyAction's, the
    # policy's; none, the executed one.
    replay_action_choosers: tuple = struct.field(pytree_node=False, default=())
    # The dimension of the actions the policy chooses where it is not the
    # env's (gain mode: the expert's learnable gains); None: the env's.
    policy_action_dim: Optional[int] = struct.field(pytree_node=False, default=None)
    # The units the agent's continuous actions are in (ActorCritic's
    # action_units, environments.utils.ACTION_UNITS): "unit", [-1, 1] mapped
    # onto the env's box; "env", the env's own, clipped to the box.
    action_units: str = struct.field(pytree_node=False, default="unit")

    @property
    def mode(self) -> str:
        """The backend: "gymnax", or "brax" for brax and playground envs."""
        return get_env_type(self.env)


@struct.dataclass
class RollinEpisodicMeanRewardState(Replaceable):
    """Each env's rolling window of its last episode returns."""

    buffer: jnp.ndarray  # (window_size, n_envs, 1)
    index: jnp.ndarray  # (n_envs, 1): the next slot to write
    count: jnp.ndarray  # (n_envs, 1): filled slots
    sum: jnp.ndarray  # (n_envs, 1)
    last_return: jnp.ndarray
    cumulative_reward: jnp.ndarray


@struct.dataclass
class CollectorState(Replaceable):
    """The variables necessary to interact with the environment and collect the transitions"""

    # The collection's stream of keys, advanced once per collection step.
    rng: jax.Array
    _env_state: EnvStateType
    last_obs: jnp.ndarray
    last_terminated: jnp.ndarray
    last_truncated: jnp.ndarray
    episodic_return_state: RollinEpisodicMeanRewardState
    episodic_mean_return: Union[float, jax.Array] = jnp.nan
    timestep: Union[int, jax.Array] = 0
    buffer_state: Optional[fbx.flat_buffer.TrajectoryBufferState] = None
    rollout: Optional[Transition] = None
    max_timesteps: Optional[int] = None
    last_in_box: Optional[jnp.ndarray] = None
    # Batched internal state of a stateful expert policy (e.g. PID integrator).
    # None when no expert is used. Threaded through collection so integral/
    # derivative terms aren't reset every env step.
    expert_state: Optional[Any] = None
    # Agent-side running normalization stats for the FULL augmented obs
    # (env_obs + flatten(expert_state)). Updated only at collection time
    # (online and BC); read-only at apply_fn / eval. Lives in collector
    # so it's part of agent_state and threads through naturally. None
    # disables normalization.
    obs_norm_info: Optional[NormalizationInfo] = None
    # The observation features' per-env states (ajax.controller), as the
    # last observation left them; None without features.
    observer_states: Optional[Any] = None
    # Fraction of envs an expert drove on the latest collection step
    # (EDGEExploration logs it); NaN until the first step.
    last_expert_frac: Union[float, jax.Array] = jnp.nan
    # Per-env step counter within the current episode. Incremented on
    # every env step, reset to 0 on done; None unless an extension reads it
    # (Extension.reads_step_in_episode: JSRLCurriculum, whose expert acts
    # while step_in_episode < H_t). Shape: (n_envs,). Zero-initialized.
    step_in_episode: Optional[jnp.ndarray] = None
    # A sweep member's normalize_rewards, 1 or 0 (ajax.agents.sweep): the
    # rollout keeps the env's normalised reward or its own. None outside a
    # sweep varying it, where the env's wrappers decide.
    swept_reward_normalization: Optional[jax.Array] = None
    # A sweep member's bootstrap_truncations, 1 or 0, in place of
    # EnvironmentConfig's; None outside a sweep varying it.
    swept_bootstrap_truncations: Optional[jax.Array] = None

    @property
    def train_time_fraction(self) -> Optional[Union[float, jax.Array]]:
        if self.max_timesteps is None:
            return None
        return progress(self.timestep, self.max_timesteps)

    @property
    def env_state(self) -> EnvStateType:
        """The environment's own state, what it is stepped and reset with;
        the training fraction is the collector's (train_time_fraction)."""
        return self._env_state


@struct.dataclass(kw_only=True)
class LoadedTrainState(TrainState):
    hidden_state: Optional[Any] = None
    recurrent: bool = False
    target_params: Optional[flax.core.FrozenDict] = None
    # Read-only mirror of CollectorState.obs_norm_info, synced after every
    # online collection step. get_pi / predict_value read this and
    # normalise obs before the forward pass, so downstream callers stay
    # unchanged. None disables normalisation. Critic networks slice the
    # obs portion of the (obs, action) input before normalising — the
    # action portion stays raw.
    obs_norm_info: Optional[NormalizationInfo] = None
    # The affine map offset + scale * a that a critic applies to the agent's
    # [-1, 1] actions before reading them (recurrent.q_values), as static
    # (offsets, scales) tuples. An original that acts in the env's units
    # (sfujim/TD3's max_action * tanh) trains its critic on those, and Adam's
    # steps on the action inputs depend on the scale. None: [-1, 1] as is.
    action_units: Optional[tuple] = struct.field(pytree_node=False, default=None)
    # A recurrent Q-critic's memory reads each observation with the action
    # taken before it: appended to its input from the replay
    # (recurrent.previous_actions), unless the observation carries it
    # (PreviousAction), which this marks.
    previous_action_in_observation: bool = struct.field(
        pytree_node=False, default=False
    )
    # A critic with memory: the observation's columns that hold the previous
    # step, its action and reward (PreviousAction's, PreviousReward's), as
    # static (start, stop) ranges. A replayed window starting from a zero
    # memory zeroes them at its first row, which then reads as an episode's
    # first, as Ni et al.'s windows start with a[0] = r[0] = 0
    # (pomdp-baselines, policy_rnn.py:247-257).
    previous_step_columns: tuple = struct.field(pytree_node=False, default=())
    # The network's running statistics (its BatchRenorm layers'
    # batch_stats collection), apart from the trained params: the
    # optimiser never steps them. None for a network without any.
    batch_stats: Optional[flax.core.FrozenDict] = None
    # An actor's copy of the encoder it shares with the critic
    # (NetworkConfig.share_encoder): the critic's encoder and
    # memory_cell parameters, which the critic's optimiser steps and the
    # training loop copies here after every update (mirror_shared_encoder),
    # so that acting reads the network as the critic left it. None for a
    # network with its own encoder.
    shared_params: Optional[flax.core.FrozenDict] = None
    # A critic's randomized prior (Osband, Aslanides and Cassirer, NeurIPS
    # 2018): the variables of a network of the critic's architecture, each
    # member initialised apart, whose values times prior_scale every pass
    # adds to the critic's, at its params and at its target params alike
    # (networks.values.add_prior: SAC's critics, FB's forward members). The
    # optimiser never steps them, and the target's Polyak average never
    # reads them. None: no prior.
    prior_variables: Optional[flax.core.FrozenDict] = None
    prior_scale: float = struct.field(pytree_node=False, default=0.0)
    # The critic's output head (NetworkConfig.critic_head): the value readers
    # apply its decode to the network's raw outputs (networks.values), the
    # critics' regression trains through its loss (ajax.agents.critics). A
    # pytree, so a head may hold state that an extension updates in
    # post_update (PopArt's statistics), which every reader then sees.
    critic_head: Optional[Any] = None

    def soft_update(self, tau):
        new_target_params = optax.incremental_update(
            self.params,
            self.target_params,
            tau,
        )
        return self.replace(target_params=new_target_params)

    @classmethod
    def create(cls, *, hidden_state=None, apply_fn: Callable, **kwargs):
        instance = super().create(apply_fn=apply_fn, **kwargs)
        recurrent = hidden_state is not None
        return instance.replace(hidden_state=hidden_state, recurrent=recurrent)

    def apply(self, params, *args, **kwargs):
        """The network at params, reading its running statistics and its
        shared encoder."""
        return self.apply_fn(network_variables(self, params), *args, **kwargs)

    def apply_train(self, params, *args, **kwargs):
        """The network in training at params: (out, batch_stats),
        its running statistics after this pass (None without any)."""
        if self.batch_stats is None:
            return self.apply_fn(network_variables(self, params), *args, **kwargs), None
        out, updates = self.apply_fn(
            network_variables(self, params), *args, mutable=["batch_stats"], **kwargs
        )
        # Frozen as init stores them: a state's structure stays one type.
        return out, flax.core.FrozenDict(updates["batch_stats"])


def network_variables(train_state: Any, params: Any) -> Any:
    """The variables a forward pass at params reads: params, the
    encoder the network shares with another, if it does
    (LoadedTrainState.shared_params), and the train state's running
    statistics, if it has any (LoadedTrainState.batch_stats)."""
    shared_params = getattr(train_state, "shared_params", None)
    if shared_params is not None:
        params = {**params, "params": {**shared_params, **params["params"]}}
    batch_stats = getattr(train_state, "batch_stats", None)
    if batch_stats is None:
        return params
    return {**params, "batch_stats": batch_stats}


@struct.dataclass
class BaseAgentState(Replaceable):
    # The updates' stream of keys; collection draws on its own
    # (collector_state.rng), so a draw added on either side leaves the
    # other's keys as they were (ajax.random_keys).
    rng: jax.Array
    actor_state: LoadedTrainState
    critic_state: LoadedTrainState
    collector_state: CollectorState
    # The evaluations' key, never advanced: each evaluation folds in its
    # training phase and timestep (ajax.log.evaluation_keys), so each
    # draws fresh initial states. Inits split it from the run's key apart
    # from rng, so no evaluation draw repeats a training one, and last,
    # so the training keys are those of the split without it (threefry is
    # partitionable: split(k, n + 1)[:n] == split(k, n)).
    eval_rng: jax.Array
    n_updates: Union[int, jax.Array] = 0
    n_logs: Union[int, jax.Array] = 0
    index: Optional[int] = None
    # Per-extension pytree state (one entry per Extension in the agent's
    # ExtensionStack; () -> no extensions / all stateless). See
    # ajax.extensions.base.
    ext_state: tuple = ()
    # The on-policy collector's (PPO, PQN, APO, AVG) latest rollout, for
    # measurement extensions (EVarEst-style probes) that need an
    # on-state-visitation batch without a fresh rollout per evaluation;
    # off-policy agents expose their replay buffer instead
    # (collector_state.buffer_state). None (no extra leaves, no memory)
    # unless an extension reads it (Extension.reads_last_rollout) or the
    # agent's expose_recent_rollout is set; then the iteration's whole
    # (T, n_envs, ...) Transition, allocated before the first iteration so
    # that the scan carry keeps one structure.
    last_rollout: Optional[Any] = None
    # The metrics of the actor's last step that ran, which an update whose
    # actor steps only on some updates (TD3's and CrossQ's policy delay, a
    # policy_update_start) logs on the others (update_steps.run_actor_if):
    # None for every other agent; the training loop gives it its structure,
    # NaN, before the first update (TrainLoop.off_policy).
    last_actor_metrics: Optional[Any] = None
    # The metrics of the last update, which a run updating every few steps
    # (a replay agent's train_frequency) logs at the evaluations between two
    # updates (TrainLoop.maybe_update): None for every other run; the
    # training loop gives it its structure, NaN, before the first update,
    # and a run that logs nothing leaves it so.
    last_update_metrics: Optional[Any] = None
    # The training metrics summed since the last log (ajax.log.MetricsWindow),
    # in a run that logs their means (LoggingConfig.training_metrics): None
    # for every other run; the training loop gives it its structure.
    metrics_window: Optional[Any] = None
    # A checkpoint saved before the fields were added restores them as NaN
    # (ajax.checkpoint).
    added_fields: ClassVar[frozenset[str]] = frozenset(
        {"last_actor_metrics", "last_update_metrics", "metrics_window"}
    )

    def get_keys_and_new_state(self, n: int = 1) -> tuple:
        """Draw n fresh random keys from the updates' key (rng).

        Returns the drawn keys, then a new agent state whose key has moved
        past them: shuffle_key, agent_state = agent_state.get_keys_and_new_state().
        The new key is the carry, taken first (random_keys.split_carry_first),
        so a step drawing one key more or less leaves the stream's next keys
        as they were. The state it is called on is untouched (it is frozen),
        so drawing from it again would hand out the same keys: carry on with
        the state returned.
        """
        training_key, *keys = split_carry_first(self.rng, n)
        return (*keys, self.replace(rng=training_key))


#: SAC's (low, high) clip of a Gaussian actor's log-std: the default of
#: NetworkConfig.log_std_bounds, which clips every log-std head (the
#: Actor's Dense head or parameter, the PID actor's); PPO's is None.
LOG_STD_BOUNDS: Tuple[float, float] = (-20.0, 2.0)


def check_log_std_bounds(bounds: Optional[Tuple[float, float]]) -> None:
    """Swapped or equal bounds make jnp.clip return the high one for
    every input: the std would be silently constant."""
    if bounds is not None and not bounds[0] < bounds[1]:
        raise ValueError(
            f"log_std_bounds is (low, high) with low < high, got {bounds}."
        )


@struct.dataclass
class NetworkConfig(Replaceable):
    # Hidden layers, or a PIDPolicy: the actor is then a PID controller
    # (ajax.modules.pid_actor).
    actor_architecture: Union[Tuple[str, ...], "PIDPolicy"]
    critic_architecture: Tuple[str, ...]
    # Pluggable memory block (encoder -> memory -> heads); None keeps the
    # network feedforward. Static (hashable) so trace-time branching on it
    # never leaks into the compiled graph. See ajax.networks.memory.
    memory: Optional["MemoryConfig"] = flax.struct.field(
        pytree_node=False, default=None
    )
    penultimate_normalization: bool = False
    actor_bias_init: Optional[Union[str, InitializationFunction]] = None
    critic_bias_init: Optional[Union[str, InitializationFunction]] = None
    encoder_kernel_init: Optional[Union[str, InitializationFunction]] = None
    # Optional CNN encoder for image observations. When cnn_image_shape
    # is set, networks treat obs as a flat (H*W*C + cnn_extra_obs_dim,)
    # vector: the image portion is reshaped to NHWC and run through a conv
    # stack (see CNNEncoder), any trailing scalar dims are concatenated
    # after. None keeps the MLP encoder.
    cnn_image_shape: Optional[Tuple[int, int, int]] = None
    cnn_extra_obs_dim: int = 0
    # Conv architecture for the CNN encoder (imported for type checking
    # only, to avoid a networks<->state import cycle). None ->
    # CNNEncoder's default architecture.
    cnn_spec: Optional["CNNSpec"] = None
    # The actor head's knobs; Actor (networks.py) documents each and its
    # reference.
    log_std_state_independent: bool = False
    log_std_init: Optional[Union[float, str]] = -1.0
    # Static, not a pytree leaf: jax rebuilds the config (tree.map,
    # unflatten) through __post_init__, whose check must then read the
    # bounds, not a leaf jax put in their place.
    log_std_bounds: Optional[Tuple[float, float]] = flax.struct.field(
        pytree_node=False, default=LOG_STD_BOUNDS
    )
    mean_kernel_init: Optional[Union[str, InitializationFunction]] = None
    logits_kernel_init: Optional[Union[str, InitializationFunction]] = None
    log_std_kernel_init: Optional[Union[str, InitializationFunction]] = None
    # The critic's value (V or Q) layer; Critic (networks.py) documents it.
    value_kernel_init: Optional[Union[str, InitializationFunction]] = None
    # A distributional critic's quantiles per value head (Critic.n_quantiles);
    # 1: one value.
    critic_quantiles: int = 1
    # The Q-critics' output head (Extension.critic_head: HL-Gauss's bins), a
    # pytree whose static outputs is the critics' width; the critic's train
    # state holds it (LoadedTrainState.critic_head). None: one value.
    critic_head: Optional[Any] = None
    tanh_mean: bool = False
    # Opt-in LayerNorm on the shared encoder's output (Encoder in
    # networks.py), for every network built from this config. Off by
    # default: the SAC, TD3, PPO and DQN papers use plain MLPs. Agents
    # without a constructor argument for it take it through
    # agent.network_args.replace(encoder_layer_norm=True).
    encoder_layer_norm: bool = False
    # The observation encoders' compute dtype ("bfloat16"; None: float32),
    # which ActorCritic.train(precision=...) sets for its call. Parameters,
    # heads, memory cells and losses stay float32 (ajax.precision).
    compute_dtype: Optional[str] = flax.struct.field(pytree_node=False, default=None)
    squash: bool = False
    # The tanh log-det's guard, Squash's log_det_eps: 0 keeps the exact
    # log-det; an agent whose reference adds one inside the log sets it.
    squash_log_det_eps: float = flax.struct.field(pytree_node=False, default=0.0)
    # The squashed policy's deterministic action (Squash's
    # sigma_point_mean): False, tanh of the latent's mean; True, the mean
    # of tanh at the latent's mean plus and minus its standard deviation, as
    # an agent whose reference evaluates so (RVI-SAC's) sets it.
    squash_sigma_point_mean: bool = flax.struct.field(pytree_node=False, default=False)
    # The MLP actor's log-std head read through a sigmoid scaled onto
    # (low, high): log std = low + (high - low) * sigmoid(out), Srivastava et
    # al.'s (2019, App. C.1: (-6, 2)), in place of log_std_bounds' clip.
    # None: the head's output as it is, clipped.
    log_std_sigmoid_range: Optional[Tuple[float, float]] = flax.struct.field(
        pytree_node=False, default=None
    )
    # Read the MLP actor's log-std head as a log-variance: std = exp(out / 2),
    # log_std_bounds bounding the log-variance, as an agent whose
    # reference does (AVG's) sets it.
    log_variance_head: bool = False
    # One encoder (and memory block) for the actor and the critic, which
    # the critic owns (get_initialized_actor_critic) and its optimiser
    # steps: down both losses in PPO and APO, the critic's alone in an
    # agent with a Q-critic;
    # False: each network has its own. Static: it decides the networks'
    # structure.
    share_encoder: bool = flax.struct.field(pytree_node=False, default=False)
    # Each network's hidden layers between its trunk (the encoder, then the
    # memory block) and its output layers, written as actor_architecture is;
    # () reads the trunk's features linearly. Each network has its own, so
    # with share_encoder the actor and the critic part after the trunk, as
    # in PureJaxRL's recurrent PPO; a Q-network's sit between its encoder
    # and its Q-values. The agent's head_architecture argument, else the
    # environment's reference network, else the agent's reference
    # (network_settings). A PID actor, having no layers, takes none.
    head_architecture: Tuple[str, ...] = ()
    # Their kernel init, as encoder_kernel_init is read; None: the encoder's.
    head_kernel_init: Optional[Union[str, InitializationFunction]] = None
    # How the actor reads the columns its agent appends to the observation
    # (make_actor_critic's extra_obs_dim: UDRL's command). None: joined to
    # the observation. "bilinear" or "gated": through a ContextLayer
    # (ajax.networks.context), Srivastava et al.'s fast weights (2019,
    # App. C), the first hidden layer of an MLP or the output layer after a
    # CNN. Static: it decides the actor's structure.
    context_layer: Optional[str] = flax.struct.field(pytree_node=False, default=None)
    # Ni et al. (2022)'s recurrent layout, for networks with memory: the parts
    # of the observation the memory reads, each through its own Dense layer
    # and ReLU of the given width, joined in this order, as (part, width)
    # pairs. A part is an observation feature's name ("previous_action",
    # "previous_reward") or "observation": every column no other part
    # names. The network's architecture then runs after the memory, on its
    # output joined with the shortcut. (): the architecture is the encoder
    # the memory reads. Static, as every field below: they decide the
    # networks' structure.
    input_embedding: Tuple[Tuple[str, int], ...] = flax.struct.field(
        pytree_node=False, default=()
    )
    # Ni et al.'s shortcut, (actor's, critic's) widths: the current
    # observation (a Q-critic's with the action asked about) through one
    # Dense layer and ReLU, joined to the memory's output; 0: none.
    shortcut_widths: Tuple[int, int] = flax.struct.field(
        pytree_node=False, default=(0, 0)
    )
    # The input embedding's and the shortcuts' kernel init, as
    # encoder_kernel_init is read; None: flax's lecun_normal with zero biases.
    embedding_kernel_init: Optional[str] = flax.struct.field(
        pytree_node=False, default=None
    )
    # The critics read one encoder (or input embedding), memory block and
    # shortcut, each with its own layers after them, as Ni et al.'s
    # recurrent critic's two Q-networks read one RNN. share_encoder, which
    # gives the actor the critics' encoder too, implies it.
    critics_share_encoder: bool = flax.struct.field(pytree_node=False, default=False)
    # The Gaussian actor's gSDE head (Actor.state_dependent_noise), which
    # the GSDE extension sets (ajax.extensions.exploration). Static: it
    # decides the actor's structure.
    state_dependent_noise: bool = flax.struct.field(pytree_node=False, default=False)

    def __post_init__(self):
        check_log_std_bounds(self.log_std_bounds)


@struct.dataclass
class OptimizerConfig(Replaceable):
    learning_rate: float | Callable[[int], float]
    max_grad_norm: Optional[float] = None
    beta_1: float = 0.9
    beta_2: float = 0.999
    # Adam's epsilon for numerical stability. Default 1e-5, the value PPO's
    # reference code (baselines, CleanRL) uses and Ajax PPO's adam_eps
    # defaults to; optax and torch default to 1e-8. A larger eps makes Adam
    # less aggressive on small gradients (e.g. log_std), slowing exploration
    # adaptation.
    eps: float = 1e-5
    # Decoupled weight decay (AdamW, Loshchilov & Hutter 2019), as optax.adamw
    # and torch's AdamW apply it: weight_decay * param joins the Adam
    # direction before the learning rate scales it, so the decay is
    # multiplied by the learning rate (a schedule's current value; the
    # paper's is not). With a zero gradient one step multiplies every
    # parameter by 1 - lr * weight_decay: a time constant of
    # 1 / (lr * weight_decay) steps. 0 keeps plain Adam.
    weight_decay: float = 0.0
    # The update rule. "adam" (Kingma & Ba 2015); "tf1_adam", TensorFlow 1's
    # Adam, whose eps joins sqrt(v) before the bias correction
    # (networks.utils.scale_by_tf1_adam); "radam" (Liu et al. 2020,
    # optax.radam: Adam with its variance rectified while few gradients are
    # averaged); "centered_rmsprop" (Graves 2013, optax.rmsprop with
    # centered=True): the gradient over sqrt(E[g^2] - E[g]^2 + eps), both
    # averages decaying at beta_2, no bias correction, beta_1 unused.
    optimizer: str = "adam"
    # A fixed rate for the parameters of fewer than two dimensions (biases,
    # norm scales, scalar gains) while learning_rate, possibly a schedule,
    # steps the others; None steps every parameter at learning_rate.
    vector_learning_rate: Optional[float] = None
    # (path suffix, scale) pairs: the rate of the parameters whose path ends
    # with a suffix ("model/bias", networks.utils.CRITIC_OUTPUT_BIAS) times
    # its scale, 0 freezing them. Static, so get_adam_tx takes it through
    # networks.utils.tx_from_config.
    rate_scales: tuple[tuple[str, float], ...] = struct.field(
        pytree_node=False, default=()
    )


@struct.dataclass
class AlphaConfig:
    alpha_init: float
    learning_rate: float
