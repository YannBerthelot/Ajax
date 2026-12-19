"""Experimental (validated on PPO CartPole only; the API may change in any
release). Hyperparameter search on packed processes: Hyperband's brackets
(:mod:`ajax.hpo.schedule`) of candidates proposed by BOHB
(:mod:`ajax.hpo.bohb`), or a funnel of blocks several GPUs share
(:mod:`ajax.hpo.funnel`), trained as one-program sweeps, then confirmed on
fresh seeds. docs/guide/hyperparameter-search.md is the guide."""

from ajax.hpo.bohb import BOHB
from ajax.hpo.confirm import Confirmation, Pilot, confirm, pilot
from ajax.hpo.funnel import Funnel, Stage
from ajax.hpo.schedule import Hyperband, Rung
from ajax.hpo.search import Result, search
from ajax.hpo.space import Choice, LogUniform, Space, Uniform
from ajax.hpo.workers import search_funnel

__all__ = [
    "BOHB",
    "Choice",
    "Confirmation",
    "Funnel",
    "Hyperband",
    "LogUniform",
    "Pilot",
    "Result",
    "Rung",
    "Space",
    "Stage",
    "Uniform",
    "confirm",
    "pilot",
    "search",
    "search_funnel",
]
