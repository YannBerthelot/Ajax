"""``from ajax import <agent>`` works for every agent Ajax ships."""

import importlib
import inspect
from pathlib import Path

import ajax
from ajax.agents.base import ActorCritic

agents_package = ActorCritic.__module__.rpartition(".")[0]


def library_agents(cls: type = ActorCritic) -> set[type]:
    """The library's agent classes: ``ajax.`` subclasses of ``cls`` at any
    depth (test files subclass agents too), but the bases, which are no
    agents: an agent's own base in its wiring module (PPO/wiring.py's
    PPOWiring) and the bases outside any agent's folder (the families, the
    soft actor-critics' shared wiring)."""
    found = set()
    for sub in cls.__subclasses__():
        found.update(library_agents(sub))
        package, _, module = sub.__module__.rpartition(".")
        in_an_agent_folder = package.startswith(f"{agents_package}.")
        if in_an_agent_folder and module != "wiring":
            found.add(sub)
    return found


def test_every_agent_class_is_exported():
    # CONTRIBUTING's agent anatomy: an agent folder holds its public class in
    # the module of the same name (SAC/SAC.py, TDMPC2/TDMPC2MultiTask.py).
    agents = {}
    for path in sorted((Path(ajax.__file__).parent / "agents").glob("*/[!_]*.py")):
        module = importlib.import_module(f"ajax.agents.{path.parent.name}.{path.stem}")
        cls = getattr(module, path.stem, None)
        if inspect.isclass(cls) and cls.__module__ == module.__name__:
            agents[cls.__name__] = cls
    # An ActorCritic agent named otherwise would escape the scan above.
    assert library_agents() <= set(agents.values())

    assert sorted(set(agents).difference(ajax.__all__)) == []
    assert all(getattr(ajax, name) is cls for name, cls in agents.items())
