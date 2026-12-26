from importlib.metadata import version

from ajax import _compile_cache

# Before the agent imports below, so every compile they trigger is cached.
_compile_cache.configure()

# ajax.prune_compile_cache(max_bytes): trims the compile cache that import
# set up above. Not in __all__, which lists the agents.
from ajax._compile_cache import prune_compile_cache  # noqa: E402, F401
from ajax.agents.APG.APG import APG  # noqa: E402
from ajax.agents.APO.APO import APO  # noqa: E402
from ajax.agents.ASAC.ASAC import ASAC  # noqa: E402
from ajax.agents.AVG.AVG import AVG  # noqa: E402
from ajax.agents.CrossQ.CrossQ import CrossQ  # noqa: E402
from ajax.agents.DAgger.DAgger import DAgger  # noqa: E402
from ajax.agents.DQN.DQN import DQN  # noqa: E402
from ajax.agents.DreamerV3.DreamerV3 import DreamerV3  # noqa: E402
from ajax.agents.FB.FB import FB  # noqa: E402
from ajax.agents.IQL.IQL import IQL  # noqa: E402
from ajax.agents.PPO.PPO import PPO  # noqa: E402
from ajax.agents.PQN.PQN import PQN  # noqa: E402
from ajax.agents.REDQ.REDQ import REDQ  # noqa: E402
from ajax.agents.REINFORCE.REINFORCE import REINFORCE  # noqa: E402
from ajax.agents.RVISAC.RVISAC import RVISAC  # noqa: E402
from ajax.agents.SAC.SAC import SAC  # noqa: E402
from ajax.agents.TD3.TD3 import TD3  # noqa: E402
from ajax.agents.TDJEPA.TDJEPA import TDJEPA  # noqa: E402
from ajax.agents.TDMPC2.TDMPC2 import TDMPC2  # noqa: E402
from ajax.agents.TDMPC2.TDMPC2MultiTask import TDMPC2MultiTask  # noqa: E402
from ajax.agents.TQC.TQC import TQC  # noqa: E402
from ajax.agents.UDRL.UDRL import UDRL  # noqa: E402

# ajax.load(path): the agent and state that agent.save wrote. Not in __all__,
# which lists the agents.
from ajax.checkpoint import load  # noqa: E402, F401

__all__ = [
    "APG",
    "APO",
    "ASAC",
    "AVG",
    "DQN",
    "FB",
    "IQL",
    "PPO",
    "PQN",
    "REDQ",
    "REINFORCE",
    "RVISAC",
    "SAC",
    "TD3",
    "TDJEPA",
    "TDMPC2",
    "TQC",
    "UDRL",
    "CrossQ",
    "DAgger",
    "DreamerV3",
    "TDMPC2MultiTask",
]
__version__ = version("ajax-rl")
