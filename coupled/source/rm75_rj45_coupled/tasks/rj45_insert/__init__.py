# Local references:
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/register_rl_env_gym.md
# /home/gtk/ai_docs/isaac-sim.github.io/IsaacLab/develop/source/tutorials/03_envs/create_direct_rl_env.md

"""RJ45 insertion task registration.

The registered environment uses Newton MJWarp/VBD proxy coupling.
"""

import gymnasium as gym

from . import agents


gym.register(
    id="Newton-RM75-RJ45-Cable-Insert-Direct-v0",
    entry_point=f"{__name__}.env:Rj45CableInsertEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:Rj45CableInsertEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:Rj45CableInsertPPORunnerCfg"
        ),
    },
)
