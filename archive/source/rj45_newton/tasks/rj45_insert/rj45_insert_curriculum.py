# 本地文档参考：
# /home/gtk/ai_docs/docs.isaacsim.omniverse.nvidia.com/6.0.1/python_scripting/core_api_overview.md
# /home/gtk/rj45_newton_insertion/docs/PROJECT_CONTEXT_AND_CONSTRAINTS.md
"""全局成功窗口课程学习定义；当前 Phase-A 训练可固定在 C0。"""

from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class CurriculumStage:
    """单个课程阶段的随机化范围，单位分别为毫米、角度、牛顿和毫秒。"""
    position_mm: float
    rotation_deg: float
    friction: tuple[float, float] | None = None
    mass_scale: tuple[float, float] | None = None
    ft_noise_n: float = 0.0
    delay_ms: tuple[float, float] | None = None
    action_scale: tuple[float, float] | None = None


# C0 到 C5：逐步增加初始位姿、摩擦、质量、力噪声、延迟和动作尺度扰动。
STAGES = (
    CurriculumStage(0, 0), CurriculumStage(1, 1),
    CurriculumStage(2, 2, (0.08, 0.15)),
    CurriculumStage(3, 3, (0.05, 0.20), (0.7, 1.3), 0.3),
    CurriculumStage(5, 5, (0.05, 0.40), (0.5, 2.0), 0.5),
    CurriculumStage(5, 5, (0.05, 0.40), (0.5, 2.0), 1.0, (0, 30), (0.8, 1.2)),
)


class Curriculum:
    """以 plug 端米制扰动定义的机器人初始位姿课程，阶段为 C0 到 C5。"""

    levels_m = (0.0, 0.001, 0.002, 0.003, 0.004, 0.005)

    def __init__(self, promote_gate: float = 0.6):
        """初始化为 C0，并设置晋级所需的成功率阈值。"""
        self.level = 0
        self.promote_gate = promote_gate

    def reset_jitter(self, env_ids: torch.Tensor, level: int | None = None, *, device: str | torch.device) -> torch.Tensor:
        """为指定并行环境采样各轴独立、中心对称的 plug 初始位置扰动。"""
        active_level = self.level if level is None else level
        span = self.levels_m[active_level]
        return (torch.rand((len(env_ids), 3), device=device) * 2.0 - 1.0) * span

    def maybe_promote(self, success_rate: float) -> int:
        """当成功率超过阈值时推进一个课程等级，并返回当前等级。"""
        if success_rate > self.promote_gate:
            self.level = min(self.level + 1, len(self.levels_m) - 1)
        return self.level


def next_stage(current: int, success_rate: float, *, gate: float = 0.8) -> int:
    """无状态地根据成功率计算下一课程阶段，且不超过最后一级。"""
    return min(current + int(success_rate > gate), len(STAGES) - 1)
