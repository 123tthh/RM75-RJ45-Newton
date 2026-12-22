# RM75 · RJ45 主动试触与插拔

[**手机下载 MP4**](https://github.com/123tthh/RM75-RJ45-Newton/releases/download/transformer-latch-v1/RM75-RJ45-Transformer-PPO.mp4) · [视频与校验信息](https://github.com/123tthh/RM75-RJ45-Newton/releases/tag/transformer-latch-v1) · [训练结果](results/joint/) · [卡扣对照实验](results/latch/)

RM75 七轴机械臂在 Newton 里带线插拔 RJ45。Transformer-PPO 使用关节外载和运动历史调整搜索方向与进给速度，控制器负责卸力、保持、辅助压头解锁和回撤。策略不读取接触点、触觉阵列、相机或插座精确位置。

## 先看一次完整回合

视频取自种子 123 的第 49 号并行环境。机械臂试触三次，水晶头最深插入 10.08 mm。红色卡扣回弹锁止后，绿色辅助压头将其压下，联锁放行，机械臂拔出。使用固定抓持、两段有质量节点的降阶网线和简化弹性卡扣。压头由外部控制器驱动，未验证真机解锁或卡扣抗拔力。

| 实验 | 稳定插入 | 完整插拔 |
|---|---:|---:|
| 原关节反馈策略，带线补偿，无卡扣，两个种子 | 223/256 | 218/256 |
| 同一权重，简化卡扣，启用辅助压头，种子 123 | 113/128 | 110/128 |
| 同一权重和起点，简化卡扣，禁用压头 | 113/128 | 0/128 |

后两行检验回拔控制联锁，不能用于推断真实卡扣的保持力。视频选择了多次试触后成功的回合。

## 运行

仓库含 Git LFS 资产。已验证环境为 Conda `isaaclab-3.0.0`、Python 3.12、Newton 1.6.1、Warp 1.17.0 和 RTX 5090。运行器默认读取 `~/miniconda3/envs/isaaclab-3.0.0`，可用 `CONDA_PREFIX_RM75` 改写。回放需要 MuJoCo EGL、FFmpeg、SciPy、Pillow 和 Noto Sans CJK。

在仓库根目录执行以下命令即可重绘发布的完整回合，无需重新训练。

```bash
git lfs pull
git lfs fsck
./run.sh replay-cycle results/latch/episode049.npz --out outputs/rm75.mp4
```

重新运行 Newton 和策略时，选择尚不存在的输出目录。GPU 数值变化可能影响个别回合。选择多次试触成功的环境编号后再导出，回放脚本会验证第一回合的事件顺序。

```bash
./run.sh cycle --net transformer --window 16 --stride 4 --compensate \
  --checkpoint results/joint/models/transformer.pt --latch press --record --out outputs/demo
./run.sh replay-cycle outputs/demo --index 49 --out outputs/new.mp4
OMP_NUM_THREADS=2 ./run.sh tests
```

## 代码与数据

| 位置 | 用途 |
|---|---|
| [rigid/scripts](rigid/scripts/) | PPO、SAC、LSTM、Transformer 训练和视频回放入口 |
| [关节反馈环境](rigid/source/rj45_newton/tasks/rj45_insert/joint_cycle.py) | 线缆牵引、外载估计、阻抗和导纳控制 |
| [卡扣扩展](rigid/source/rj45_newton/tasks/rj45_insert/latch_cycle.py) | 弹性铰链、辅助压头、回拔联锁与轨迹记录 |
| [results/joint](results/joint/) | 九套 Actor 权重、算法配对实验与复现命令 |
| [results/latch](results/latch/) | 视频原始回合、按压与禁用按压的逐回合结果 |
| [coupled](coupled/) | 独立的 MJWarp 与 VBD 耦合研究，几何与观测不同，权重不可直接互换 |
| [早期试触与轨迹演示](docs/legacy-probes.md) | 保留原先的虚拟触觉 PPO 和运动学视频 |

## 源仓库与历史资料

`rigid/` 和 `coupled/` 分别来自 RJ45-Newton-Insertion 的 795bf4a 和 RM75-Newton-RL 的 5efb194。第三个仓库 RM75_rj45_newton_insertion 的 457 个文件保存在 [history/rm75-rj45-insertion 标签](https://github.com/123tthh/RM75-RJ45-Newton/tree/56e870d718fdc0f5b24314e99981fff83834b47f)。其中包含中文交接记录、相机场景和历史调试脚本。三个仓库的提交历史均保留。当前主分支无需再同步一份 archive 目录。
