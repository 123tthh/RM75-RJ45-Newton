# EG2-4C2 夹爪 —— STEP 分件 → 自洽 URDF

从单一装配 STEP（`EG2-4CX.STEP`，SolidWorks 2021 AP203，19 个实体）按原 `EG2-4C2.urdf`
的 7-link 结构拆分而来。螺钉已丢弃。运动学（关节原点/轴/限位/mimic/惯性）**沿用原 URDF 未改动**，
只重建了网格与其摆放。

## 实体 → link 归并
| link | 源实体 | 角色 |
|---|---|---|
| 4C2_baselink | solid 6 | 中央基座 |
| 4C2_Link1 | solid 19 | 左·外侧连杆 |
| 4C2_Link2 | solid 10 | 左·内侧连杆 |
| 4C2_Link5 | solid 16 | 左·指尖耦合 |
| 4C2_Link4 | solid 11 | 右·外侧连杆 |
| 4C2_Link3 | solid 14 | 右·内侧连杆 |
| 4C2_Link6 | solid 1 | 右·指尖耦合 |

丢弃：12 颗紧固件（各 68.6 mm³）。左右标签取"负 X 侧 = Link1/2/5"；因结构镜像对称 + mimic(−1)，
左右整体对调仅为重命名，运动学等价。

## STEP → base 坐标变换（p_base = R·p_STEP + t，单位 m）
R =
```
[[ 1.e+00 -2.e-04 -0.e+00]
 [-0.e+00  3.e-04 -1.e+00]
 [ 2.e-04  1.e+00  3.e-04]]
```
t = [np.float64(0.24865), np.float64(0.22527), np.float64(0.05177)]

R 由 URDF 各 link 惯性 COM 与实体质心做 Kabsch 得到（干净的绕 X 轴 90°，STEP-Z ↔ base-Y、STEP-Y ↔ base-Z）；
t 由 base 实体（近似对称，质心≈COM）定出。校验：三对指帧 x 严格镜像、dy/dz<0.02mm；
7 网格并集包围盒与"原始合并 STL 经该变换"的包围盒吻合到 <0.5mm。见 `EG2-4C2_reconstruction_check.png`。

## 文件
- `EG2-4C2.urdf` + `meshes/*.STL`（**推荐**）：网格已在各 link **局部系**，`visual/collision origin = 0`。
  既是自洽版，也可直接替换回你原来的 URDF。Isaac Lab / URDF→USD 导入器对零 origin 最稳。
- `EG2-4C2_global.urdf` + `meshes_global/*.STL`：网格在 **base 全局系**，各 link `visual/collision origin = −FK(link)` 补偿。
  即你选的"全局系 + 改写 origin"版本。功能等价，但个别导入器对非零 visual origin 处理欠佳，故仅作备选。
- `meshes/collision/*_col.STL`：各 link **凸包** collision（适合 MJWarp；接触只发生在指尖，内部件已并/弃）。
- `T_STEP_to_base.npz`：R、t（复用/复现用）。

## 使用注意
- 单位 **米**；网格路径为相对路径，导入时按需改成 `package://` 或绝对路径。
- 视觉网格来自 gmsh 三角化（弦高 0.4–1.2mm），共 ~85.9k 面；base 约 53k 面，若嫌重可再 decimate。
- collision 目前是"每 link 单凸包"。指尖若需更贴合（RJ45 接触精度），建议对 Link5/Link6 做 VHACD 凸分解替换。
- 关节限位/mimic 沿用原 URDF（Joint1 为主动，其余 mimic）；grip force 等在你上层控制里设。
