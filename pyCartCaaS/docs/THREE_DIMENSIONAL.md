# 三维几何、体积力与直接噪声计算

三维求解器依据作者的博士论文和二维 `core2d` 路径实现，位于 `pycartcaas/core3d/` 和 `pycartcaas/geometry3d/`；二维求解器见 `pycartcaas/core2d/` 与 [TUTORIAL.md](../TUTORIAL.md)。

## 运行入口

以下命令从 `pyCartCaaS/` 目录执行。CPU 依赖为 NumPy、SciPy、Matplotlib；CUDA 路径还需要与本机驱动匹配的 PyTorch。`requirements-3d.txt` 记录 CPU 依赖。

```bash
# 数值方程、网格收敛、体积力恒等式与运动学验证
python examples/three_dimensional/verify.py --output output/three_dimensional/verification

# 四组短程完整流程：圆球NS、汽车NS、转子Euler、转子NS
python examples/run_3d_cases.py suite --preset smoke --output output/three_dimensional/smoke

# 加密的有限时长示例；可改为单独 --case rotor_euler / rotor_ns / car_ns
python examples/run_3d_cases.py run --case sphere_ns --preset demo \
  --backend torch --device cuda:0 --output output/three_dimensional/my_sphere

# 完整密度投影、直接粘性算子、自适应滤波配置
python examples/run_3d_cases.py run \
  --config examples/three_dimensional/configs/rotor_ns_full.json \
  --output output/three_dimensional/my_full_rotor_ns
# 同目录另有 rotor_euler_full.json、car_full.json、sphere_full_standalone.json

# 只读取几何文件并自动划分、绘制表面网格
python examples/run_3d_cases.py mesh examples/three_dimensional/geometries/rotor_ns.json \
  --edge 0.1 --output output/three_dimensional/my_mesh

# 也可直接输入 OBJ 或 ASCII/binary STL
python examples/run_3d_cases.py mesh output/three_dimensional/geometry_gallery/car.obj \
  --edge 0.08 --output output/three_dimensional/remeshed_car

# 球、车、平板转子、中弧面转子及实际OBJ重划分的图集
python -m pycartcaas.geometry3d.gallery --output output/three_dimensional/geometry_gallery

# 由已保存的运行输出重新绘图，不重新计算
python examples/run_3d_cases.py analyze output/three_dimensional/my_sphere

# 完整回归测试；部分二维测试使用相对于项目目录的路径。三维测试在同一进程中
# 有顺序效应（torch.cuda 初始化、dynamo 状态），出现异常时逐文件运行
python -m pytest -q tests
```

`--steps` 是显式步数上限；若尚未达到 `end_time`，报告和退出码会表示 `incomplete`，不会把中途停止记录为完成。`smoke` 只验通整个流程；`demo` 是加密后的短程计算；`research` 给出更大计算域、更细网格和更长时长的起点，需要自行检查分辨率、统计稳定性与计算资源。

## 自建表面网格模块

模块直接实现网格生成与重划分，未调用 Gmsh、ANSYS 或 trimesh：

- 球：默认二十面体种子，保形细分、短边合并、边翻转、切向松弛及球面投影。可显式设置 `"mesher":"fibonacci"`，通过球面点分布、凸包三角化和切向松弛连续控制目标节点数，避免二十面体细分等级跳变；两种方案都输出实际边长统计。
- 简化汽车：含车身、发动机盖、风挡、车顶和尾坡的封闭多面体；共享边统一分段，各面生成三角点阵后焊接。此处汽车悬置在自由流中，无地面、车轮和支撑。
- 转子：单叶片三角点阵，按展向改变弦长和安装角，支持 NACA 型中弧线，复制为多个独立叶片；不生成转轴和轮毂。`camber=0` 得到无厚度平板。
- 输入 OBJ/STL/显式顶点面片 JSON：共形长边细分、满足拓扑条件的短边合并、边翻转、切向松弛和原始分片曲面投影。保留开边界和锐边；二进制 STL 通过长度结构识别，包括以 `solid` 开头的二进制文件。

这里的“均匀”由实际边长统计衡量。`mesh_quality.json` 输出边长变异系数 CV、5%/95% 分位数、三角形质量、最小角、面积统计、连通分支、边界边、非流形边和方向一致性。对于输入中已有的极小锐边或狭窄特征，优先保留几何，并如实报告残余尺寸差异。重划分保留输入面片表面；它不会凭空恢复 STL 中未表示的光滑 CAD 曲面。

公共 API：

```python
from pycartcaas.geometry3d import generate_surface, load_geometry, save_mesh, plot_mesh

mesh = generate_surface({
    "type": "rotor", "blades": 3, "radius": 1.0, "root_radius": 0.2,
    "chord": 0.45, "tip_chord": 0.35,
    "pitch_degrees": 20, "tip_pitch_degrees": 12,
    "camber": 0.025, "camber_position": 0.4,
    "axis": [0, 0, 1], "center": [0, 0, 0]
}, target_edge=0.1)
save_mesh(mesh, "rotor.obj")
plot_mesh(mesh, "rotor.png")
points, normals, areas = mesh.vertex_quadrature()
```

`SurfaceMesh` 提供 `vertices/faces`、面中心/面积/单位法线、面积加权节点法线、节点面积求积、刚体变换。导出支持 OBJ/STL/JSON/VTK。程序拒绝退化三角形、非法索引以及无法可靠保形重划分的非流形或方向不一致输入。STL 没有长度单位，输入坐标必须与流体网格使用同一单位。

## 从二维到三维的方程与体积力

状态是 `q[5,nz,ny,nx] = (rho,rho*u,rho*v,rho*w,E)`，求解三维非线性可压缩 Euler 或 N-S 方程：

\[
\partial_t q + \partial_x(F-F_v)+\partial_y(G-G_v)+\partial_z(H-H_v)=S_{IB}+S_{sponge}.
\]

三个方向均使用现有 DRP7 的中心系数。粘性项含完整三维牛顿应力：

\[
\tau_{ij}=\mu(\partial_j u_i+\partial_i u_j-\tfrac23\delta_{ij}\nabla\!\cdot\mathbf u),\qquad
T=\gamma p/\rho,\quad k=\mu/[(\gamma-1)Pr].
\]

`mu_ref = U_ref * L_ref / Re`，可选常粘度或与二维一致的 Sutherland 温度修正。静止空气转子必须显式给出 `reference_velocity`；转子算例以桨尖速度和弦长定义 Re。热传导随 N-S 方程求解，浸入面不额外规定等温壁温，与二维路径默认的无壁面热源设置（`ib_heat_flag=0`）一致；严格的绝热零法向温度梯度也未作为独立边界约束强制施加。

论文第 2.4.1–2.4.2 节（PDF 第 73–77 页）给出了三维正则化 delta、表面积分、影响矩阵及速度校正。三维实现沿用二维的壁面附近局部常密度近似，约束的壁面速度明确为 `I(rho*u)/I(rho)`：

\[
\delta_h(\mathbf x-\mathbf X)=\frac{\phi(r_x/h_x)\phi(r_y/h_y)\phi(r_z/h_z)}{h_xh_yh_z},
\qquad I_{ki}=\delta_h(\mathbf x_i-\mathbf X_k)\Delta V.
\]

默认 `phi` 直接复用二维 `distribution_1d(...,105)`，三维展开紧支撑。节点面积为相邻三角形面积的三分之一之和，正则化节点体积为 `w_k = dS_k * (dV)^(1/3)`，物理扩散算子为 `S = I.T diag(w/dV)`。通过把正的求积权重吸收到未知节点冲量，得到对称系统：

\[
A_{kl}=\sum_i I_{ki}I_{li},\quad
A g=I(\rho)\,\mathbf u_w-I(\rho\mathbf u),\quad
\Delta(\rho\mathbf u)=I^T g.
\]

N-S 分别约束三个速度分量；Euler 使用
`A_kl = (n_k dot n_l) * sum_i I_ki I_li`，只校正法向动量并允许切向滑移。节点冲量为 `g*dV`，力和力矩按流体实际动量增量取反，因此报告约定为**物体受力**。稀疏直接解或显式选择的预条件 CG 都校验实际相对残差，失败时保留诊断，不暗中改用惩罚法、对角近似或正则化。

动量校正同步加入精确的单元动能改变量
`Delta E = (|m_new|² - |m_old|²)/(2*rho)`，保持校正步内能与压力，与论文 PDF 第 75 页及二维路径保持同一约定。记录的流体动能功与节点力乘壁面速度的功分别输出；平滑浸入面下两者不必相等。

运动学采用论文附录 G 的 Rodrigues 公式，支持任意恒定角速度向量、旋转中心及平移速度。每个 RK 子步都使用对应物理时间的几何和壁速。时间推进为 SSPRK3，三次校正冲量以 `1/6, 2/3, 1` 权重计入整步受力，已用实际动量平衡检验。

这是方程与体积力方法的三维扩展。时间推进采用 SSPRK3（二维路径为 5/6 级交替 LDDRK）。远场边界：直接构造的 `CaseConfig3D` 和 `run_3d_cases.py` 按 `--case/--preset` 生成的案例默认采用论文附录 D 的 Euler 形式 nonlinear PML（见 [NONLINEAR_PML_3D.md](NONLINEAR_PML_3D.md)），也可选多项式海绵层（`boundary_condition="sponge"`）或固定远场边缘（`"farfield"`）。论文第 3.2.2 节的光滑拉伸网格见 [STRETCHED_MESH_3D.md](STRETCHED_MESH_3D.md)。未实现尾缘自适应 Kutta 处理。

## 配置、继续计算与输出

`examples/three_dimensional/configs/` 中 JSON 可直接编辑。`*_full.json` 和 `sphere_full_standalone.json` 显式配置完整密度投影、直接粘性算子与自适应滤波；短程基础案例保留二维同源的默认离散方法。`sphere_full_standalone.json` 为 Re=500 球体独立启动配置，计算到 t=40；`sphere_re800_production.json` 为 Re=800 涡脱落配置，从 t=0 启动时使用 Stokes 初始速度（见下文 `initial_condition`）。这些顶层 JSON 不含 `boundary_condition`，按海绵层读入（强度 20）。生成新配置及继续计算：

```bash
python examples/run_3d_cases.py config --case rotor_ns --preset demo --output my_rotor.json
# 编辑 JSON 的 end_time、config、geometry、omega、probe_points 等字段
python examples/run_3d_cases.py run --config my_rotor.json --output output/my_rotor
python examples/run_3d_cases.py run --config my_rotor_longer.json \
  --restart output/my_rotor/checkpoint.npz --output output/my_rotor_continued
```

JSON 中 `geometry` 可为内联几何字典，也可为相对 JSON 配置所在目录的 OBJ/STL/JSON 文件路径。转子旋转速度由顶层 `omega=[wx,wy,wz]` 决定；几何 `axis` 定义初始叶片排布，两者可以分别设置。自定义静止几何可用 `reference_frontal_area` 明确指定无量纲力系数的参考迎风面积。转子的 `CT` 使用 `F_body dot axis / (rho_inf*n²*D⁴)`，其中 `n=|omega|/(2*pi)`。

`backend="torch",device="cuda:0"` 启用 GPU。`compile_rhs=true` 进一步编译流体 RHS 和滤波；默认关闭，编译失败会显式报错。默认 IB 路径将紧支撑单元传回 CPU 做 SciPy 稀疏求解；可选全 CUDA 路径见下文。运动表面仍需更新几何算子。

当前编译路径将 N-S 通量、方向散度和三个方向的滤波分别物化，并编译 CFL 与状态有效性检查；与未编译路径使用相同双精度方程及数值检查。`ib_linear_solver="torch"` 可显式选择 CUDA 双精度稠密 LU，并核查原始影响矩阵的实际残差；CPU 仍为默认。矩阵病态时，CPU/GPU 求解的末位差异会被放大，因此没有宣称 LU 后端逐位相同。运动表面的两姿态缓存复用每步首末相同姿态，批量 delta 装配避免逐点重复创建模板。

生成的案例包含 `filter_reference_dt`，定义背景滤波的固定参考间隔。该滤波每步增量按 `dt/filter_reference_dt` 缩放，因此修改 CFL 或吸收层设置时，其单位时间强度保持不变。生成时取弱海绵设置下的初始 CFL 估计，作为明确数值参数保存在 JSON 中；也可手工设定。若当前 dt 超过参考间隔，程序要求减小 CFL 或增大参考间隔。配置省略该字段时，背景滤波每整步施加一次，只对末尾截短步作比例校正。可选 ADCF 仍按每个 RK 子步施加，其时间步敏感性需独立检查。

每次运行保存 `case.json`、代码和配置 SHA256、表面网格及质量图、`history.csv`、`probes.npz`、`flow.npz`、无 pickle 检查点、`report.json`、频谱和流场图片。长程每 `checkpoint_every` 步保存检查点与 `progress.json`，默认 2000；失败时记录 `failure.json`、可恢复状态及已采集历史。恢复后的历史是续算段，原段保持在原目录。

时间步同时考虑三个方向的声学/对流谱半径、粘性/热扩散、海绵强度和运动壁速；不对负密度或负压力作静默截断。表面 delta 支撑以及探针必须位于未阻尼区内。网格节点距通常应与体网格 h 相当，不能为了画面漂亮而把边界力源任意加密，否则影响矩阵会病态。报告包含实际平均边长和最近邻点距与 h 的比例。

`Solver3D.save_checkpoint/load_checkpoint` 提供程序接口；`pycartcaas.core3d.io.save_vtk(solver,path)` 可将流场导入 ParaView。API 创建示例：

```python
from pycartcaas import CaseConfig3D, Solver3D
from pycartcaas.core3d.ib import ImmersedBoundary3D

cfg = CaseConfig3D(nx=64, ny=48, nz=48, length_x=8, length_y=6, length_z=6,
                   ns_flag=1, reference_velocity=.24, reference_length=.45,
                   reynolds=200, freestream_velocity=(0,0,.04))
solver = Solver3D.initialize(cfg)
s = solver.state
solver.ib = ImmersedBoundary3D(mesh, axes=(s.x,s.y,s.z), ns_flag=cfg.ns_flag,
                              omega=(0,0,.24))
solver.project_initial_boundary()
solver.run(steps=100)
```

## 如何解释声学结果

压力直接从三维可压缩流场三线性采样，没有使用声类比代替声传播。默认 `rho_inf=c_inf=1,p_inf=1/gamma`。在取样末半段，对自适应时间历史均匀重采样、线性去趋势并计算 Hann 周期图；报告真实窗口时长、频率分辨率和窗口内周期数。BPF 为 `B*|omega|/(2*pi)`，同时记录每波长网格点数和转过的圈数。频谱只分析求解器采样得到的静压，流体方程中不合成人工叶频声源。

探针记录的是瞬时静压，其波动可能同时含水动力压力与声压，靠近物体和尾迹的信号尤其如此；没有计算停滞总压。只有提供 `pressure_scale_pa=rho_phys*c_phys²`，才会换算以 20 μPa 为参考的 SPL；无此标定时输出无量纲压力 RMS 和 PSD。

基础圆球配置使用 Re=300，涡脱落配置 `sphere_re800_production.json` 使用 Re=800。Johnson & Patel 的原始研究在 Re≤200 发现轴对称定常尾迹，Re=210–270 为非轴对称定常尾迹，Re>270 出现非定常，Re=300 有周期性发卡涡脱落：[Flow past a sphere up to a Reynolds number of 300](https://doi.org/10.1017/S0022112098003206)。Re=250–1000 的可压缩低雷诺数结果另见 [Nagata 等，JFM 2020](https://doi.org/10.1017/jfm.2020.629)。算例用很小的初始横向速度扰动打破离散对称性，没有持续外加声源；必须通过晚期尾迹、横向力和不同计算窗口判断重复脱落。粗网格或过强滤波会抑制非定常。

论文第七章（PDF 第 176–183 页）同样使用无轴转子中弧面、表面节点法线和直接压力探针。论文算例有 8655 万体网格、使用 480 个 CPU 核，且论文本身说明其三维结果尚需收敛和实验验证。本实现提供可执行、可核查的三维求解器和有限时长计算；工程远场噪声结论仍需网格/时间步/计算域/吸收层敏感性、充分周期统计、尾缘处理及基准验证。

delta 耦合的数学背景见 [Peskin, The immersed boundary method](https://doi.org/10.1017/S0962492902000077)。

## 可选密度投影、初始场与边界诊断

`ib_density_mode="momentum"` 是默认的二维同源局部常密度近似。显式选择 `"exact"` 后使用论文式 (2.19)/(2.26) 的完整密度形式：

\[
A=I\operatorname{diag}(1/\rho)I^T,\qquad
A g=\mathbf u_w-I(\mathbf u),\qquad \Delta\mathbf m=I^Tg.
\]

Euler 分支仍在矩阵与力中作法向投影。默认 CPU 实现以固定几何 Gram 系统的 LU 为预条件作矩阵自由 CG，校验真实残差；静止壁面的投影动能不增。随机变密度场的能量恒等式、移动壁面功及常密度等价性均有独立测试。输出同时保留 `momentum_trace_wall_error` 与 `velocity_trace_wall_error`：两种插值在密度不均匀时不同，完整密度模式以真实 `I(u)` 作为验收约束；Euler 只检查法向分量。精确密度投影本身没有消除未解析的高波数振荡，因此它与下述粘性算子、ADCF 各自作为显式选项记录。

`ib_linear_solver="torch_exact"` 要求同时设置 `ib_density_mode="exact"`，并使用连续存储的 CUDA float64 状态。该路径缓存稀疏插值、转置及坐标，逐次使用当前密度重建影响矩阵并作 CUDA Cholesky；核查原始稀疏算子的残差，必要时迭代修正。没有 CPU 回退或自动正则化。在 1097 个表面节点的状态上，完整 IB apply 由 CPU 路径的 7.58 ms 降至 2.82 ms；五个完整流体/滤波/约束耦合步后 CPU/GPU 全状态最大差异为 6.76e-14。

## 直接粘性拉普拉斯与论文自适应滤波

默认 `viscous_scheme="composed"` 沿用二维的 DRP 一阶导数复合作法。其一阶中心导数在 Nyquist 模式为零，复合后也不能耗散该模式；降低全局滤波后，球体局部高波数扰动会失稳。显式设置 `"direct_laplacian"` 将牛顿应力中的对角扩散和能量中的动能/热传导扩散改为守恒六阶直接拉普拉斯，其余交叉应力保持 DRP 导数。连续的完整 N-S 方程和总能量通量不变。

对变系数扩散，离散为

\[
L_c f_i=\frac{1}{h^2}\sum_{m=1}^3 a_m\left[\frac{c_i+c_{i+m}}2(f_{i+m}-f_i)+\frac{c_i+c_{i-m}}2(f_{i-m}-f_i)\right],\quad
(a_1,a_2,a_3)=(3/2,-3/20,1/90).
\]

三个方向分别求和，周期条件下各守恒量全域积分不变。验证包括解析剪切衰减、变粘度制造解、棋盘模式耗散、动能转内能及 CPU/CUDA 双精度一致性。高阶离散含负的远邻系数，不宣称任意粗糙系数场下的最大值原理。

`dc_filter_enabled=true` 启用论文第 3.2.3 节、式 (3.7)–(3.12) 的压力探测自适应滤波，直接复用二维系数后扩展到 x/y/z。`dc_filter_threshold=1e-5`、`dc_filter_scale=1` 为默认值。每个方向重新计算压力传感器，以守恒面通量形式滤波五个守恒量；非周期边缘通量为零，并保留 DRP 所需的三层固定外缘。仅传感器权重限制在 [0,1]，密度、压力和状态不作截断。该滤波在每个 RK 投影前施加；平滑小振幅声波测试中传感器不激活，未解析局部高波数处才加强耗散。空间分辨率、时间步及滤波敏感性仍需独立检查。

球体可设置 `initial_condition="stokes_sphere"`：外部使用无散、无滑移的 Stokes 球速度，内部速度置零，然后推进完整有限 Re 可压缩 N-S 方程。该解析速度仅用于初始化，压力仍为正的均匀压力，没有把低 Re 解析流场冒充 Re=500 的解；表达式依据 [Cambridge Fluid Dynamics II，4.2 节](https://www.damtp.cam.ac.uk/user/examples/D23Le.pdf)。`seed_relative_amplitude` 决定一次性的初始横向扰动，默认 .002；Stokes 初始化时扰动平滑地限制在球外。初始扰动只施加一次，后续不施加持续周期力。

`examples/three_dimensional/configs/` 顶层海绵层配置的海绵强度为 20。专门的三维平面脉冲试验使用 x 向 160 点、y/z 周期，0.9 宽海绵、dx=.05、滤波 sigma=.01；返回压力峰值/出射峰值在强度 3、20、40 时分别为 8.89%、0.562%、0.0229%。这里同时计入了 DRP 向后群速度的高波数返回模态，单独查看入射特征量会严重低估回波。此结论只覆盖该脉冲与配置，不能外推为任意三维入射角、频率和平均流下的无反射保证。
