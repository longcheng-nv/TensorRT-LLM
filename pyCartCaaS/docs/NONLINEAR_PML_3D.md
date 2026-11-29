# 三维 nonlinear PML

三维算例默认使用 `boundary_condition="nonlinear_pml"`。多项式海绵层可通过
`boundary_condition="sponge"`（`sponge_cells`、`sponge_strength`）选择，`"farfield"`
不设吸收层。

实现依据作者博士论文附录 D（印刷页179–180）式 A20–A23，源项和辅助变量推进流程与
二维 `core2d/pml.py` 一致。论文第3.2.1节明确选用 Euler 形式的
nonlinear PML，包括 N-S 算例。完整热 N-S 的坐标拉伸还需要速度/温度梯度
记忆变量，可参见 [Zhou & Wang (2010), §4.2](https://cfd.ku.edu/papers/2010-jcp-pml.pdf)；
本实现采用的论文方案没有这些梯度记忆变量。

令 `a_j` 为方向 `j` 的五分量守恒辅助变量，`F_j` 为无粘 Euler 通量：

```text
S_j = sigma_j [a_j + beta_j (F_j(Q) - F_j(Q_inf))]
Q_t = sum_j (L_j(Q) - S_j)
a_j,t = L_j(Q) - S_j                  (仅 sigma_j > 0 的方向层)
beta_j = U_inf,j / (1 - |U_inf|^2)
sigma_j = sigma_max [max(0, 1 - distance_in_cells / pml_cells)]^exponent
```

声速无量纲化为1。默认 `sigma_max=20`、`exponent=4`。`L_j` 是该方向的
负通量散度。NS物理区保留完整应力、能量和热传导；层内 `mu=kappa=0`，
接口跨界黏性通量的散度同时进入主变量和方向辅助变量。这与二维路径的离散流程
一致。它应称为 **Euler-form nonlinear PML applied to N-S interior**，不能称为
包含完整黏性坐标变换的热 N-S PML。

PML 的 N-S 算例显式采用 `viscous_scheme="energy_stable"`。直接六阶
变系数Laplacian（`viscous_scheme="direct_laplacian"`）在二值黏性掩码处存在正特征模；
仅限幅标量扩散仍不能保证完整应力算子稳定。因此 energy_stable 离散以标准六阶中心梯度
及其负伴随构造完整应力，并添加三个非负加权平方形式：

```text
D6 = (3/4, -3/20, 1/60) 的反对称中心差分
L_mu = D6 mu D6 - sum_(m=4,5,6) c_m/h^2 (delta_+^m)^T mu_mid (delta_+^m)
c_4=1/80, c_5=1/600, c_6=1/3600
```

任意非负黏性权重下，该修正不会增加扰动动能。常系数时标量算子与六阶
直接Laplacian完全相同，保留Nyquist黏性耗散；在光滑变系数和光滑解下保持六阶一致性；二值黏性接口处的结论是能量稳定，不据此声称间断解仍有六阶收敛。
热通量采用相同构造，总能量修正按动能和温度分别以守恒伴随形式计算。
无粘Euler通量仍采用DRP7。黏性格式只改变黏性项的离散，物理黏性、Re、Pr 与 IB 力算法
不变；因此与采用其他黏性格式的海绵层算例比较时，不是只改边界的单因素对比。

参考流必须静止或沿单一 x/y/z 轴、且亚声速。转子沿 z 的来流使用 `beta_z`；
负方向来流的 beta 保留负号。当前显式拒绝斜向平均流，避免把仅作时间变换
的轴向公式误用于仍含空间交叉项的斜流。扰动和声波可以斜向传播。

主变量和15个方向辅助分量用相同 SSPRK3 阶段同步推进。辅助变量在方向层
之外严格为零；吸收层最外三格统一参考态终止。ADCF、背景滤波和浸入边界
投影的定义与无 PML 时相同。任一阶段失败时，主状态和辅助状态一起回滚，不裁剪或
重置不稳定状态。

多 GPU 按全局位置构造 sigma，只在真实外边界建层。内部 slab 接口继续交换
六层物理守恒变量 halo；辅助方程无空间导数，因此无需辅助 halo。NS层掩码
覆盖物理变量的 padded 范围，保证跨分块梯度一致。PML时间步预算包含耦合
源项的刚性，显存预估包含辅助变量、RK阶段和中间张量。

检查点保存全部方向辅助变量、参考流、beta、层配置和模型版本。PML续算不得
从缺少辅助变量的海绵层检查点静默开始。不含 `boundary_condition` 的案例字典通过
`CaseConfig3D.from_dict` 读入时按海绵层处理；直接构造 `CaseConfig3D` 时默认PML。
建议始终显式给出 `pml_cells`；未给出时层宽取 `sponge_cells`。

nonlinear PML 在有限网格、有限厚度和有限幅扰动下仍需测量反射；“PML”不表示
所有频率、角度和扰动幅度都数值零反射。验证时以同间距扩大域作参考，比较
物理区压力/速度/密度误差，并与海绵层和固定远场对照，另作独立分块/续算检查。
