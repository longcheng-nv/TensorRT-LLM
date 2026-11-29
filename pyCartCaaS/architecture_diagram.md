# pyCartCaaS 架构图和数据流图

本文描述二维求解器（MVP 路径与严格 Core2D 路径）的架构与数据流；三维求解器
`pycartcaas/core3d/` 见 [docs/THREE_DIMENSIONAL.md](docs/THREE_DIMENSIONAL.md)。

## 1. 整体系统架构图

```mermaid
graph TB
    subgraph "用户接口层 User Interface"
        EX1[examples/run_acoustic_scattering_cpu.py]
        EX2[examples/run_core2d_strict_scattering.py]
        TEST[tests/<br/>含 test_core2d_equivalence.py<br/>rtol=1e-12 指纹锁]
    end

    subgraph "求解器层 Solver Layer"
        subgraph "MVP路径 MVP Path"
            MVP_SOLVER[CartCaaSSolver<br/>solver.py]
            MVP_CONFIG[CaseConfig<br/>config.py]
            MVP_STATE[FlowState<br/>state.py]
        end
        
        subgraph "严格Core2D路径 Strict Core2D Path"
            F2D_SOLVER[Solver2D<br/>core2d/solver.py]
            F2D_CONFIG[CaseConfig2D<br/>core2d/config.py]
            F2D_STATE[State2D<br/>core2d/state.py]
        end
    end

    subgraph "数值核心层 Numerical Core"
        subgraph "时间推进 Time Integration"
            LDDRK[LDDRK时间步进<br/>lddrk.py]
            F2D_LDDRK[Core2D LDDRK<br/>core2d/lddrk.py]
        end
        
        subgraph "空间离散 Spatial Discretization"
            STENCIL[DRP7导数<br/>stencil.py]
            EULER[Euler RHS<br/>euler.py]
            QFGH[Q/F/G转换<br/>core2d/fluxes.py]
            VISC[粘性项<br/>core2d/viscous.py]
        end
        
        subgraph "边界处理 Boundary Treatment"
            HALO[Halo交换<br/>halo.py]
            PML_MVP[PML阻尼<br/>pml.py]
            PML_F2D[PML源项<br/>core2d/pml.py]
        end
        
        subgraph "物理模型 Physical Models"
            IB[浸入边界法<br/>core2d/ib.py]
            BODY[物体运动<br/>core2d/body_moving.py]
            FILTER[高阶滤波<br/>core2d/filter.py<br/>core2d/dc_filter.py]
        end
    end

    subgraph "基础设施层 Infrastructure"
        BACKEND[后端接缝 Backend Seam<br/>backend.py<br/>NumPy默认 / PyTorch CPU·CUDA<br/>get_backend·infer_backend·asarray·xp]
        MESH[网格布局<br/>mesh.py<br/>core2d/mesh.py]
        OPERATORS[算子注册<br/>operators.py]
        IO[I/O工具<br/>io.py]
    end

    subgraph "GPU 内核 GPU Kernels (torch + CUDA)"
        STAGE_K[融合 DRP7+残差<br/>core2d/stage_kernels.py<br/>Triton / CuTe DSL]
        VISC_K[融合粘性项<br/>core2d/viscous_kernels.py<br/>Triton / CuTe DSL]
        GRAPH[整步 CUDA Graph<br/>core2d/cuda_graph.py]
    end

    %% 连接关系
    EX1 --> MVP_SOLVER
    EX2 --> F2D_SOLVER
    TEST --> MVP_SOLVER
    TEST --> F2D_SOLVER
    
    MVP_SOLVER --> MVP_CONFIG
    MVP_SOLVER --> MVP_STATE
    MVP_SOLVER --> LDDRK
    MVP_SOLVER --> EULER
    
    F2D_SOLVER --> F2D_CONFIG
    F2D_SOLVER --> F2D_STATE
    F2D_SOLVER --> F2D_LDDRK
    F2D_SOLVER --> QFGH
    F2D_SOLVER --> VISC
    F2D_SOLVER --> IB
    F2D_SOLVER --> BODY
    F2D_SOLVER --> FILTER
    
    LDDRK --> STENCIL
    F2D_LDDRK --> STENCIL
    F2D_LDDRK --> QFGH
    F2D_LDDRK --> PML_F2D
    F2D_LDDRK --> VISC
    
    EULER --> STENCIL
    EULER --> HALO
    EULER --> PML_MVP
    
    QFGH --> MESH
    
    MVP_STATE --> BACKEND
    F2D_STATE --> MESH

    %% 后端: 严格路径每步内核后端中立 (numpy / torch)
    F2D_STATE --> BACKEND
    F2D_LDDRK --> BACKEND
    QFGH --> BACKEND
    PML_F2D --> BACKEND
    FILTER --> BACKEND
    IB --> BACKEND
    MESH --> BACKEND
    STENCIL --> BACKEND

    OPERATORS --> BACKEND
    OPERATORS --> STENCIL
    
    %% GPU 内核: stage_kernel / use_cuda_graphs 选择
    F2D_LDDRK -.stage_kernel.-> STAGE_K
    VISC -.-> VISC_K
    F2D_SOLVER -.use_cuda_graphs.-> GRAPH

    %% ---- 主题配色 ----
    classDef ui fill:#eceff1,color:#37474f,stroke:#90a4ae,stroke-width:1.5px;
    classDef mvp fill:#e3f2fd,color:#0d47a1,stroke:#1976d2,stroke-width:2px;
    classDef f2d fill:#fff3e0,color:#e65100,stroke:#fb8c00,stroke-width:2px;
    classDef core fill:#ffe0b2,color:#bf360c,stroke:#f57c00,stroke-width:1.5px;
    classDef backend fill:#e8f5e9,color:#1b5e20,stroke:#2e7d32,stroke-width:3px;
    classDef infra fill:#f1f8e9,color:#33691e,stroke:#7cb342,stroke-width:1.5px;
    classDef gpu fill:#f3e5f5,color:#4a148c,stroke:#8e24aa,stroke-width:2px;

    class EX1,EX2,TEST ui;
    class MVP_SOLVER,MVP_CONFIG,MVP_STATE,LDDRK,EULER,PML_MVP,HALO mvp;
    class F2D_SOLVER,F2D_CONFIG,F2D_STATE,F2D_LDDRK,QFGH,VISC,PML_F2D,IB,BODY,FILTER f2d;
    class STENCIL core;
    class BACKEND backend;
    class MESH,OPERATORS,IO infra;
    class STAGE_K,VISC_K,GRAPH gpu;
```

## 2. 严格Core2D求解器数据流图

```mermaid
flowchart TD
    START([开始 Start]) --> INIT[初始化配置<br/>CaseConfig2D]
    
    INIT --> ALLOC
    
    ALLOC[分配状态数组<br/>State2D.allocate<br/>经 backend.zeros/full]
    ALLOC --> INIT_MESH[构建网格 主机NumPy<br/>或 Solver2D.initialize 传入 mesh=<br/>mesh_x, mesh_y, jacobian, xi_x, eta_y<br/>mesh.to_backend 搬运度规到设备]
    
    INIT_MESH --> INIT_FLOW[初始化流场<br/>u, v, w, p, rho]
    INIT_FLOW --> INIT_SOURCE[施加初始压力源<br/>高斯脉冲]
    
    INIT_SOURCE --> GET_Q[原始变量→守恒变量<br/>update_conservative_variables<br/>u,v,w,p,rho → Q1-Q5]
    
    GET_Q --> BUILD_IB[构建浸入边界 build_cylinder_ib<br/>主机装配散布算子 S（dense / sparse）+ 效应矩阵<br/>→ 转到后端设备；ib_flag=0 时无物体]
    
    BUILD_IB --> TIME_LOOP{"时间循环<br/>iteration &lt; total_steps?"}
    
    TIME_LOOP -->|否| OUTPUT_FINAL[输出最终结果]
    OUTPUT_FINAL --> END([结束 End])
    
    TIME_LOOP -->|是| BODY_MOVE[物体运动更新（步末时刻 t+dt）<br/>apply_body_moving<br/>强迫振荡/自由振荡]
    
    BODY_MOVE --> PERIODIC_SRC[施加周期性源<br/>_apply_periodic_source]
    
    PERIODIC_SRC --> UVW_TO_Q[原始变量→守恒变量<br/>update_conservative_variables<br/>u,v,w,p,rho → Q1-Q5, F, G]
    
    UVW_TO_Q --> STAGE_SRC0["步首源项 evaluate_stage_sources<br/>PML S/SAu + 体内固体阻尼（可选，solid_damping_flag 默认 0）+ VSAD<br/>再 viscosity_stress_term（ns_flag=1）"]
    
    STAGE_SRC0 --> LDDRK_STEP[LDDRK时间步进<br/>lddrk_step_2d<br/>6/5 级交替：奇数步 6 级、偶数步 5 级]
    
    subgraph "LDDRK子步骤 LDDRK Substeps"
        direction TB
        LDDRK_START[开始LDDRK阶段循环] --> SCALE_K["缩放残差 K, KAu<br/>K *= alpha_i"]
        
        SCALE_K --> FLUX_X["X方向通量导数<br/>DRP7(F) → dF/dx<br/>fused_drp_residual，稠密浮点掩码 x_region"]
        FLUX_X --> FLUX_Y["Y方向通量导数<br/>DRP7(G) → dG/dy<br/>fused_drp_residual"]
        
        FLUX_Y --> PML_SUB["减去源项（上一阶段末/步首求得）<br/>K -= S, KAu -= SAu<br/>稠密 sigma 带 无布尔散射"]
        
        PML_SUB --> UPDATE_Q["更新守恒变量<br/>Q += beta_i * K<br/>Au += beta_i * KAu"]
        
        UPDATE_Q --> LAST_STAGE{末级?}
        LAST_STAGE -->|是| LDDRK_END[LDDRK完成]
        LAST_STAGE -->|否| COUPLED_IB{"子级耦合 IB?<br/>coupled_flag=1（示例脚本默认）"}
        COUPLED_IB -->|是| SUB_IB["update_primitive_variables<br/>forcing_solver（累加 cl/cd）"]
        COUPLED_IB -->|否| FILTER_STAGE
        SUB_IB --> FILTER_STAGE{阶段内滤波?<br/>coupled_filter_enabled}
        FILTER_STAGE -->|是| APPLY_FILTER["应用滤波器<br/>sigma(t+dt)，度规一致 Q/J 形式"]
        FILTER_STAGE -->|否| Q_TO_FGH
        APPLY_FILTER --> Q_TO_FGH
        
        Q_TO_FGH["守恒变量→通量<br/>update_fluxes<br/>Q → F, G"]
        
        Q_TO_FGH --> STAGE_SRC["阶段源项 evaluate_stage_sources<br/>PML + 体内阻尼（可选，默认关）+ VSAD，再粘性项"]
        STAGE_SRC --> SCALE_K
    end
    
    LDDRK_STEP --> LDDRK_START
    LDDRK_END --> Q_TO_UVW
    
    Q_TO_UVW[守恒变量→原始变量<br/>update_primitive_variables<br/>Q1-Q5 → u,v,w,p,rho]
    
    Q_TO_UVW --> IB_FORCE["浸入边界强迫 forcing_solver（末级）<br/>插值 S@field / 求解效应矩阵方程<br/>散布 Sᵀ@force 均为矩阵运算<br/>cl/cd = −(Σ子级 + 末级)·2/Ma² + 体内阻尼动量汇 cl_damp/cd_damp（仅 solid_damping_flag=1 时非零）<br/>（force_includes_damping=True 默认；solid_damping.solid_damping_force）"]
    
    IB_FORCE --> FILTER_MAIN{主循环滤波?<br/>每 filter_interval 步（默认 2）}
    FILTER_MAIN -->|是| APPLY_MAIN_FILTER[应用保守变量滤波<br/>filter.py（dc_filter_flag=1 时接 dc_filter.py）]
    FILTER_MAIN -->|否| UPDATE_TIME
    APPLY_MAIN_FILTER --> UPDATE_TIME
    
    UPDATE_TIME[更新时间和迭代<br/>time += dt<br/>iteration += 1]
    
    UPDATE_TIME --> SAVE_CHECK{"保存输出?<br/>iteration % save_every == 0"}
    SAVE_CHECK -->|是| SAVE_DATA[保存压力场<br/>pressure_step_*.npy]
    SAVE_CHECK -->|否| TIME_LOOP
    SAVE_DATA --> TIME_LOOP

    %% ---- 主题配色 ----
    classDef entry fill:#37474f,color:#ffffff,stroke:#263238,stroke-width:1px;
    classDef setup fill:#f1f8e9,color:#33691e,stroke:#7cb342,stroke-width:1.5px;
    classDef conv fill:#e1f5fe,color:#01579b,stroke:#0288d1,stroke-width:2px;
    classDef compute fill:#fff8e1,color:#5d4037,stroke:#ffb300,stroke-width:1.5px;
    classDef ib fill:#ffe0b2,color:#bf360c,stroke:#f57c00,stroke-width:2px;
    classDef decision fill:#ede7f6,color:#311b92,stroke:#5e35b1,stroke-width:2px;

    class START,END entry;
    class TIME_LOOP,LAST_STAGE,COUPLED_IB,FILTER_STAGE,FILTER_MAIN,SAVE_CHECK decision;
    class INIT,ALLOC,INIT_MESH,INIT_FLOW,INIT_SOURCE,BUILD_IB,BODY_MOVE,PERIODIC_SRC,UPDATE_TIME,SAVE_DATA,OUTPUT_FINAL setup;
    class GET_Q,UVW_TO_Q,Q_TO_UVW,Q_TO_FGH conv;
    class LDDRK_STEP,LDDRK_START,SCALE_K,FLUX_X,FLUX_Y,PML_SUB,UPDATE_Q,APPLY_FILTER,LDDRK_END compute;
    class IB_FORCE,APPLY_MAIN_FILTER ib;
```

## 3. MVP求解器数据流图

```mermaid
flowchart TD
    START([开始 Start]) --> CONFIG[创建配置<br/>CaseConfig<br/>GridConfig, PhysicsConfig, RuntimeConfig]
    
    CONFIG --> INIT_SOLVER[初始化求解器<br/>CartCaaSSolver.initialize]
    
    INIT_SOLVER --> ALLOC_STATE[分配流场状态<br/>FlowState.allocate]
    
    ALLOC_STATE --> SELECT_BACKEND{选择后端}
    SELECT_BACKEND -->|numpy| NUMPY[NumPy后端]
    SELECT_BACKEND -->|torch| TORCH[PyTorch后端]
    SELECT_BACKEND -->|triton| TRITON[Triton后端]
    SELECT_BACKEND -->|cute_dsl| CUTE[CuTe DSL后端]
    
    NUMPY --> INIT_FIELDS
    TORCH --> INIT_FIELDS
    TRITON --> INIT_FIELDS
    CUTE --> INIT_FIELDS
    
    INIT_FIELDS[初始化场变量<br/>均匀流 + 压力脉冲]
    
    INIT_FIELDS --> PRIM_TO_CONS[原始变量→守恒变量<br/>primitive_to_conservative<br/>rho,u,v,w,p → q1-q5]
    
    PRIM_TO_CONS --> FILL_HALO1[填充周期性边界<br/>fill_periodic_halo]
    
    FILL_HALO1 --> MAKE_OPS[创建算子注册表<br/>make_operator_registry]
    
    MAKE_OPS --> TIME_LOOP{"时间循环<br/>iteration &lt; steps?"}
    
    TIME_LOOP -->|否| DIAGNOSTICS[计算诊断量<br/>mass, energy, pressure_linf]
    DIAGNOSTICS --> END([结束 End])
    
    TIME_LOOP -->|是| STEP[执行时间步<br/>solver.step]
    
    subgraph "时间步子过程 Step Substeps"
        direction TB
        STEP_START[开始步进] --> LDDRK_LOOP[LDDRK阶段循环<br/>5或6阶段]
        
        LDDRK_LOOP --> RHS_CALL[计算RHS<br/>euler_rhs]
        
        subgraph "Euler RHS计算"
            direction TB
            RHS_START[开始RHS] --> FILL_HALO2[填充Halo边界]
            FILL_HALO2 --> CONS_TO_PRIM[守恒变量→原始变量<br/>conservative_to_primitive<br/>q1-q5 → rho,u,v,w,p]
            
            CONS_TO_PRIM --> FLUX_X_MVP["计算X方向通量<br/>flux_x = rho*u, rho*u^2+p, ..."]
            FLUX_X_MVP --> DRP_X[DRP7导数<br/>dFlux_x/dx]
            
            DRP_X --> CHECK_Y{"ny &gt; 1?"}
            CHECK_Y -->|是| FLUX_Y_MVP[计算Y方向通量]
            CHECK_Y -->|否| CHECK_Z
            FLUX_Y_MVP --> DRP_Y[DRP7导数<br/>dFlux_y/dy]
            DRP_Y --> CHECK_Z
            
            CHECK_Z{"nz &gt; 1?"}
            CHECK_Z -->|是| FLUX_Z_MVP[计算Z方向通量]
            CHECK_Z -->|否| PML_DAMP
            FLUX_Z_MVP --> DRP_Z[DRP7导数<br/>dFlux_z/dz]
            DRP_Z --> PML_DAMP
            
            PML_DAMP[PML阻尼<br/>operators.pml_damping]
            PML_DAMP --> RHS_END[返回RHS]
        end
        
        RHS_CALL --> RHS_START
        RHS_END --> IBM_HOOK
        
        IBM_HOOK[浸入边界钩子<br/>body_force.apply]
        
        IBM_HOOK --> UPDATE_LDDRK["LDDRK更新<br/>q_new = q + beta * K"]
        
        UPDATE_LDDRK --> NEXT_STAGE{下一阶段?}
        NEXT_STAGE -->|是| LDDRK_LOOP
        NEXT_STAGE -->|否| FILL_HALO3
        
        FILL_HALO3[填充周期性边界<br/>fill_periodic_halo]
        
        FILL_HALO3 --> UPDATE_TIME_MVP[更新时间<br/>time += dt<br/>iteration += 1]
    end
    
    STEP --> STEP_START
    UPDATE_TIME_MVP --> TIME_LOOP

    %% ---- 主题配色 ----
    classDef entry fill:#37474f,color:#ffffff,stroke:#263238,stroke-width:1px;
    classDef setup fill:#f1f8e9,color:#33691e,stroke:#7cb342,stroke-width:1.5px;
    classDef conv fill:#e1f5fe,color:#01579b,stroke:#0288d1,stroke-width:2px;
    classDef compute fill:#fff8e1,color:#5d4037,stroke:#ffb300,stroke-width:1.5px;
    classDef ib fill:#ffe0b2,color:#bf360c,stroke:#f57c00,stroke-width:2px;
    classDef decision fill:#ede7f6,color:#311b92,stroke:#5e35b1,stroke-width:2px;
    classDef backend fill:#e8f5e9,color:#1b5e20,stroke:#2e7d32,stroke-width:2px;

    class START,END entry;
    class SELECT_BACKEND,TIME_LOOP,CHECK_Y,CHECK_Z,NEXT_STAGE decision;
    class NUMPY,TORCH,TRITON,CUTE backend;
    class CONFIG,INIT_SOLVER,ALLOC_STATE,INIT_FIELDS,FILL_HALO1,MAKE_OPS,FILL_HALO2,FILL_HALO3,UPDATE_TIME_MVP,DIAGNOSTICS setup;
    class PRIM_TO_CONS,CONS_TO_PRIM conv;
    class STEP,STEP_START,LDDRK_LOOP,RHS_CALL,RHS_START,FLUX_X_MVP,DRP_X,FLUX_Y_MVP,DRP_Y,FLUX_Z_MVP,DRP_Z,PML_DAMP,RHS_END,UPDATE_LDDRK compute;
    class IBM_HOOK ib;
```

## 4. 模块依赖关系图

```mermaid
graph LR
    subgraph "核心数值模块 Core Numerical Modules"
        STENCIL[stencil.py<br/>DRP7导数]
        LDDRK_CORE[lddrk.py<br/>LDDRK系数]
        CONSERVATIVE[conservative.py<br/>守恒/原始变量转换]
    end
    
    subgraph "MVP求解器模块 MVP Solver Modules"
        SOLVER_MVP[solver.py]
        EULER_MVP[euler.py]
        STATE_MVP[state.py]
        CONFIG_MVP[config.py]
    end
    
    subgraph "Core2D求解器模块 Core2D Solver Modules"
        SOLVER_F2D[core2d/solver.py]
        LDDRK_F2D[core2d/lddrk.py]
        QFGH[core2d/fluxes.py]
        PML_F2D[core2d/pml.py]
        IB_F2D[core2d/ib.py]
        FILTER_F2D[core2d/filter.py]
        MESH_F2D[core2d/mesh.py]
        STATE_F2D[core2d/state.py]
        CONFIG_F2D[core2d/config.py]
        BODY[core2d/body_moving.py]
    end
    
    subgraph "基础设施 Infrastructure"
        BACKEND[backend.py]
        MESH[mesh.py]
        HALO[halo.py]
        OPERATORS[operators.py]
        IO[io.py]
    end
    
    %% MVP依赖
    SOLVER_MVP --> STATE_MVP
    SOLVER_MVP --> CONFIG_MVP
    SOLVER_MVP --> EULER_MVP
    SOLVER_MVP --> LDDRK_CORE
    EULER_MVP --> STENCIL
    EULER_MVP --> CONSERVATIVE
    EULER_MVP --> OPERATORS
    STATE_MVP --> BACKEND
    STATE_MVP --> MESH
    STATE_MVP --> CONSERVATIVE
    STATE_MVP --> HALO
    OPERATORS --> BACKEND
    OPERATORS --> STENCIL
    
    %% Core2D依赖
    SOLVER_F2D --> STATE_F2D
    SOLVER_F2D --> CONFIG_F2D
    SOLVER_F2D --> LDDRK_F2D
    SOLVER_F2D --> QFGH
    SOLVER_F2D --> IB_F2D
    SOLVER_F2D --> FILTER_F2D
    SOLVER_F2D --> BODY
    
    LDDRK_F2D --> LDDRK_CORE
    LDDRK_F2D --> STENCIL
    LDDRK_F2D --> QFGH
    LDDRK_F2D --> PML_F2D
    LDDRK_F2D --> FILTER_F2D
    
    QFGH --> MESH_F2D
    STATE_F2D --> MESH_F2D
    IB_F2D --> MESH_F2D
    
    %% 共享依赖
    MESH_F2D --> MESH
    FILTER_F2D --> STENCIL

    %% 后端 (每步内核后端中立)
    STATE_F2D --> BACKEND
    SOLVER_F2D --> BACKEND
    LDDRK_F2D --> BACKEND
    QFGH --> BACKEND
    PML_F2D --> BACKEND
    IB_F2D --> BACKEND
    FILTER_F2D --> BACKEND
    MESH_F2D --> BACKEND
    STENCIL --> BACKEND

    %% ---- 主题配色 ----
    classDef core fill:#ffe0b2,color:#bf360c,stroke:#f57c00,stroke-width:1.5px;
    classDef mvp fill:#e3f2fd,color:#0d47a1,stroke:#1976d2,stroke-width:2px;
    classDef f2d fill:#fff3e0,color:#e65100,stroke:#fb8c00,stroke-width:2px;
    classDef backend fill:#e8f5e9,color:#1b5e20,stroke:#2e7d32,stroke-width:3px;
    classDef infra fill:#f1f8e9,color:#33691e,stroke:#7cb342,stroke-width:1.5px;

    class STENCIL,LDDRK_CORE,CONSERVATIVE core;
    class SOLVER_MVP,EULER_MVP,STATE_MVP,CONFIG_MVP mvp;
    class SOLVER_F2D,LDDRK_F2D,QFGH,PML_F2D,IB_F2D,FILTER_F2D,MESH_F2D,STATE_F2D,CONFIG_F2D,BODY f2d;
    class BACKEND backend;
    class MESH,HALO,OPERATORS,IO infra;
```

## 5. 关键数据结构

### 5.1 FlowState (MVP路径)
```python
FlowState:
  - config: CaseConfig
  - backend: Backend (NumPy/PyTorch)
  - layout: FieldLayout (网格布局)
  - q: dict[str, Array]  # q1-q5 守恒变量
  - pml: dict[str, Array]  # PML辅助变量
```

### 5.2 State2D (严格Core2D路径)
```python
State2D:
  - config: CaseConfig2D
  - backend: Backend           # numpy(默认) / torch, 数组命名空间 xp
  - mesh: Mesh2D        # 度规数组经 mesh.to_backend 落到后端
  - u, v, w, p, rho: 原始变量   # 后端数组 (numpy/torch)
  - q: dict[str, Array]  # Q1-Q5 守恒变量
  - f, g: dict[str, Array]  # F, G 通量
  - au: dict[str, Array]  # au11-au25 PML辅助变量
  - s, sau: dict[str, Array]  # S, SAu PML源项
  - q_stack, f_stack, g_stack, s_stack: (5, ny, nx) 堆叠张量
  - au_stack, sau_stack: (10, ny, nx) 堆叠张量
    # 上面各字典为堆叠张量的逐变量视图; 只能原位写入 ([...]/[:]/增量赋值), 不可重新绑定
  # 访问器 mesh_x/mesh_y/shape/physical_pressure 等代理到 mesh
```

### 5.3 IBData (浸入边界数据)
```python
IBData:
  - points: 拉格朗日点坐标 (主机NumPy 几何)
  - normals: 法向量 (主机NumPy)
  - cell_s: 单元弧长
  - effect_range: 每点影响窗口 (主机索引, init 固定)
  - matrix: 效应矩阵 (后端数组, 供线性求解)
  - surf_uvw: 壁面速度 (运动物体每步更新)
  - points_per_body: 各物体点数
  - spread: 散布算子 S (L, ny*nx) 后端数组
           # operator_mode: "dense"(默认) / "sparse"(窗口化稀疏 CSR)
           # 物体移动时置 None, 下一次强迫按当前点位重建
```

## 6. 算法流程关键点

### 6.1 LDDRK时间推进 (5阶或6阶)
```
for stage i in 1..N:
    K *= alpha[i]
    K -= dt * RHS(Q)
    Q += beta[i] * K
```

### 6.2 DRP7空间导数
- 内部点: 7点中心差分
- 边界点: 优化的单边模板
- 色散关系保持特性

### 6.3 PML边界条件
- 多项式衰减系数 sigma_x, sigma_y
- 分裂辅助变量 au11-au25, 源项 S, SAu
- **稠密浮点掩码**替代布尔花式索引: `kau -= dt*dfx*x_region`,
  其中 `x_region=(sigma_x>0)*core_region`; 因带外恒为 0, 与布尔索引写法位级一致,
  且为合并访存的稠密向量化

### 6.4 浸入边界法
预计算散布算子 `S[l, iy*nx+ix]`（离散 delta 核逐格求值），插值、求解与散布均为矩阵运算:
1. 插值: `u1 = δ²·(S @ (ρu)flat)` 欧拉→拉格朗日
2. 求解: `xp.linalg.solve(matrix, normal_du)` 线性系统求力（torch 后端缓存 LU 分解）
3. 散布: `Δu = dt·(Sᵀ @ fx)/ρ` 力→欧拉网格
- 主机装配 S/matrix → `backend.asarray` 转设备; 运动物体每步重建 S
  （细网格上的运动物体宜用 `operator_mode="sparse"`）

## 7. 输出文件结构

```
output/
├── acoustic_scattering_cpu/
│   ├── pressure_fields/
│   │   └── pressure_step_*.npy
│   ├── pressure_timeseries.npy
│   └── pressure_scattering.gif
└── core2d_strict_scattering/
    ├── pressure_fields/
    │   └── pressure_step_*.npy
    ├── pressure_timeseries.npy
    ├── diagnostics.npy
    ├── probe_pressure_history.csv
    ├── probe_pressure_history.png
    ├── color_limits.txt
    ├── pressure_scattering.gif
    └── pressure_scattering_contours.gif
```

## 8. 后端与主机/设备分工

严格路径的每步计算对后端中立：NumPy 默认路径与 PyTorch（CPU/CUDA）路径执行同一算法。
`tests/test_core2d_equivalence.py` 以 `rtol=1e-12` 的指纹锁定 NumPy 结果，并检查 torch-CPU
与 NumPy 逐点一致、CUDA Graph 重放与 eager 步进一致。

### 8.1 后端接缝与主机/设备分工

```mermaid
flowchart LR
    subgraph HOST["主机 Host · NumPy · 一次性/几何"]
        GEO["网格生成 mesh<br/>IB points/normals<br/>effect_range searchsorted<br/>散布算子 S / matrix 装配"]
    end
    subgraph DEV["设备 Device · backend.xp · 每步热路径"]
        FIELDS["场张量 u,v,p,rho,q,f,g,au"]
        K1["DRP7 / LDDRK / PML<br/>通量重建 / filter"]
        K2["IB matmul<br/>S@field · Sᵀ@force · xp.linalg.solve"]
    end
    BK["Backend 接缝<br/>numpy默认 / torch CPU·CUDA"]

    GEO -->|backend.asarray 转设备| FIELDS
    GEO -->|asarray| K2
    FIELDS --> K1 --> FIELDS
    FIELDS --> K2 --> FIELDS
    BK -. xp/asarray/zeros .-> K1
    BK -. xp/asarray .-> K2

    %% ---- 主题配色 ----
    classDef host fill:#eceff1,color:#37474f,stroke:#90a4ae,stroke-width:1.5px;
    classDef dev fill:#fff8e1,color:#5d4037,stroke:#ffb300,stroke-width:1.5px;
    classDef backend fill:#e8f5e9,color:#1b5e20,stroke:#2e7d32,stroke-width:3px;

    class GEO host;
    class FIELDS,K1,K2 dev;
    class BK backend;

    style HOST fill:#eceff1,stroke:#b0bec5,stroke-width:1px;
    style DEV fill:#fff3e0,stroke:#ffcc80,stroke-width:1px;
```

- **Backend 接缝**：`State2D.backend` 持有数组命名空间 `xp`；分配经
  `backend.zeros/full`；`config.backend/device` 选择 numpy 或 torch（cpu/cuda）。CUDA 上
  `stage_kernel="auto"` 选用融合 Triton 内核（`"cute_dsl"` / `"reference"` 可选），
  `use_cuda_graphs=True` 以 CUDA Graph 重放整步（静止物体）。
- **主机/设备分工**：复杂网格生成、IB 几何与索引（`searchsorted`）、散布算子的
  标量装配留在 NumPy 主机（一次性/几何）；每步**场计算**全部经 `backend.xp`
  在设备上完成（DRP7 / LDDRK / PML / 通量重建 / filter / IB matmul）。
- **位级一致依据**：默认 numpy 时 `backend.xp == np`、`asarray` 为恒等、稠密掩码
  乘 `1.0/0.0` 与加 `0.0` 在 IEEE-754 下精确。

### 8.2 关键不变量（回归测试）

- `tests/test_core2d_equivalence.py`：mach=0 / 0.2 指纹
  (p_min/p_max/pressure_linf/mass/sumsq) 锁定 `rtol=1e-12`；后端契约
  （默认 numpy；torch-CPU 与 numpy 逐点一致；CUDA Graph 与 eager 一致）。
- `tests/test_stage_kernels.py`、`tests/test_operator_golden.py`：Triton / CuTe DSL 融合内核与
  参考实现只差舍入（FMA 收缩等），由 `rtol=1e-12` 的对比与 golden 数据把关。
- 运动物体：`apply_body_moving` 移动后置 `ib.spread = None`，下一次强迫按当前点位
  重建散布算子。
