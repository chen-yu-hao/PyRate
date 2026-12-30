# 输入格式说明（TOML 与 Polyrate Legacy）

## 1. `[calculation]`

```toml
[calculation]
name = "reaction name"
temperatures_k = [200.0, 300.0, 600.0]
method = "cvt"             # tst | cvt | cus | muvt | us | all
tunneling = "sct"          # none | wigner | wkb | zct | mepsag | sct | cd-scsag | eckart | omt | comt | muomt（后三者在 LCT 实现前等同 sct）
standard_pressure_bar = 1.0
rate_unit = "cm^3 molecule^-1 s^-1"

# 可选：为所有物种和路径点提供全局默认值（单物种表内同名字段可覆盖）
mass_convention = "iupac"  # iupac | polyrate
frequency_scale = 1.0
frequency_floor_cm1 = 0.0
```

- 压力也可用 `standard_pressure_pa`（单位 `Pa`）；当 `standard_pressure_pa` 与 `standard_pressure_bar` 同时出现时，Pa 值优先。
- `rate_unit` 支持 `"auto"`（默认）、`"SI"`、单分子 `"s^-1"`，以及双分子 `"m^3 mol^-1 s^-1"`、`"cm^3 mol^-1 s^-1"`、`"L mol^-1 s^-1"`、`"cm^3 molecule^-1 s^-1"`。

## 2. `[[reactants]]` / `[[products]]`

每个反应物（1 或 2 个）与可选产物使用 array table：

```toml
[[reactants]]
name = "HD"
electronic_energy_kj_mol = 0.0
symmetry_number = 1
include_zpe = true
frequencies_cm1 = [3813.0]
frequency_scale = 1.0
frequency_floor_cm1 = 0.0
anharmonicities_cm1 = [91.6]  # 可选：一阶 Morse 非谐常数 ω_e x_e (cm^-1)

atoms = [
  {symbol = "H", xyz = [-0.37, 0.0, 0.0], mass_convention = "polyrate"},
  {symbol = "2H", xyz = [ 0.37, 0.0, 0.0]},
]
```

- `symbol` 支持标准元素符号及显式同位素符号（`D`/`2H`、`T`/`3H`、`13C`、`15N`、`18O`、`37Cl` 等），也可为单原子显式指定 `mass_amu` 与 `label`；
- `mass_convention` 可选 `"iupac"`（默认，IUPAC 标准原子量）或 `"polyrate"`（Polyrate 2023 `interface.F` 单同位素质量）；
- `hindered_rotors` 可声明一维扭转受阻转子修正（Pitzer–Gwinn / Polyrate `BES0` 修正贝塞尔插值）：

```toml
hindered_rotors = [
  {frequency_cm1 = 180.0, barrier_kj_mol = 12.0, symmetry_number = 3, moment_amu_angstrom2 = 1.85, replaces_lowest_frequency = false},
]
```

其中 `frequency_cm1` 必填，`barrier_kj_mol`（默认 `0.0`）、`symmetry_number`（默认 `1`）、`moment_amu_angstrom2`（可选，缺省时由势垒与谐振频率自动匹配）和 `replaces_lowest_frequency`（默认 `false`）为可选字段。

没有三维原子坐标时，可直接给总质量、转子类型和主惯性矩：

```toml
mass_amu = 28.0
rotor_type = "linear"
moments_of_inertia_amu_a2 = [8.0]
```

`rotor_type` 可为 `"auto"`（默认）、`"atomic"`、`"linear"` 或 `"nonlinear"`。

电子态简并度可通过单值 `electronic_degeneracy = 2`（仅基态简并）或多能级列表 `electronic_states` 指定：

```toml
electronic_states = [
  {degeneracy = 2, energy_kj_mol = 0.0},
  {degeneracy = 4, energy_kj_mol = 12.5},
]
```

当提供 `[[products]]` 时，`calculate_rates` 会自动计算反应平衡常数 `equilibrium_kc`（SI 浓度标准态）及细致平衡逆反应速率 `k_reverse_final`，并在启用 `tunneling = "eckart"` 时构造非对称 Eckart 势垒。

## 3. `[transition_state]`

字段与物种相同。反应坐标虚频可通过 `imaginary_frequency_cm1` 单独声明（或在 `frequencies_cm1` 中包含单个负数）：

```toml
[transition_state]
name = "TS"
# ... atoms 或 mass_amu / rotor_type / moments_of_inertia_amu_a2 ...
electronic_energy_kj_mol = 35.0
frequencies_cm1 = [500.0, 900.0, 1400.0]
imaginary_frequency_cm1 = 1100.0
```

`imaginary_frequency_cm1` 输入正负值均可，内部统一存为负频率。过渡态最多允许一个虚频。

## 4. `[path]` 反应路径（CVT / CUS / μVT / US / ZCT / SCT）

```toml
[path]
coordinate_unit = "bohr"   # angstrom | bohr | dimensionless
reduced_mass_amu = 1.007825

[[path.points]]
coordinate = -0.5
name = "s=-0.5"
effective_mass_amu = 0.62                 # 可选：直接提供位置相关有效质量 μ_eff(s)
curvatures_bohr_inv = [0.15, 0.04, 0.01]  # 可选：各横模反应路径曲率 B_{mF}(s) (bohr^-1)
# 以及完整 Species 字段（atoms 或 mass_amu/moments_of_inertia_amu_a2、electronic_energy_kj_mol、frequencies_cm1 等）

[[path.points]]
coordinate = 0.0
# ...

[[path.points]]
coordinate = 0.5
# ...
```

至少需要三个唯一、可排序的分割面坐标。当启用 `zct`/`mepsag`、`sct`/`cd-scsag` 或 `omt`/`comt`/`muomt` 且未显式指定 `[tunneling.profile]` 时，PyRate 会自动从 `[path]` 构造振动绝热基态势 $V_a^G(s)$ 与 `TPCDSC` 小曲率有效质量分布 $\mu_{\text{eff}}(s)$。

## 5. 显式 `[tunneling.profile]`

一维 `wkb` 隧穿（或自定义势垒剖面的 `zct`/`sct`）可显式提供势垒网格与积分步数 `energy_grid_points`（至少 20，默认 400）：

```toml
[tunneling]
method = "wkb"

[tunneling.profile]
coordinates_angstrom = [-1.0, -0.5, 0.0, 0.5, 1.0]
energies_kj_mol = [0.0, 12.0, 25.0, 12.0, 0.0]
reduced_mass_amu = 1.0
effective_masses_amu = [1.0, 0.85, 0.72, 0.85, 1.0]  # 可选
energy_grid_points = 400
```

## 6. Polyrate `.dat` + `.fu40` 输入

- 命令行：`pyrate validate case.dat --fu40 case.fu40` 或 `pyrate run case.dat --fu40 case.fu40`（若同目录下存在同名 `case.fu40`，`--fu40` 可省略）；
- Python API：先通过 `load_legacy("case.dat")`（或 `load_input("case.dat")`）解析 `.dat` 文档，再调用 `legacy_to_calculation(doc, fu40_path="case.fu40")` 生成 `LoadedCalculation`。

转换器直接支持 Polyrate 2023 格式的 `.dat` 控制文件与 `.fu40` 电子结构路径文件（含 `*POINT40` 下的 `FREQSOURCE READ` 显式频率/曲率，以及 `FREQSOURCE HESSIAN` 紧缩下三角或全矩阵笛卡尔力常数自动 `PROJCT` 投影与 `RPHB` 曲率计算）。
