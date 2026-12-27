# PIN1、内存和方程参考

[返回使用教程](../README.zh-CN.md)


## `PIN1` 二进制格式

所有整数与 `float32` 均为小端存储，无额外填充：

| 字节偏移 | 内容 |
|---|---|
| `0–3` | ASCII `PIN1` |
| `4–5` | `u16` 输入维度 `I`（1–4096） |
| `6–7` | `u16` 隐藏层宽度 `H`（1–4096） |
| `8–9` | `u16` 输出维度 `O`（1–4096） |
| `10` | `u8` 隐藏层数 `L`（1–8） |
| `11` | `u8` 激活函数：`0 = Tanh`、`1 = Sin`、`2 = SiLU` |
| `12 起` | 有限 FP32 系数，每层按行存放 `[bias, w_0, ..., w_{in-1}]` |

总参数量：
$$P = H(I + 1) + (L - 1)H(H + 1) + O(H + 1)$$
总字节数：`12 + 4 * P`。

### 工作区内存（`f32` 元素数）

- 纯前向推理 `workspace_len()`: $2H + O$
- 单坐标二阶前向 Jet `jet_workspace_len()`: $6H + 3O$
- 训练 `scratch`（由 `Model::train_size(cfg)` 返回，**与配点数量无关**）:
  - 前 `parameters` 项保存原始选中梯度
  - `Readout` 模式：$P_{\text{head}} + 6H + 3O + 2O(1+2I) + 6H$
  - `Full` / `Cell` 模式：$P_{\text{sel}} + 6H + 3O + 2O(1+2I) + 3LH + 9H$
- 训练 `persistent`：
  - `Sgd`: $0$
  - `Momentum`: $P_{\text{sel}}$
  - `Adam`: $2 P_{\text{sel}} + 2$

---

## 内置 PDE / ODE 残差算子

| 枚举变体 | 方程 | 维度 `(I, O)` | 反问题梯度 `(grad_p0, grad_p1)` |
|---|---|---|---|
| `Harmonic1d { omega }` | $u'' + \omega^2 u = 0$ | `(1, 1)` | $(\partial L/\partial\omega, 0)$ |
| `DampedOscillator { omega0, zeta }` | $u'' + 2\zeta\omega_0 u' + \omega_0^2 u = 0$ | `(1, 1)` | $(\partial L/\partial\omega_0, \partial L/\partial\zeta)$ |
| `Poisson1d` | $-u_{xx} - f(x) = 0$ | `(1, 1)` | $(0, 0)$ |
| `Advection1d { c }` | $u_t + c u_x = 0$ | `(2, 1)` | $(\partial L/\partial c, 0)$ |
| `Heat1d { alpha }` | $u_t - \alpha u_{xx} = 0$ | `(2, 1)` | $(\partial L/\partial\alpha, 0)$ |
| `Burgers1d { nu }` | $u_t + u u_x - \nu u_{xx} = 0$ | `(2, 1)` | $(\partial L/\partial\nu, 0)$ |

自定义残差可以组合 Model::forward_jet 与 Model::backward_jet。内置 Jet 支持每个坐标的一阶导数和纯二阶导数，未提供混合偏导。
