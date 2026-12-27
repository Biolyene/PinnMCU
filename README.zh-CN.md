# PinnMCU v0.1.0

[English](README.md) · 简体中文 · [MIT 许可](LICENSE-MIT) · [引用](CITATION.cff) · [贡献](CONTRIBUTING.md)

**在微控制器上训练物理信息神经网络（PINN）。** 给出运动方程和初始条件，PinnMCU 可以学习轨迹。再给少量轨迹观测，它还能估计未知的固有频率和阻尼比。

作者 **TEE YOKKY**。核心采用 Rust `no_std` 和 FP32，通过调用方提供的数组完成推理、求导和训练，无需堆分配或操作系统。支持 [Rust](src/lib.rs)、[C11](bindings/c/pinn.h)、[C++11](bindings/cpp/PinnMCU.hpp) 和 [Python 模型工具](tools/pinn.py)。

## 1. 在电脑上训练第一个模型

安装 Rust 稳定版和本机链接器，下载并解压本仓库，进入包含 `Cargo.toml` 的根目录。实测使用 Rust 1.98.0。仓库随附 [libm 0.2.16](vendor/libm/LICENSE.txt)，以下训练命令可离线运行，无需 Python 或开发板。

```sh
cargo run --locked --offline --profile fast --example quickstart
```

Windows 用户使用 MSVC 时需安装 Visual Studio C++ 构建工具。若已有 MinGW-w64，请把 `gcc`、`g++` 加入 PATH，在同一个 PowerShell 窗口执行以下命令。首次添加 Rust 目标需要联网。

```powershell
rustup target add x86_64-pc-windows-gnu
$env:CARGO_BUILD_TARGET = "x86_64-pc-windows-gnu"
cargo run --locked --offline --profile fast --example quickstart
```

[完整示例](examples/quickstart.rs) 用固定数组训练 2,500 步。在 Windows GNU 上得到以下结果，其他平台末位数字可能略有差异。

```text
step 0 loss 5.388604e0
step 2499 loss 6.147229e-5
t=1  u=-0.068419  du=-1.171402  ddu=1.440642
```

这里的 `u`、`du`、`ddu` 分别表示位移、速度和加速度。loss 记录更新前的加权误差，最后一行使用更新后的模型。

## 2. 看懂训练过程，换成自己的方程

示例求解阻尼振子 $u''+u'+4u=0$，初始位移为 1、初速度为 0。网络输入时间，输出位移。训练只用方程和初值，区间内部没有位移标签。

1. 用 `Shape` 指定 1→12→12→1 的 Tanh 网络，调用 `init_model` 初始化。保留返回的有效字节数。
2. 在 (0, 2] 内选 25 个时间点，给每个点设置 `PdePoint::residual(1.0 / 25.0)`。再添加两个时间均为 0 的点，对应下面的初值约束。
3. 调用 `Model::from_bytes(model)?.train_size(cfg)?` 获取缓冲区长度。Adam 状态首次清零，后续每步保留。训练结束后可复用临时区推理。

以下是[示例](examples/quickstart.rs)中的关键调用，变量的初始化见源文件。

```rust
points[25] = PdePoint::value(1.0, 10.0);
points[26] = PdePoint::deriv1(0, 0.0, 4.0);
for step in 0..2500 {
    let lr = if step < 1200 { 0.01 } else { 0.003 };
    let loss = pinn_train_pde(
        model, equation, &t, &points, cfg, lr, &mut state, &mut scratch,
    )?;
    if step % 500 == 0 {
        println!("{}", loss.total);
    }
}
```

| 要做什么 | 运行示例 | 如何判断效果 |
|---|---|---|
| 对照阻尼振子的解析解 | [oscillator](examples/oscillator.rs) | 51 点 RMSE 约 0.00160 |
| 求一维热方程 | [heat1d](examples/heat1d.rs) | 11×11 网格 RMSE 约 0.00351 |
| 根据 13 个模拟观测估计参数 | [inverse_oscillator](examples/inverse_oscillator.rs) | ω₀ 约 1.9946，ζ 约 0.3001 |

```sh
cargo run --locked --offline --profile fast --example oscillator
cargo run --locked --offline --profile fast --example heat1d
cargo run --locked --offline --profile fast --example inverse_oscillator
```

热方程的输入按 `[x0, t0, x1, t1, ...]` 排列，每对坐标对应一个约束。反问题中 `pinn_train_pde` 更新网络权重，并返回 `grad_p0`、`grad_p1`，示例在前 400 步后用这两个梯度更新物理参数。库内置简谐振子、阻尼振子、泊松、平流、热传导和黏性 Burgers 方程。详见[方程、内存公式和 PIN1 格式](docs/reference.zh-CN.md)。

## 3. 接入 Rust 工程

假设应用与本仓库目录 `PinnMCU` 并列，在应用的 `Cargo.toml` 加入本地依赖。按实际解压目录调整路径。

```toml
[dependencies]
pinnmcu = { path = "../PinnMCU" }
```

复制 [quickstart.rs](examples/quickstart.rs) 到应用的 `src/main.rs`，在应用目录执行 `cargo run --release`。外部工程需要能解析 `libm`，仓库自带的离线配置仅在本仓库目录内生效。移植到裸机时使用自己的启动入口和日志接口，保留数组与训练循环。

已有模型时可以直接推理。下面命令从仓库根目录运行，加载真实 S31 训练得到的 [784 字节权重](evidence/hard-A-final.pinn)，在 `t=1` 输出约 `-0.068419`。

```sh
cargo run --locked --offline --profile fast --example predict
```

[推理代码](examples/predict.rs) 用 `Pinn::new` 验证模型，`eval` 返回预测值，`jet` 同时返回指定坐标的一阶和二阶导数。普通推理需要 25 个 `f32`，求导需 75 个。该振子模型完整训练需要 784 字节模型、388 个 `f32` 状态和 454 个 `f32` 临时元素，合计 4,152 字节，另计训练点、程序和栈。改变网络或优化器后请重新查询大小。

## 4. 用 C、C++ 和 Python

Windows x64 + MinGW-w64 下，先构建 Rust 静态库，再编译同一份[双语言示例](examples/oscillator.c)。

```powershell
cargo build --locked --offline --release -p pinn-ffi --target x86_64-pc-windows-gnu
gcc -std=c11 -O2 -Ibindings/c examples/oscillator.c target/x86_64-pc-windows-gnu/release/libpinnmcu.a -lm -o osc_c.exe
g++ -std=c++11 -O2 -Ibindings/c -Ibindings/cpp examples/oscillator.c target/x86_64-pc-windows-gnu/release/libpinnmcu.a -lm -o osc_cpp.exe
./osc_c.exe
./osc_cpp.exe
```

两版都应输出约 `RMSE=0.00159`，这里使用 21 个评估点。C 接口每批支持 1 至 256 个点，栈上为 256 个点描述符预留空间。训练模型需放入可写内存，缓冲区必须对齐且写入区互不重叠。

使用 Python 3.10 及以上版本检查模型并生成 C 头文件。以下命令只用标准库，Windows 也可将 `python` 换成 `py -3.10`。

```sh
python tools/pinn.py inspect evidence/hard-A-final.pinn
python tools/pinn.py header evidence/hard-A-final.pinn -o osc.h --name osc
python tools/verify_evidence.py
```

确认 `parameters=193` 且 `non_finite=0`。在 C 代码中包含 `osc.h` 后，将 `osc_data`、`OSC_BYTES` 传给 `pinn_forward`。头文件数组为只读，继续训练时先复制到 RAM。PIN1 含模型形状和权重，Adam 状态和反演参数需另存。

## 5. 在 ESP32-S31 上复跑

同一块 40 MHz S31 从头训练，每种浮点模式各跑一轮。初始化、求导、损失、反向传播和 Adam 更新均在板端完成。下表为训练周期换算的秒数，排除串口打印和评估。

| 实验 | 步数 | 软浮点 | 硬浮点 | 加速比 |
|---|---:|---:|---:|---:|
| 阻尼振子 | 2,500 | 1,063.18 s | 102.70 s | 10.35× |
| 热传导 | 2,000 | 1,868.12 s | 181.76 s | 10.28× |
| 参数反演 | 3,000 | 1,232.97 s | 120.04 s | 10.27× |
| 合计 | 7,500 | 4,164.27 s | 404.50 s | **10.29×** |

三组最终模型的两版权重与各自主机复训结果逐字节一致。加速比仅适用于本组工作负载。曲线按打印检查点绘制，两版重合。反演数据来自无噪声模拟观测。

![三个实验的训练损失曲线](convergence.svg)

使用 Windows、MinGW-w64、Python 3.10 和 Espressif RISC-V binutils。以下命令安装目标和 Python 依赖，执行测试、主机训练和固件构建，默认不访问串口。

```powershell
rustup target add x86_64-pc-windows-gnu riscv32imac-unknown-none-elf riscv32imafc-unknown-none-elf
py -3.10 -m pip install -r s31-bench/requirements.txt
py -3.10 s31-bench/reproduce.py
```

**仅在确认目标板空闲且可复位后执行下一组命令。** 需要 CH343 转接器。用实际序列号、已知板卡 MAC 和实际端口替换示例值。加载器会复位设备并覆盖 SRAM 中的程序，不写 Flash。

```powershell
py -3.10 -m serial.tools.list_ports -v
$env:S31_SERIAL = "<CH343 序列号>"
$env:S31_MAC = "<六组十六进制数，用冒号分隔>"
py -3.10 s31-bench/reproduce.py --port COM7
```

每版应出现三次 `DONE` 和一次 `ALL_DONE`。本次两版合计约 76 分钟，日志写入 `runs/`。查看[实测报告和复跑细节](S31.zh-CN.md)、[原始串口记录](evidence/)与[发布说明](CHANGELOG.md)。设备不可用时，`python tools/verify_evidence.py` 可只读复核存档。

## 6. 测试与许可

```sh
cargo test --workspace --locked --offline
cargo doc --workspace --locked --offline --no-deps
```

[测试](tests/)覆盖二阶导数、梯度、优化器、裁剪、非法输入与状态保护。出现 `Error::Size` 时先核对模型、坐标、输出和工作区长度。出现 `Error::Numeric` 时检查输入有限性、学习率和损失权重。

PinnMCU 由 TEE YOKKY 创建，采用 [MIT 许可](LICENSE-MIT)。依赖声明见 [libm 许可证](vendor/libm/LICENSE.txt)。
