# Contributing to PinnMCU

Explain the behavior you changed and add a small reproducible test. Run `cargo test --locked --offline --workspace` and `python tools/verify_evidence.py`. Check the C and C++ examples after any ABI change. Keep the core free of unsafe code, heap allocation and OS calls.

For hardware results, include the CPU clock, target triple, build profile, batch size, seed and timing boundaries. Keep new runs under `runs/`. Remove device IDs, user paths and other private data before sharing measurements. Preserve license notices.

## 参与贡献

请说明改动并附上可复现的小测试。运行上述命令，改动 ABI 后同时检查 C、C++ 示例。核心库保持无 unsafe 代码、无堆分配和无操作系统依赖。

提交实板数据时，请注明主频、目标平台、构建配置、批量大小、种子和计时范围。新实验存放在 `runs/`，分享前请移除设备标识和本机路径，并保留许可声明。
