# Larp-YU

[![CI](https://github.com/YuZhou0311/Larp-YU/actions/workflows/ci.yml/badge.svg)](https://github.com/YuZhou0311/Larp-YU/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/release/YuZhou0311/Larp-YU?label=release)](https://github.com/YuZhou0311/Larp-YU/releases/latest)
[![Upstream Base](https://img.shields.io/badge/upstream%20base-v1.3.0-informational)](CHANGELOG.md)
[![Platform](https://img.shields.io/badge/platform-Windows%20x64%20(D3D12)-0078D6)](docs/setup-and-quickstart.md)
[![Rust](https://img.shields.io/badge/rust-1.88%2B-orange)](Cargo.toml)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue.svg)](LICENSE)

**Larp-YU** 是基于上游 `larpcity/larp` **`v1.3.0`** 底座深度优化的开源 Windows 原生运行兼容层分支，可在 Windows x64（DirectX 12）环境下原生加载并运行**用户自行提供的 Xbox Series 版本游戏文件**。

> **免责与合规声明 / Notice**
> **本仓库不包含任何游戏文件、资源资产、镜像或密钥。** 本项目仅包含开源兼容层代码（`GPL-3.0-or-later`），使用前需由用户自行提供合法拥有的 **Xbox Series 版本游戏文件**。本项目与任何主机平台或游戏发行商无隶属或背书关系。

---

## v1.3.0-yu.3 · Windows x64

**[下载完整包](https://github.com/YuZhou0311/Larp-YU/releases/download/v1.3.0-yu.3/larp-yu-v1.3.0-yu.3-windows-x64-FULL.zip)** · **[下载更新包](https://github.com/YuZhou0311/Larp-YU/releases/download/v1.3.0-yu.3/larp-yu-v1.3.0-yu.3-windows-x64-UPDATE.zip)** · [SHA-256 校验](https://github.com/YuZhou0311/Larp-YU/releases/download/v1.3.0-yu.3/SHA256SUMS.txt) · [更新日志](CHANGELOG.md)

**首次安装**请下载 FULL，解压得到 `Larp\`。**已有 yu.2** 请退出游戏，把 UPDATE 内的 `Larp\` 与现有同名目录合并，确认程序位于 `Larp\bin\larp.exe`。更新包会替换启动脚本，若曾自行修改脚本请先备份。存档、设置、游戏路径和缓存均保留。

> **缓存变更为 FULL**。与 yu.2 相比，本版更新了着色器翻译和替换程序。首次启动会自动重建受影响的缓存。请保留 `cache\`，等预加载完成后再按确认键。

### 这次更新了什么

| 变化 | 游戏中的表现 |
|---|---|
| 车窗与水面反射 | 在 4K 输出、DLSS 性能档对应的网格上，错开相邻区域的反射射线采样，用当前帧的深度、法线和直接采样结果重建空缺。默认和最高全局光照均可使用。保留 RR F 和原有历史权重。 |
| 渲染与管线预加载 | Render Graph 管理光线重建引导数据及部分后处理的执行顺序和资源回收。启动时优先准备曾造成等待的管线。 |
| 画质控制 | 两个入口共用设置。F10 可修改分辨率、帧率、超分、光线重建、帧生成和 Reflex。取消测试版的 38 FPS 限制。 |
| 手柄与键鼠 | 增加 Gamepad P5 的 USB 映射，保留键鼠自动切换。Xbox 与 PlayStation 手柄仍有原生输入路径。 |
| 帧生成 | 提供 xess-cuda 后端选项。该选项需要另行安装兼容的 xess-cuda 与 Streamline 组件，切换后重启。常规 DLSS 和 FSR 运行库随完整包提供。 |

### 快速开始

1. 运行 `series-x.cmd` 或 `series-s.cmd`。首次输入包含 `game_scarlett_master.exe` 的**文件夹**路径，回车确认。启动器会记住已验证的路径。
2. 等待预加载完成，按手柄 A 或键盘 Enter 进入游戏。使用 P5 时请先连接手柄再启动。若想固定 Xbox 图标，可在关闭游戏后将 `data\7952987A\menu_style.ini` 的 `prompts` 设为 `xbox`。
3. 按 F10 调画质。分辨率和光线重建在下次启动生效。S 与 X 会沿用同一份设置，切换主机模式后请核对输出分辨率。按 F9 查看帧率和显存。
4. 流送预算默认由菜单控制。显存吃紧时可先尝试 Series S 或降低输出分辨率。若在 `options.ini` 中指定数字形式的 `stream_budget`，该值将优先于菜单。帧率请直接在 F10 调整。

### 画质与性能参考

在 Ryzen 5 7500F、RTX 5070 12 GB 和 32 GB 内存上，使用 Series X、3840×2160 输出、DLSS 性能档、RR F、关闭帧生成。下表是反射改动前后的实机转向短测，沿用测试阶段的 38 FPS 上限。**对照版为反射改动前的 Graph 构建**，这些数据不能直接当作相对 yu.2 的整版性能变化。

| 全局光照与场景 | 对照均帧 | 本版均帧 | 本版 1% low |
|---|---:|---:|---:|
| 默认 · 海边 | 35.76 | 35.50 | 34.16 |
| 默认 · 停车场 | 36.60 | 37.24 | 31.91 |
| 最高 · 海边 | 29.23 | 29.10 | 27.24 |
| 最高 · 停车场 | 31.96 | 31.24 | 26.05 |

重视帧率时建议从默认全局光照开始。最高档可提升反射网格分辨率，海边仍可能低于 30 FPS。水面高光仍能看到细颗粒，细枝倒影略软。不同天气、车流、视角和硬件都会影响结果。另一次 2560×1440、DLSS 质量档、关闭 RR 的 Series X 试玩中，作者机器的基础帧率通常在 30 FPS 以上。

[反射测试与局限](docs/reflection-quality.zh-CN.md) · [渲染图与资源回收](docs/4k-render-graph.zh-CN.md) · [安装和存档迁移](docs/setup-and-quickstart.md) · [发布包选择](docs/releases.md) · [键鼠和手柄](docs/controls-and-input.md) · [按键示例](docs/controls.example.ini) · [环境变量](docs/environment-variables.md) · [故障排查](docs/troubleshooting-and-crashes.md) · [FAQ](docs/faq.md)

### 常用热键

| 快捷键 | 功能 |
|---|---|
| **`F9`** | 切换性能统计浮窗（帧率 / 帧时间 / 显存 / 管线计数） |
| **`F10`** | 打开实时设置菜单（画质、DLSS/FSR/RR、帧生成、分辨率、语言、按键绑定） |
| **`F7`** | 切换第一人称视角 |
| **`Alt + Enter`** | 切换无边框全屏 / 窗口模式 |

---

## 架构概览

```text
Larp-YU/
├── apps/larp/           # 主入口、运行时 Hook（含水体同步/超宽屏/UI 池/音频解锁）、设置菜单、CLI
├── crates/
│   ├── larp-core/       # 基础配置、路径与全局运行时参数
│   ├── larp-pe/         # PE32+ 可执行镜像解析
│   ├── larp-loader/     # 镜像映射、导入绑定、TLS/Detour/Call-Site Hook、崩溃栈转储
│   ├── larp-hle/        # Xbox 运行时 HLE（xmem、DirectStorage、XAudio/Opus/XMA2、GameInput、DualSense HID）
│   ├── larp-gpu/        # D3D12X -> D3D12 翻译、命令录制、DLSS/RR/FSR/FG、显存堆与管线缓存
│   ├── larp-shader/     # 主机着色器二进制 -> DXIL 编译器与 Wave32/FP16 优化 Pass
│   ├── larp-pipeline/   # 异步 PSO 预热、磁盘 Blob 缓存与热管线常驻（drawn-pipelines.txt）
│   ├── larp-formats/    # 主机纹理块格式解瓦片 / 宏观块 LUT
│   ├── larp-game/       # 版本识别、符号偏移表与提示图标资源
│   └── larp-tracy/      # 可选性能剖析桩
├── shaders/replace/     # 定制 HLSL 替换着色器源码（构建时由 dxc 编译至 target/shader-replace）
├── locales/             # 10 国语言本地化 JSON
└── docs/                # 安装、排查、按键、环境变量与 FAQ 文档
```

---

## 从源码编译（Windows）

**环境要求：** Windows 10/11 x64、Rust `1.88+`（`stable`）、Visual Studio 2022 C++ Build Tools、Windows 10/11 SDK（含 `dxc.exe`）。

```powershell
# 1. 运行全工作区单元测试
cargo test --workspace

# 2. 编译正式 Release 版本（同时自动编译 shaders/replace 到 target\shader-replace）
cargo build --release --locked -p larp

# 3. 将产物部署至你的 Larp 运行目录
Copy-Item target\release\larp.exe <你的Larp目录>\bin\larp.exe
Copy-Item -Recurse -Force target\shader-replace\* <你的Larp目录>\bin\shader-replace\
```

启动文件和 P5 运行库部署说明见 [tools/standalone](tools/standalone)。

---

## 反馈问题与日志打包

在 `Larp\` 目录运行下面的命令生成日志包。请检查其中的路径与个人信息，再附带硬件、驱动和复现步骤提交到 [GitHub Issues](https://github.com/YuZhou0311/Larp-YU/issues)。

```powershell
.\bin\larp.exe zip-logs
```

---

## 致谢与开源许可

本项目遵循 **GPL-3.0-or-later** 开源协议（详见 [LICENSE](LICENSE)），并向以下上游开源项目与社区贡献者致谢：

- **[larpcity/larp](https://github.com/larpcity/larp)**（上游 `v1.3.0` 底座及众多社区 PR 作者，`GPL-3.0-or-later`）
- **worldsmith by worldsmithh**（`GPL-3.0-or-later`，`Streamline` `HUDLess` 通道与 `xess-cuda` 集成思路参考）
- **dlssg_for_sm86 (`xess-cuda`)** by `sdli1995`（`MIT`，可选外部运行组件，搭配官方 NVIDIA Streamline 运行库）
- [SDL](https://github.com/libsdl-org/SDL)（Gamepad P5 输入，发布包内含许可文本）
- **CNF 原始 `larp`（`1c2a608`）**（`GPL-3.0-or-later`）
- **VIctory**、**Darner**（`GPL-3.0-or-later`）及 **XCL**（`GPL-2.0-only` 行为参考）
- 所有参与 GPU/D3D12 调试、着色器优化、光线重构测试与硬件验证的开源社区贡献者。
