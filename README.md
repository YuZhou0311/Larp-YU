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

## 核心特性与增强亮点（`v1.3.0-yu.2`）

相较于上游 `v1.3.0` 底座，**Larp-YU** 完整融合上游 `v1.3.0` 性能/画面/稳定性更新，并叠加 280+ 项自研图形画质修复、完整 DLSS 光线重构、景深实时开关、异步帧生成与 4K 全无损深度渲染提速：

| 模块 | 核心改进 |
|---|---|
| **4K 无损编译器与 GPU 深度提速（`v1.3.0-yu.2` 新增）** | 新增全函数 SSA 安全布尔因式分解（热点 `19acd330` 提速 56%、`940c2635` 提速 50%）、O(N) 有限值区间 `LegacyMul::Safe` 消除、22 条 `v_cmp_class` 位精确快路径、Wave32 默认 `MeshLs32::Auto` 紧凑网格折叠；`.views` 新增 `bytes_in_heap` 使每帧视图合成降低 **96.1%**；合并 D3D12MA SRWLOCK、批量同步 fence、O(1) 拷贝跨度追踪、2 线程并行解瓦片与 TLS 批量绘制计数；实测 4K 性能档 + RR + Ultra 阴影显卡渲染队列降低 **4.5–5.4 ms**，闹市稳 **30.6+ FPS（FG 61+）**。 |
| **DLSS 光线重构 & 全分辨率光追反射/阴影修复** | 深度修复 DLSS Ray Reconstruction（`nvngx_dlssd.dll` v310.9+ `Preset F`）：开启 RR 时默认绕过游戏反射空间滤波与双边模糊（彻底根治 `reflection_quality = ultra` 的 16 轮模糊彩虹噪点，且以仅 ~0.1 ms 代价解锁真全分辨率 4× 反射），新增监听 `4031c6c05fa7ec48` 捕获完整全分辨率 `SpecularHitDistance`，修正 `1088→1080` 纵向对齐、天空/未命中 `65504.0`（`HALF_MAX`）与天空粗糙度 `1.0`；修正 `rt_directional_shadows` 与 `rt_lod_light_shadows` 的 `When::Reset` 生效时机。 |
| **远景景深实时开关（`LARP_DOF` / `F10`）** | 新增景深（Depth of Field）实时开关，可在 `F10 → 帧 → 模糊效果` 中即时关闭远景发糊与闪烁（或通过 `LARP_DOF=0` 控制），无需重启。 |
| **浅水 / 泡沫闪烁根治（`water_disturber_sync`）** | 针对 Update 线程（`MasterGraph`）与 `phase 17` 浅水渲染子线程之间的 3 处无锁竞态，通过 4 调用点串行化锁 + Swap epoch 去重/补发机制，彻底消除小泳池/按摩浴缸泡沫高频闪灭与跨帧错位（默认开启，可通过 `LARP_WATER_DISTURBER_SYNC=0` 关闭）。 |
| **上游 `v1.3.0` 核心合入** | 合入 SSR 4×4 修复（`#3251`）、分块阴影 LanePairs（`#2586`）、着色器降级提速（`#2233`）、作用域着色器缓存（`#3099/#3683/#3875/#3755`）、温热管线清单（`#2007/#2667`）、静态采样器代数管理（`#2206`）、提交外增量阶段清扫（`#3986`）、单遍别名查找（`#1926`）、4× DirectStorage（`#3951`）、Streamline FG 相机与 30 分钟越界崩溃修复（`#3838/#3844/#4031`）、键鼠/手柄修复与 `play.log` 诊断头。 |
| **异步计算帧生成 & 低延迟节奏控制** | 支持独立 Async Compute 队列重叠执行 DLSS-G（`LARP_FG_ASYNC_GEN`）、独立高优先级 Present 队列、三缓冲 `FLIP_DISCARD` 交换链，默认 2 帧在途低延迟节奏控制（`LARP_FG_LOW_LATENCY`）避免万级 Draw Call 场景 GPU 饥饿；过场黑边阶段自动清理 UAV 保持帧生成持续生效。 |
| **Wave P1–P3 CPU / GPU / 显存提速** | 默认开启 `texture_at` 每线程 TLS 缓存、AVX2 安全拷贝、零分配矩形绘制、Pro Audio 音频线程优先级、非提交线程 Mip 预创建、WDDM 分级显存常驻优先级、CoW BLAS、`HostList`/上传区池化、SM 6.2 原生 FP16 降级、宏观块解瓦片 LUT 与 Blob 缓存稳定哈希修复。 |
| **285 份定制 HLSL 替换产物（101 组双堆着色器）** | 内置预编译双堆（1M + 2M）替换着色器与审计 `.views` 侧车文件，涵盖无共享原子争用曝光直方图、波前透明早退植被/G-Buffer 与 Voxel-AO 边界前置、后处理、时域重投影、水体 NaN 保护与阴影 LanePairs 优化。 |
| **开箱即用与多语言体验** | 内置 10 国语言 UI（支持简体中文 / 繁体中文）、Raw Input 1:1 直控键鼠与大地图鼠标操作、原生 DualSense/DS4 振动/灯条/自适应扳机、`F9` 性能面板、`F10` 实时画质与按键菜单、`nv-profile` 一键配置 NVIDIA 着色器堆。 |

---

## 文档导航 / Documentation Hub

| 文档 | 内容说明 |
|---|---|
| **[更新日志 (CHANGELOG)](CHANGELOG.md)** | `v1.3.0-yu.2` 相对上游 `v1.3.0` 与上一版本的完整技术变更清单 |
| **[安装、快速启动与存档迁移](docs/setup-and-quickstart.md)** | 目录结构、`nv-profile` 配置、显存档位推荐、笔记本核显修复与存档迁移 |
| **[发布包选择与缓存策略](docs/releases.md)** | `FULL` 与 `UPDATE` 发布包区别、着色器缓存兼容说明与 SHA-256 校验 |
| **[故障排查与退出码速查](docs/troubleshooting-and-crashes.md)** | `0x887A0005`、`-1073740791`、`-2147483645` 等常见报错的定位与修复 |
| **[键鼠、手柄与 Mod 加载指南](docs/controls-and-input.md)** | 键鼠直控、自定义 [`controls.example.ini`](docs/controls.example.ini)、DualSense 与 `mods\` 插件目录 |
| **[环境变量与 CLI 参考](docs/environment-variables.md)** | `larp.exe` 全部命令行参数与 `LARP_*` 环境变量详解 |
| **[常见问题 FAQ](docs/faq.md)** | UMA 内存优化原理、光线追踪与分辨率配置、8 GB 显存防崩溃调优与源码编译 |

---

## Windows 5 步快速上手

> **下载说明：** 请前往 [**Releases**](https://github.com/YuZhou0311/Larp-YU/releases/latest) 下载编译好的 Windows 发布包（**不要**点击 GitHub 自动生成的 Source code zip）：
> - **首次安装**：下载 **`larp-yu-v1.3.0-yu.2-windows-x64-FULL.zip`**（完整即用目录，含 `bin\larp.exe`、285 个 `bin\shader-replace\` 双堆替换产物、`bin\D3D12\` Agility SDK、`bin\dlss\`、`bin\fsr\` 及全部启动脚本）。
> - **已有目录升级**：下载 **`larp-yu-v1.3.0-yu.2-windows-x64-UPDATE.zip`**，覆盖解压到现有 `Larp\` 目录即可，不会覆盖存档（`data\`）与配置。

1. **解压发布包**：将 `FULL` 压缩包解压至任意非中文/无特殊符号的独立目录（**不要**直接解压到游戏目录内部），得到 `Larp\` 目录。
2. **绑定 Xbox Series 版本游戏文件目录**：双击 `Larp\configure.cmd`，选择你本地已解包的 **Xbox Series 版本游戏文件** 所在文件夹，脚本会自动生成 `game-dir.txt`。
3. **NVIDIA 显卡配置着色器堆（仅首次）**：以 **管理员身份打开 PowerShell**，在 `Larp\` 目录下执行一次（防止加载后 `0x887A0005` 掉驱动）：
   ```powershell
   # 12 GB 及以上显存
   .\bin\larp.exe nv-profile --mb 2048

   # 8–10 GB 显存
   .\bin\larp.exe nv-profile --mb 1024
   ```
   执行 `.\bin\larp.exe nv-profile` 可随时查看当前生效值。
4. **笔记本 / 带核显桌面平台**：前往 **Windows 设置 → 系统 → 屏幕 → 显示卡**，添加 `Larp\bin\larp.exe` 并设为 **高性能（独立显卡）**。
5. **启动运行**：
   - **16 GB+ 显存**：双击 `series-x.cmd`（Xbox Series X 模式）
   - **6–12 GB 显存**：双击 `series-s.cmd`（Xbox Series S 模式，建议按显存调整 `options.ini` 中 `stream_budget`）
   - 首次启动会自动预编译着色器/管线缓存，窗口顶部显示进度条；**编译达到 100% 前输入会被短暂锁定**，完成后按回车或手柄确认键进入，后续启动秒进。

---

## 显存配置与快捷键速查

### 推荐档位参考

| 显卡显存 | 推荐启动器 | `options.ini` 建议 | `F10` 菜单推荐 |
|---|---|---|---|
| **16–32 GB**（RTX 4080/4090/5070 Ti/5080/5090 等） | `series-x.cmd` | `stream_budget = default` | DLSS Quality + 光线重建 (RR) 开、Frame Gen 2x、Reflex 开、景深按需关；画质进阶推荐 `F10` 内开启 **反射品质 / 光追结构品质 / 光追太阳阴影 / 太阳阴影品质 = 超高（Ultra）** |
| **12 GB**（RTX 3060 12G / 4070 / 5070 等） | `series-s.cmd` 或 `series-x.cmd` | Series X 建议 `stream_budget = 3000` | DLSS/FSR Quality 或 Balanced、Frame Gen 2x |
| **8–10 GB**（RTX 3070 / 4060 / 4060 Ti 8G 等） | **`series-s.cmd`** | `stream_budget = 2000` ~ `2500` | DLSS Balanced、Texture Detail `Default` / `-1` |
| **6 GB** | **`series-s.cmd`** | `stream_budget = 1500` | DLSS Performance、Texture Detail `-2` |

### 实测性能参考（作者硬件环境）

- **测试平台**：AMD Ryzen 5 7500F / NVIDIA GeForce RTX 5070（12 GB）/ 32 GB RAM / Windows 11
- **实测表现**：在 **关闭光线重建（RR Off）**、**Series X 模式默认画质设置**、**2K（2560×1440）质量档（DLSS Quality）** 下整体运行**非常流畅**，原生帧率基本稳定在 **30 FPS+**（开启 2x 帧生成可达 **60+ FPS**）。
- **配置差异提示**：以上结论仅代表上述测试硬件环境的实际表现；**硬件配置低于该平台的设备（如更低算力 GPU、8–10 GB 及以下显存或更低规格 CPU）帧率与流畅度可能会有所下降**，请结合上表酌情降低超分档位、分辨率或改用 `series-s.cmd`。

### 常用热键

| 快捷键 | 功能 |
|---|---|
| **`F9`** | 切换性能统计浮窗（帧率 / 帧时间 / 显存 / 管线计数） |
| **`F10`** | 打开实时设置菜单（画质、DLSS/FSR/RR、帧生成、分辨率、语言、按键绑定） |
| **`F7`** | 切换第一人称视角 |
| **`Alt + Enter`** | 切换无边框全屏 / 窗口模式 |

### 常用新增调优开关（环境变量）

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `LARP_DOF` | `1`（开启） | 景深（Depth of Field）实时开关，设为 `0` 可关闭远景发糊（亦可在 `F10 → 帧` 菜单实时切换） |
| `LARP_WATER_DISTURBER_SYNC` | `1`（开启） | 浅水扰动双缓冲与 `phase 17` 渲染同步开关，设为 `0` 可回退原生行为 |
| `LARP_TITLE_DENOISERS` | RR 启用时默认绕过反射模糊 | 开启 DLSS RR 时默认绕过反射空间滤波与双边模糊（保留时域历史并经 `4031c6c05fa7ec48` 绑定全分辨率 `SpecularHitDistance`，彻底消除 `reflection_quality = ultra` 彩虹噪点）；设为 `1` 可恢复原生模糊，设为 `0` 同时关闭时域历史 |
| `LARP_FG_ASYNC_GEN` | `1`（开启） | 独立 Async Compute 队列重叠执行 DLSS-G 帧生成 |
| `LARP_FG_LOW_LATENCY` | `2`（2 帧在途） | 控制帧生成 GPU 在途帧数节奏，平衡低延迟与高 Draw Call 场景 GPU 利用率 |
| `LARP_MESH_LS32` | `auto`（Wave32 默认开启） | 对可证安全的紧凑 Mesh Shader（`≤ 8 KiB`）自动折叠为单波前 `[32, 1, 1]` 执行，设为 `0` 可禁用 |
| `LARP_TEXTURE_AT_CACHE` | `1`（开启） | 每线程 `texture_at` 查找缓存，大幅降低渲染录制线程锁争用 |

完整列表请见 [docs/environment-variables.md](docs/environment-variables.md)。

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
cargo build --release -p larp

# 3. 将产物部署至你的 Larp 运行目录
Copy-Item target\release\larp.exe <你的Larp目录>\bin\larp.exe
Copy-Item -Recurse -Force target\shader-replace\* <你的Larp目录>\bin\shader-replace\
```

> **提示：** 修改非着色器代码（未改动 `crates/larp-shader/` 与 `Cargo.toml` 版本号）不会使现有着色器缓存失效。

---

## 反馈问题与日志打包

遇到崩溃或画面异常时，请在 `Larp\` 目录运行以下命令生成自动脱敏（已剥离 Windows 用户名）的日志包，再附带硬件/驱动信息提交至 [GitHub Issues](https://github.com/YuZhou0311/Larp-YU/issues)：

```powershell
.\bin\larp.exe zip-logs
```

---

## 致谢与开源许可

本项目遵循 **GPL-3.0-or-later** 开源协议（详见 [LICENSE](LICENSE)），并向以下上游开源项目与社区贡献者致谢：

- **[larpcity/larp](https://github.com/larpcity/larp)**（上游 `v1.3.0` 底座及众多社区 PR 作者，`GPL-3.0-or-later`）
- **worldsmith by worldsmithh**（`GPL-3.0-or-later`，`Streamline` `HUDLess` 通道与 `xess-cuda` 集成思路参考）
- **dlssg_for_sm86 (`xess-cuda`)** by `sdli1995`（`MIT`，可选外部运行组件，搭配官方 NVIDIA Streamline 运行库）
- **CNF 原始 `larp`（`1c2a608`）**（`GPL-3.0-or-later`）
- **VIctory**、**Darner**（`GPL-3.0-or-later`）及 **XCL**（`GPL-2.0-only` 行为参考）
- 所有参与 GPU/D3D12 调试、着色器优化、光线重构测试与硬件验证的开源社区贡献者。
