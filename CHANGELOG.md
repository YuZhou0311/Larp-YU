# Changelog / 更新日志

所有 **Larp-YU** 的重要版本变更均记录于此。本分支严格遵循上游 `larpcity/larp` 版本底座进行编号。

---

## `v1.3.0-yu.3` · 2026-12-14

Windows x64，基于上游 `v1.3.0`。相对 `v1.3.0-yu.2` 的缓存影响为 **FULL**。请保留现有缓存，首次启动会自动重建受影响的内容。

- **反射**。针对 4K DLSS 性能档，在玻璃与水面的稀疏网格中错开采样相位，按当前帧的表面和命中信息补全反射，保留直接命中、原射线距离和时域权重。实测最高全局光照海边约 29 FPS，部分细节仍偏软。详见[实测记录](docs/reflection-quality.zh-CN.md)。
- **渲染与资源**。引入原生后处理渲染图，按录制批次管理引导数据的生命周期，改进光照计算和 RR 引导数据的深度匹配。启动时优先准备上次造成等待的管线。
- **设置与入口**。保留 Series S 和 Series X，两者首次运行均可直接指定游戏路径。F10 管理画质与基础帧率，取消测试版 38 FPS 上限。旧版 `options.ini` 中的 `frame_rate` 不再覆盖菜单。
- **手柄**。为 USB 模式的 Gamepad P5 增加 SDL 识别和按键映射，当前模式下的扳机为数字输入。其他设备沿用原有后端。
- **可选组件**。加入 xess-cuda 帧生成选项和 Streamline 的无界面帧标记。使用该后端需要另配相关运行库并重启。
- **升级**。UPDATE 同步更新启动器、程序、着色器和 P5 支持。原有 `game-dir.txt`、`options.ini`、`controls.ini`、`data\` 和 `cache\` 均不在更新包内。

---

## `v1.3.0-yu.2`（4K 无损深度性能优化轮次：编译器核心突破 + 热点 HLSL 替换 + 视图合成 -96% + 内存/同步重构）

- **上游底座**：`larpcity/larp` **`v1.3.0`**（叠加 Larp-YU 全部画质修复与本轮 6 个无损性能优化波次）。
- **着色器缓存影响**：相对 `v1.3.0-yu.1` 为 **FULL**（因合入多项 `larp-shader` 编译器无损优化 Pass 且在 Wave32 显卡上默认开启 `MeshLs32::Auto`，首次升级会自动重建一次着色器缓存；重建完成后暖启动约 14–16 秒）。
- **画质承诺**：**100% 画面无损**（不降分辨率、不降阴影/反射/纹理细节、不改 VRS/LOD/景深逻辑；全场景 4K 1:1 截屏人工复核无伪影、零错误、零 RR 回退）。

### 着色器编译器无损深度优化（Wave 1 & Wave 2C）
- **全函数 SSA 安全布尔因式分解（`factor_bool_selects`）**：在严格指令数收益门控与 De Morgan 变换下消除冗余布尔 `select` 链并生成单指令 `NegSelect`（配 512 组全真值表穷举单测）。高密度闹市头号热点着色器 `19acd330dacc8f32` 的 `select i1` 数量 **`1,538 → 112`（-92.7%）**，总指令数 `-1,327`，GPU 耗时 **`1.585 → 0.687 ms`（-56%）**；`940c2635dc1312f4` 耗时 **`0.694 → 0.344 ms`（-50%）**。
- **O(N) 区间数据流 `LegacyMul::Safe` 消除 + 22 条 `v_cmp_class` 常量掩码位精确快路径**：基于前向有限值/区间域分析安全移除可证有限乘法上的冗余 `mul_legacy` 分支，并为 `v_cmp_class_f32/f16` 常见常量掩码提供位精确快路径（65,536 全掩码穷举单测）。
- **Wave32 主机默认开启 `MeshLs32::Auto`（`LARP_MESH_LS32`）**：对可证安全（零 LDS / 零屏障 / 零 UAV 写）且输出 `≤ 8 KiB` 的紧凑 Mesh Shader 默认折叠为单波前 `[32, 1, 1]` 执行（可通过 `LARP_MESH_LS32=0` 关闭）。
- **Wave 1 编译器 Pass 整合**：引入 `keep_old`、`lds_batch`、`DOM_LOADS`、`MASKED_SELECT`、`HANDLE_HOIST`、`split_i64_pair_eq` 与 `point_rounds` 联合优化。

### 热点 HLSL 无损替换着色器与视图合成 -96%（Wave 2B / 2D / 2E）
- **新增 / 重构 5 组位精确热点 HLSL 替换（1M + 2M 双堆全编，总计 285 份产物 / 101 组双堆着色器，`refused=0`）**：后处理（`6318f669`）、时域重投影（`7c649c42`，约 -20%）、计算管线（`34fb51b8`，约 -15%）、G-Buffer（`43e24028`，`0.415 → 0.115 ms`）与植被 Voxel-AO（`d3bf7d8dc468a3d7`）。
- **热点植被像素着色器波前透明早退与 `Load3` 合并**：为 `voxel_foliage_ps.hlsli`（`64ea0f34`/`6539386a`）、`d3bf7d8dc468a3d7` 与 `foliage_dither_gbuffer_ps.hlsli`（`d9fcb8a4`/`43fc2af1`）增加 `WaveActiveAllTrue(albedo.w == 0)` 早退、合并距离淡出与帧号为单次 `Load3` 并清理八面体法线死 `mul_legacy`，植被单批次归一化耗时降低 **14%–34%**。
- **`.views` 新增 `bytes_in_heap` 声明（`shader_replace.rs`）**：为 12 个逐行审计的热点替换着色器声明缓冲驻堆布局，并跳过未绑定 `t252` 的全表遍历，每帧 `EVERY_ENTRY` 视图合成 **`3,324.4 → 129.9` 次/帧（-96.1%）**。

### GPU 录制、内存同步与显存诊断优化（Wave 1 / 2A / 2C / 2D）
- **D3D12MA SRWLOCK + `emit_mips_waves` + 2 线程并行解瓦片**：消除分配器锁争用，优化 Mip 预创建批处理与纹理并行解瓦片。
- **内存同步与拷贝追踪重构（`memory.rs` / `host.rs`）**：合入批量同步 fence、`FastMap` 查表、O(1) `retained_spans` 与 `trim_copy_runs_scratch` 复用，并补齐 `pop_graphics` 去重与 `sessionwatch` 监控。
- **Draw 热路径去原子锁（`pipeline.rs` / `draw.rs` / `list.rs`）**：冷路径 `is_skipped()` 防护 + TLS 批量 `DRAWN`/`DISPATCHED` 原子计数（`COUNT_BATCH=64`）。
- **显存超预算 13 池诊断（`hostmem.rs`）**：首次触及 WDDM 显存预算时自动在日志输出 13 个显存池细分占比，便于排查 12 GB 显卡高负载换出。
- **实测性能提升（RTX 5070 12 GB，4K 性能档 + DLSS RR + 太阳/局部阴影 Ultra）**：`CardTimes` 显卡渲染队列耗时实测降低 **4.5–5.4 ms**（闹市 `40.82 → 36.25 ms`、海岸 `36.37 → 30.93 ms`）；闹市酒吧漫游均帧 **`29.07 → 30.61 FPS`（FG `58.1 → 61.2`，+5.3%）**，冲刺甩镜同绘制量区间均帧 **`29.32 → 30.27 FPS`**、1% Low **`16.8 → 20.5 FPS`（+3.7 FPS）**、帧间隔抖动 d95 `-8.2 ms`。

---

## `v1.3.0-yu.1`（基于上游 `v1.3.0` 底座 + DLSS 光线重构/光追深度修复 + 景深开关）

- **上游底座**：`larpcity/larp` **`v1.3.0`**（完整合并方案 B 全部性能、画质、输入与稳定性更新），叠加 Larp-YU 全部自研优化。
- **着色器缓存影响**：相对 `v1.2.3-yu.1` 为 **FULL**（因合入上游 `v1.3.0` 着色器编译器提速、SSR 4×4 修复、阴影 LanePairs 及作用域着色器缓存，首次升级会自动重建缓存一次）；后续仅更新运行时的 `v1.3.0-yu.x` 小版本保持 **NONE**。

### 光线重构（DLSS RR）与光追反射/阴影深度修复
- **开启 DLSS RR 默认绕过游戏反射空间滤波与双边模糊（`g_refl_spatial_filter = 0`、`blur_count = 0`）**：
  - 彻底消除 `reflection_quality = ultra`（真全分辨率 4× 反射像素）下因 `blur_count = 16` 触发的大面积紫/青/绿彩虹火点污染，并将未预模糊的清晰反射直接交由 DLSS-RR 重建；省去的双边模糊几乎完全抵消全分辨率追踪开销（实测 2K Quality 下仅约 +0.1 ms）。
  - 保留反射/GI 时域历史与太阳光追双边降噪（避免皮肤/曲面 1/2-RPP 椒盐噪点）；支持 `LARP_TITLE_DENOISERS=1` 回退保留原生反射滤波，`=0` 同时重置时域历史。
- **修复绕过反射模糊时的 `SpecularHitDistance` 丢失（`draw.rs`）**：
  - 新增监听 `4031c6c05fa7ec48`（`CS_TemporalResolveOpaque_FrameStatistics`，Pass `0x0B`），从 `Cbv s1+144` 与 `Srv s1+40` 捕获真实全分辨率 `RGBA16F` 反射命中距离缓冲。
- **修复 DLSS-RR 引导缓冲 3 处精度 Bug（`rr/convert.rs`）**：
  - 修复 `1920×1088 → 1920×1080` 渲染网格裁剪下的 `SpecularHitDistance` 纵向 8 像素错位。
  - 修复天空/未命中哨兵值（`±10000.0`）被归零为 `0.0`（误标为贴面接触反射）的问题，改为规范的 FP16 `65504.0`（`HALF_MAX`）。
  - 修复未写入/天空像素粗糙度为 `0.0`（误判为镜面）的问题，修正为 `1.0`。
- **修复光追阴影选项生效时机（`settings.rs`）**：
  - 将 `rt_directional_shadows`（光追太阳阴影）与 `rt_lod_light_shadows`（光追远景灯光阴影）由 `When::Now` 修正为 `When::Reset`，确保在 `F10` 菜单修改后正确触发全分辨率近+远景 RT 太阳阴影资源重建。

### 新增画质控制与调试能力
- **远景景深实时开关（`LARP_DOF` / `F10 → 帧`）**：支持在游戏内实时开关景深（Depth of Field），消除远景过度发糊与抖动，无需重启。
- **全分辨率帧截图开关（`LARP_CAPTURE_FULL=1`）**：默认保持半分辨率截图性能不变，按需开启 1:1 原始输出分辨率无损截图用于画质对比。

### 完整合入上游 `v1.3.0` 性能、画质与稳定性增强
- **着色器与渲染正确性**：SSR 4×4 修复（`#3251`）、分块阴影 LanePairs（`#2586`）、`#2233` 着色器降级加速、作用域着色器缓存（`#3099/#3683/#3875/#3755`）、修复管线磁盘 Blob 缓存改用未移出 `stage_dxil` 计算稳定哈希。
- **GPU 录制与显存性能**：温热管线清单（`#2007/#2667`）、静态采样器代数管理（`#2206`）、提交外增量阶段清扫（`#3986`）、单遍别名查找（`#1926`）、4× DirectStorage 吞吐（`#3951`）。
- **帧生成、稳定性与输入/诊断**：Streamline FG 相机修正（`#3838/#655`）、`lod_scale` 保持（`#1937`）、30 分钟长跑越界崩溃修复（`#3844/#4031`）、键鼠/手柄多处输入修复（`#1254/#2772/#2747/#3212/#3864`）、DLSS Preset 支持（`#1408`）与崩溃/日志头诊断增强（`#3345/#4191/#2480/#3378/#81`）。

---

## `v1.2.3-yu.1`（基于上游 `v1.2.3` / `eb85fe3` + 271 项增强提交）

- **上游底座**：`larpcity/larp` `v1.2.3`（`eb85fe3` + `f9ca48b`），并向后移植了上游后续周期内多项核心性能与稳定性 PR。
- **着色器缓存影响**：相对纯原版 `v1.2.3` 为 **FULL**（因包含 Wave32 着色器编译优化与新增 HLSL 替换着色器，首次升级会自动重建缓存一次）；后续仅更新运行时/Hook 的 `v1.2.3-yu.x` 小版本将保持 **NONE**。

### 视觉与画质修复
- **彻底修复浅水 / 小泳池泡沫闪烁（`water_disturber_sync`）**：
  - 完整逆向定位 Update 线程（`MasterGraph`）与 `phase 17` 水面渲染子线程的 3 处无锁数据竞态：渲染中途双缓冲翻页、静态喷口扰动器在渲染线程直接写回 Update 写缓冲、以及 `UpdateStaticBounds` 无锁清零重建静态扰动列表。
  - Hook 全部 4 个单调用点（`SwapDisturbers` `+0x0395BD34`、`WaterSurfacePhase` `+0x00A8DD7C`、`AddStaticDisturbers` `+0x00AA2A4D`、`UpdateStaticBounds` `+0x008453CF`），覆盖 `phase 17` 全部 8 处扰动器读取点，结合 Swap epoch 追踪实现零重复、零丢失、零跨帧撕裂（可通过 `LARP_WATER_DISTURBER_SYNC=0` 禁用）。
- **DLSS 光线重构（Ray Reconstruction）深度集成与画质修复**：
  - 集成 DLSS Ray Reconstruction（基于上游 PR `#930`），支持裁剪网格 G-Buffer 匹配与 NIS 暂存缓冲。
  - 绑定真实全分辨率 `SpecularHitDistance` 缓冲并默认保留引擎原生时空降噪器，消除光追阴影与反射中的静止蓝噪颗粒感与低分辨率模糊感，避免潮湿场景 GPU 停顿（支持 `LARP_TITLE_DENOISERS` 调试覆盖）。
  - 修正相机平移矩阵提取优先级，关闭高光/明亮表面误触发的 Reactive Mask，完善 RR 视口相机 Hook。
- **分辨率与水体/阴影正确性修复**：
  - 规避奇×奇 16px 渲染网格导致的 1440p UQ 水面/反射分块异常。
  - 在非像素 SRV 屏障中补齐 RT 同步；合入水体 NaN 防护（PR `#637`）、阴影 LanePairs（PR `#2549`）、NVIDIA `USER_ZERO` 修复（PR `#2811`）、`interp f16` / 位运算修饰符（PR `#2095`）、描述符表预偏移（PR `#2805`）、紫边着色器非有限值防护（`#577`）、越界 SRV/UAV Mip/Slice 视图钳位（PR `#2180`）与闲置 LDS 读取保护（PR `#2404`/`#2410`）。

### 帧生成与帧率平滑
- **异步计算 DLSS-G 队列（`LARP_FG_ASYNC_GEN`）**：使用独立 Async Compute 队列重叠评估帧生成，并与 `copy_fence` 对齐消除提交线程 Present 停顿。
- **低延迟节奏控制与三缓冲交换链**：合入独立高优先级 Present 队列与 GPU 锚定节奏控制（PR `#2301`），启用三缓冲 `FLIP_DISCARD` 交换链，默认采用 2 帧在途低延迟节奏（`LARP_FG_LOW_LATENCY`）避免万级 Draw Call 场景 GPU 饥饿。
- **宽屏过场帧生成保持**：在黑边过场期间通过 UAV 清空保持异步计算 DLSS FG 持续激活。

### CPU / GPU / 显存性能优化（Wave P1–P3）
- **Wave P3**：默认开启每线程 `texture_at` TLS 缓存、AVX2 安全内存拷贝（PR `#3568`）、零分配矩形绘制（PR `#2165`）、Pro Audio 音频线程优先级（PR `#2022`）、分页器停顿修复（PR `#2411`）及卡死/溢出修复（`#553`/`#3367`）。
- **Wave P2**：持久化 DLSS RR 描述符环 + Critical 显存常驻优先级、合入 `HostList`/ownedslab/上传区池化（PR `#3462`）。
- **Wave P1**：非提交线程 Mip 预创建、WDDM 分级显存常驻优先级、写时复制（CoW）BLAS、范围分配器修剪、分离式缓冲堆与别名池迁移（PR `#2455`）、深度 UAV 延迟分配（PR `#2420`）、空命令列表零拆分跳过（PR `#1230`）、`ID3D12GraphicsCommandList7` 直接调用（PR `#2416`）、宏观块合并纹理编解码与静态 Swizzle LUT（PR `#1716`）、`xmem` 占位符无拆分合并（PR `#2392`）、位精确绘制状态去重、批处理屏障与无锁 `IN_AIR` seqlock。

### 着色器编译器与 HLSL 替换（267 份双堆编译产物）
- 合入 SM 6.2 原生 FP16 降级（PR `#759`，按硬件 `OPTIONS4` 自动门控）、连续 `rawBufferLoad.f32` 64/128 位合并（PR `#1509`）、Wave32 整数/位运算/`ballot` 折叠与分支事实推导（PR `#1634`/`#1635`/`#1636`）、`R32_UINT` 打包写回修复（PR `#2098`）。
- 新增并优化多组位精确 HLSL 替换着色器：消除 128 轮循环屏障与共享原子争用的曝光直方图（`fd46520032208bed`）、植被与 G-Buffer 早丢弃及 Voxel-AO 边界前置（`b0e293b1`/`47ec4323`/`d9fcb8a4`/`43fc2af1`）、后处理（`6318f669`）与 `0184869d`。

### 稳定性、内存与音频
- 合入 RT Meshlet 解码越界检查与 NaN 顶点清洗（PR `#2004`）、提交内存/页面文件增长保护（PR `#2469`）、来电音频读回与描述符清理修复。
- 完整保留并整合 10 国语言本地化、键鼠 1:1 直控、DualSense HID 自适应扳机/触觉反馈、`nv-profile` 与 `zip-logs` 诊断工具。
