# Changelog / 更新日志

所有 **Larp-YU** 的重要版本变更均记录于此。本分支严格遵循上游 `larpcity/larp` 版本底座进行编号。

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
