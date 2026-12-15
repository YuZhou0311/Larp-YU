# Larp-YU · Windows x64

## Series X 4K 性能入口

双击 `series-x-4k.cmd`。适用于支持 DLSS 光线重建的 NVIDIA 显卡。本次启动使用无边框 3840×2160、DLSS 性能档、RR 预设 F、关闭帧生成，基础帧率上限为 60。启用原生计算队列、异步纹理上传和自适应纹理保留。全局光照、反射、太阳阴影沿用 F10 的设置，实测时三项均为超高。

该入口与常规入口共用存档和缓存。预设覆盖的选项在本次运行中只读。用常规入口可恢复之前保存的设置。此入口将 DirectStorage 磁盘缓存的新增写入限制在 10 GiB 容量内，保留已有缓存。

## 常规入口

双击 `series-x.cmd` 或 `series-s.cmd`。两个入口只切换主机型号，都运行 `bin\larp.exe`，共用本目录的 `data`、`cache` 和 `controls.ini`。首次启动时，粘贴含有 `game_scarlett_master.exe` 的文件夹路径。验证后保存在 `game-dir.txt`，升级时会沿用。如需片头，可在命令行传入 `-Intro`。

- F10 打开设置。分辨率、光线重建（RR）和部分帧生成后端需要重启后生效。切换 DLSS 档位时，游戏会重新创建部分渲染资源。
- F9 打开性能面板。帧率上限在 F10 中选择 30、40 或 60。帧生成开启时，显示帧率可以高于基础帧率。
- 启用 RR 时默认使用 F。两个入口都不会重写你在 F10 中保存的画质。切换 S 和 X 也会沿用上次选择的输出分辨率。
- `options.ini` 中的 `stream_budget` 保持 `default` 时，流送预算交给菜单。填写数字会优先使用该值，单位为 MB。旧的 `frame_rate` 项不再生效。
- 日志在 `logs\play.log` 和 `logs\stdout.log`，下一次启动会覆盖。管线在游戏启动期间加载。首次运行和更新驱动后可能需要更长时间。

## 原生计算队列

在原生 Windows 上用 `series-x.cmd -NativeCompute` 可试用独立的 D3D12 计算队列。该参数保留游戏原有的 5 个录制线程，以便游戏开启异步计算。无法完整转交的批次会在 DIRECT 队列执行。下次不带该参数启动即可回到 7 线程的默认路径。这项改动在 RTX 5070 上做过对照，其他硬件的收益需要单独验证。两种路径都默认提高异步提交线程优先级，可在启动前将 `LARP_SUBMIT_PRIORITY` 设为 `0` 恢复原优先级。

`-NativeCompute` 也允许图形队列在上一批计算运行时上传尚未公开的新纹理，已公开的旧纹理仅可并行读取。需要单独关闭这项调度时，在启动前将 `LARP_ASYNC_MIP_UPLOADS` 设为 `0`。

`series-x.cmd -NativeCompute -AdaptiveMips` 还可在原生 Windows 的 NVIDIA 独显上按复用情况和显存预算保留更多暂时不用的完整纹理。需要独立纹理上传可用。不会修改纹理层级或游戏流送设置。RTX 5070 的海边转向测试中平均多用约 467 MiB 本地显存，平均帧率约提高 0.8%。去掉 `-AdaptiveMips` 恢复原缓存策略。若同时指定这两个参数，已有的 `LARP_KEPT_MIPS_MB` 有效数值会优先于动态上限，设为 0 可关闭保留。

## Gamepad P5

如果 Windows 将手柄识别为 `Gamepad P5`（USB `36E6:3005`），请在启动游戏前接好手柄。启动器会在检测到这款手柄时加载 `bin\p5\SDL3.dll`，其他情况下保留原来的输入方式。当前 USB 模式的两个扳机按按键读取，只有松开和按下两种状态。

重新部署时可从 [SDL 3.4.22 官方发布页](https://github.com/libsdl-org/SDL/releases/tag/release-3.4.22) 获取 `SDL3-3.4.22-win32-x64.zip`。压缩包的 SHA-256 为 `274a51d063f1e66dc4a529af80e52e5f9de382be3f045b84f0560d76b277f417`。将 DLL 置于上述子目录，许可证放入 `licenses\sdl\LICENSE.txt`。

若手柄可用但按键显示为键盘，可在退出游戏后将 `data\7952987A\menu_style.ini` 的 `prompts` 设为 `xbox`。输入方式保留自动，仍可使用键鼠。启动日志 `logs\play.log` 中的 `host pads: connected: Gamepad P5 slot=0` 表示游戏已将它识别为第一个手柄。

## 部署

将这里的三个 CMD 和 `bin\launch.ps1` 复制到现有运行包的对应位置。首次安装可复制 `options.ini`，更新时保留原有流送预算。将同一次构建得到的 `target\release\larp.exe` 和完整的 `target\shader-replace` 目录配套放入 `bin`，保留运行库、游戏目录配置、按键配置、设置、存档及缓存。无需复制任何回放或测试脚本。
