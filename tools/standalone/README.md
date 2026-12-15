# Larp-YU · Windows x64

双击 `series-x.cmd` 启动 Series X，或双击 `series-s.cmd` 启动 Series S。画质、分辨率、超分、光线重建和帧生成均由 F10 控制。两个入口运行 `bin\larp.exe`，共用 `data`、`cache` 和 `controls.ini`。

请使用已核验的发布包。两个 CMD 仅对本次启动的 PowerShell 进程指定执行策略，不修改用户或系统的长期设置。

首次启动时，粘贴含有 `game_scarlett_master.exe` 的文件夹路径。验证后保存在 `game-dir.txt`，升级时会沿用。如需片头，可在命令行传入 `-Intro`。

- F10 打开设置。分辨率、光线重建（RR）和部分帧生成后端需要重启后生效。切换 DLSS 档位时，游戏会重新创建部分渲染资源。
- F9 打开性能面板。帧率上限在 F10 中选择 30、40 或 60。帧生成开启时，显示帧率可以高于基础帧率。
- 启用 RR 时默认使用 F。两个入口都不会重写你在 F10 中保存的画质。切换 S 和 X 也会沿用上次选择的输出分辨率。
- `options.ini` 中的 `stream_budget` 保持 `default` 时，流送预算交给菜单。填写数字会优先使用该值，单位为 MB。旧的 `frame_rate` 项不再生效。
- 日志在 `logs\play.log` 和 `logs\stdout.log`，下一次启动会覆盖。管线在游戏启动期间加载。首次运行和更新驱动后可能需要更长时间。

## 执行调度

- Series X 默认使用 5 个录制线程，在支持的原生 Windows 环境下启用 D3D12 计算队列和异步纹理上传。无法安全转交的批次继续在 DIRECT 队列执行。DirectStorage 磁盘缓存达到 10 GiB 时停止新增写入，保留已有缓存。
- Series X 在支持独立纹理上传的 NVIDIA 独显上，按复用情况和显存预算保留暂时不用的完整纹理。该策略会占用额外显存，保持原有纹理层级和流送设置。启动前可通过 `LARP_KEPT_MIPS_MB` 指定固定上限，设为 `0` 可关闭保留。
- Series S 默认使用 7 个录制线程。可加 `-NativeCompute -AdaptiveMips` 启用上述计算和纹理调度。
- 两个入口都支持启动前设置 `LARP_SUBMIT_PRIORITY=0` 恢复原提交优先级，或设置 `LARP_ASYNC_MIP_UPLOADS=0` 关闭异步纹理上传。

## Gamepad P5

如果 Windows 将手柄识别为 `Gamepad P5`（USB `36E6:3005`），请在启动游戏前接好手柄。启动器会在检测到这款手柄时加载 `bin\p5\SDL3.dll`，其他情况下保留原来的输入方式。当前 USB 模式的两个扳机按按键读取，只有松开和按下两种状态。

重新部署时可从 [SDL 3.4.22 官方发布页](https://github.com/libsdl-org/SDL/releases/tag/release-3.4.22) 获取 `SDL3-3.4.22-win32-x64.zip`。压缩包的 SHA-256 为 `274a51d063f1e66dc4a529af80e52e5f9de382be3f045b84f0560d76b277f417`。将 DLL 置于上述子目录，许可证放入 `licenses\sdl\LICENSE.txt`。

若手柄可用但按键显示为键盘，可在退出游戏后将 `data\7952987A\menu_style.ini` 的 `prompts` 设为 `xbox`。输入方式保留自动，仍可使用键鼠。启动日志 `logs\play.log` 中的 `host pads: connected: Gamepad P5 slot=0` 表示游戏已将它识别为第一个手柄。

## 部署

将这里的两个 CMD 和 `bin\launch.ps1` 复制到现有运行包的对应位置。首次安装可复制 `options.ini`，更新时保留原有流送预算。将同一次构建得到的 `target\release\larp.exe` 和完整的 `target\shader-replace` 目录配套放入 `bin`，保留运行库、游戏目录配置、按键配置、设置、存档及缓存。无需复制任何回放或测试脚本。
