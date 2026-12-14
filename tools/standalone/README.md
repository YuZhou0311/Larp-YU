# 日常试玩版

双击 `series-x.cmd` 或 `series-s.cmd`。两个入口只切换主机型号，都运行 `bin\larp.exe`，共用本目录的 `data`、`cache` 和 `controls.ini`。在 `game-dir.txt` 的第一行写入游戏目录的完整路径。如需片头，可在命令行传入 `-Intro`。

- F10 打开设置。分辨率、光线重建（RR）和部分帧生成后端需要重启后生效。切换 DLSS 档位时，游戏会重新创建部分渲染资源。
- F9 打开性能面板。帧率上限在 F10 中选择 30、40 或 60。帧生成开启时，显示帧率可以高于基础帧率。
- 启用 RR 时默认使用 F。两个入口都不会重写你在 F10 中保存的画质。切换 S 和 X 也会沿用上次选择的输出分辨率。
- `options.ini` 中的 `stream_budget` 保持 `default` 时，流送预算交给菜单。填写数字会优先使用该值，单位为 MB。旧的 `frame_rate` 项不再生效。
- 日志在 `logs\play.log` 和 `logs\stdout.log`，下一次启动会覆盖。管线在游戏启动期间加载。首次运行和更新驱动后可能需要更长时间。

## 部署

将这里的两个 CMD 和 `bin\launch.ps1` 复制到现有运行包的对应位置。首次安装可复制 `options.ini`，更新时保留原有流送预算。将同一次构建得到的 `target\release\larp.exe` 和完整的 `target\shader-replace` 目录配套放入 `bin`，保留运行库、游戏目录配置、按键配置、设置、存档及缓存。无需复制任何回放或测试脚本。
