# Releases — which one do I download?

Releases are published on [GitHub Releases](https://github.com/YuZhou0311/Larp-YU/releases).

## Windows x64 · v1.3.0-yu.5

| Download | Contents |
|---|---|
| [FULL](https://github.com/YuZhou0311/Larp-YU/releases/download/v1.3.0-yu.5/larp-yu-v1.3.0-yu.5-windows-x64-FULL.zip) | First install. Includes the executable, shaders, Windows support libraries, D3D12, DLSS, FSR, P5 support and two launchers. You supply the game files. |
| [UPDATE](https://github.com/YuZhou0311/Larp-YU/releases/download/v1.3.0-yu.5/larp-yu-v1.3.0-yu.5-windows-x64-UPDATE.zip) | Upgrade from yu.3 or yu.4. Includes the executable, replacement shaders, launchers, P5 support, documentation and notices. Requires the existing Windows runtime libraries. |
| [SHA256SUMS.txt](https://github.com/YuZhou0311/Larp-YU/releases/download/v1.3.0-yu.5/SHA256SUMS.txt) | SHA-256 of each ZIP. Use `Get-FileHash -Algorithm SHA256` on the downloaded file. |

Both ZIPs have a top-level `Larp\` folder. Close the game first. Merge that folder into the existing installation without creating a second `Larp\` level. Back up customized launch scripts before updating. UPDATE leaves `data\`, `cache\`, `game-dir.txt`, `controls.ini` and `options.ini` intact. The optional xess-cuda and Streamline components are separate downloads.

Start `series-s.cmd` or `series-x.cmd` for your saved settings. Series X enables the optimized scheduling path by default. Both CMD files use the bundled PowerShell launcher for this session only. Supply your game directory if prompted, wait for pipeline preparation, then press A or Enter. Both modes share F10 settings and saves. [Full setup instructions](setup-and-quickstart.md).

This launcher update retains the yu.4 executable and shaders. The program reports its original build number. When upgrading from yu.4, an obsolete 4K shortcut may remain in the installation folder. It can be removed after updating.

## Cache impact

**NONE compared with v1.3.0-yu.4** for both downloads. Keep your cache folder. Shader translation and replacement programs are unchanged.

Since **v1.1.7 (PR #376)**, native Windows pipeline blobs are stored per adapter, driver version, and PIX mode (`cache\pipelines\blobs-windows-v1-<adapter>-<driver>-plain`), so driver updates automatically start a clean cache folder without colliding with older driver blobs. You can also relocate `cache\pipelines` to another drive with `LARP_PIPELINE_CACHE_DIR` or `pipeline_cache_dir` in `settings.ini` (**#512**).

## Shader and pipeline cache labels

Every release states, right under its title, what updating from the previous release does to your cache — so you can skip an update if you don't want to recompile:

| Label | Meaning |
|---|---|
| **NONE** | No shader/pipeline recompile. Drop-in `larp.exe` update, first launch is normal. |
| **PARTIAL** | Only pipelines for new/changed features are created on first launch (a bit longer, not a full recompile). The existing shader cache is reused. |
| **FULL** | The shader translator or replacement shaders changed, so the first launch recompiles all shaders/pipelines (can take a while). Later launches reuse the new cache. Keep your `cache\` folder — it is invalidated automatically, deleting it changes nothing. |

The release notes also include the executable checksum. The native Windows pipeline cache stays scoped to the adapter, driver and PIX mode.
