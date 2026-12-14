# Releases — which one do I download?

Releases are published on [GitHub Releases](https://github.com/YuZhou0311/Larp-YU/releases).

## Windows x64 · v1.3.0-yu.3

| Download | Contents |
|---|---|
| [FULL](https://github.com/YuZhou0311/Larp-YU/releases/download/v1.3.0-yu.3/larp-yu-v1.3.0-yu.3-windows-x64-FULL.zip) | First install. Includes the executable, shaders, Windows support libraries, D3D12, DLSS, FSR, P5 support and the two launchers. You supply the game files. |
| [UPDATE](https://github.com/YuZhou0311/Larp-YU/releases/download/v1.3.0-yu.3/larp-yu-v1.3.0-yu.3-windows-x64-UPDATE.zip) | Upgrade from yu.2. Includes the executable, replacement shaders, launchers, P5 support, documentation and notices. Requires the existing Windows runtime libraries. |
| [SHA256SUMS.txt](https://github.com/YuZhou0311/Larp-YU/releases/download/v1.3.0-yu.3/SHA256SUMS.txt) | SHA-256 of each ZIP. Use `Get-FileHash -Algorithm SHA256` on the downloaded file. |

Both ZIPs have a top-level `Larp\` folder. Close the game first. Merge that folder into the existing installation without creating a second `Larp\` level. Back up customized launch scripts before updating. UPDATE leaves `data\`, `cache\`, `game-dir.txt`, `controls.ini` and `options.ini` intact. The optional xess-cuda and Streamline components are separate downloads.

Start `series-s.cmd` or `series-x.cmd`. Supply your game directory if prompted, wait for pipeline preparation, then press A or Enter. Both modes share F10 settings and saves. [Full setup instructions](setup-and-quickstart.md).

## Cache impact

**FULL compared with v1.3.0-yu.2** for both downloads. Keep your cache folder. Shader translation and replacement programs changed, so the first launch can take longer.

Since **v1.1.7 (PR #376)**, native Windows pipeline blobs are stored per adapter, driver version, and PIX mode (`cache\pipelines\blobs-windows-v1-<adapter>-<driver>-plain`), so driver updates automatically start a clean cache folder without colliding with older driver blobs. You can also relocate `cache\pipelines` to another drive with `LARP_PIPELINE_CACHE_DIR` or `pipeline_cache_dir` in `settings.ini` (**#512**).

## Shader and pipeline cache labels

Every release states, right under its title, what updating from the previous release does to your cache — so you can skip an update if you don't want to recompile:

| Label | Meaning |
|---|---|
| **NONE** | No shader/pipeline recompile. Drop-in `larp.exe` update, first launch is normal. |
| **PARTIAL** | Only pipelines for new/changed features are created on first launch (a bit longer, not a full recompile). The existing shader cache is reused. |
| **FULL** | The shader translator or replacement shaders changed, so the first launch recompiles all shaders/pipelines (can take a while). Later launches reuse the new cache. Keep your `cache\` folder — it is invalidated automatically, deleting it changes nothing. |

The release notes also include the executable checksum. The native Windows pipeline cache stays scoped to the adapter, driver and PIX mode.
