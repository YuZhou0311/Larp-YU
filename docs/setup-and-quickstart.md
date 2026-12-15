# Setup, Quick Start & Save Migration Guide

> **Important:** This repository contains **only** the open-source `larp.exe` compatibility layer (`GPL-3.0-or-later`). It contains **no** Xbox Series game files or assets.

---

## 1. Prerequisites & Folder Layout

To run your Xbox Series title on Windows, you need **two things**:
1. **Your own unpacked Xbox Series game files folder** (legally obtained Xbox Series title files).
2. **The full Larp-YU runtime folder** (which includes `series-s.cmd`, `series-x.cmd`, `options.ini`, `bin\larp.exe`, `bin\D3D12\`, `bin\dlss\`, `bin\fsr\`, and `bin\shader-replace\`).

> [!WARNING]
> **Download a `...-FULL.zip` release package (not "Source code (zip)")!**
> Running `larp.exe` outside a `Larp\bin\` folder without `shader-replace\` will fail immediately with:
> `Error: no replacement shaders: none of these folders exists: ...\shader-replace`
> Download **`...-FULL.zip`** from [**Releases**](https://github.com/YuZhou0311/Larp-YU/releases/latest) for a first install, or extract **`...-UPDATE.zip`** over an existing `Larp\` folder to update without losing saves or caches.

Expected `Larp\` folder layout:
```text
Larp\
├── series-s.cmd
├── series-x.cmd
├── options.ini
├── controls.ini          (optional — see docs/controls.example.ini)
├── game-dir.txt          (created after the first folder prompt)
├── mods\                 (optional — drop .dll / .asi trainers here)
├── mfg\                  (optional — drop external winmm.dll / MFGUnlocker.dll here; also needs bin\streamline\ and LARP_MFG_UNLOCKER=1)
└── bin\
    ├── larp.exe
    ├── launch.ps1
    ├── p5\SDL3.dll       (USB Gamepad P5)
    ├── dlss\
    ├── fsr\
    ├── streamline\       (optional — NVIDIA Streamline: sl.interposer.dll, sl.common.dll, sl.dlss_g.dll, sl.reflex.dll, sl.pcl.dll; needed by MFGUnlocker)
    └── shader-replace\
```

---

## 2. Step-by-Step First Launch

### Step 1 — Point Larp-YU to your Xbox Series game files folder
Start `series-x.cmd` or `series-s.cmd`. When prompted, paste the path to the **folder** containing `game_scarlett_master.exe`. The launcher validates the folder and saves its path to `game-dir.txt`. Existing valid paths are reused. Both launchers share saves and F10 settings, including any explicit output resolution.

The Series X launcher enables native compute, asynchronous mip uploads and adaptive texture retention on supported hardware. Adjust picture settings in F10. To reproduce the [coast test](4k-architecture.zh-CN.md), choose 3840×2160, DLSS Performance, RR F, frame generation off and Ultra global illumination, reflections and directional shadows.

If an older release stops with an unsigned script error, update both CMD files and `bin\launch.ps1` together from a verified package. Each launcher uses `-ExecutionPolicy Bypass` only for the [current PowerShell session](https://learn.microsoft.com/powershell/module/microsoft.powershell.core/about/about_powershell_exe?view=powershell-5.1#-executionpolicy). No system policy change or administrator rights are required. Managed devices still follow organizational policy.

### Step 2 — Optional NVIDIA shader heap troubleshooting
If you see a device removal error after loading, check the NVIDIA profile and the [troubleshooting guide](troubleshooting-and-crashes.md). Skip this step if your current profile works.

With the Enhanced `larp.exe`, you **do not** need NVIDIA Profile Inspector. Open **Windows PowerShell as Administrator** and run **one** line (replace the path with your actual `Larp\bin\larp.exe` path):

- **For 12 GB+ VRAM cards** (RTX 3060 12GB, 3080 12GB, 3090, 4070+, 5070+, 5080, 5090):
  ```powershell
  & "C:\path\to\Larp\bin\larp.exe" nv-profile --mb 2048
  ```
- **For 8–10 GB VRAM cards** (RTX 3060 Ti, 3070, 3070 Ti, 3080 10GB, 4060, 4060 Ti 8GB):
  ```powershell
  & "C:\path\to\Larp\bin\larp.exe" nv-profile --mb 1024
  ```

*(You can check the current setting anytime without admin rights using `& "C:\path\to\Larp\bin\larp.exe" nv-profile`.)*

### Step 3 — Laptop / Dual-GPU Users: Dedicated GPU Selection
Since **v1.1.8 (#852)**, `larp.exe` automatically prefers high-performance hardware D3D12 adapters that support Enhanced Barriers and skips integrated GPUs that lack it. If your laptop still routes `larp.exe` to an iGPU (e.g., `exit -1073740791` / `WaterTarget`), also set it manually:
1. Open **Windows Settings > System > Display > Graphics**.
2. Click **Add desktop app** and select `Larp\bin\larp.exe`.
3. Set GPU preference to **High Performance** (your dedicated RTX / Radeon GPU).

### Step 4 — Choose `series-s.cmd` or `series-x.cmd` by VRAM

| GPU VRAM | Recommended Launcher | Recommended `options.ini` | Recommended `F10` Menu Settings |
|---|---|---|---|
| **16–32 GB** (RTX 4080/4090/5070 Ti/5080/5090, RX 7900/9070 XT) | `series-x.cmd` | `stream_budget = default` | DLSS/FSR Quality, Frame Gen 2x–4x, Reflex On |
| **12 GB** (RTX 3060 12GB, 4070, 5070, RX 6700 XT / 9060 XT) | `series-s.cmd` *(or `series-x.cmd` w/ budget)* | `stream_budget = 3000` (if Series X) | DLSS/FSR Quality or Balanced, Frame Gen 2x |
| **8–10 GB** (RTX 3070, 3070 Ti, 3080 10GB, 4060 Ti 8GB) | **`series-s.cmd`** | `stream_budget = 2500` (8 GB cards: auto ≈2500 if unset) | DLSS Quality or Balanced, Frame Gen 2x, Texture Detail Default/-1 |
| **6 GB** (RTX 2060, 3060 Laptop, 4050 Laptop — *tight!*) | **`series-s.cmd`** | `stream_budget = 1500` | DLSS Performance, Texture Detail -2, close browsers/overlays |

> [!NOTE]
> **Do I always launch via a CMD file?**
> Yes! Do **not** double-click `larp.exe` directly — both launchers set `LARP_CACHE_DIR`, `LARP_DATA_DIR`, `LARP_DLSS_PATH`, and `LARP_FSR_PATH`. You can right-click `series-s.cmd` or `series-x.cmd` and click **Send to > Desktop (create shortcut)** for one-click launching.
>
> For a **Gamepad P5** in USB mode, connect it before launch. See the [P5 setup notes](controls-and-input.md#gamepad-p5).

### Step 5 — Wait for Shader Precompilation at Startup!
On first launch (or after clearing `Larp\cache`), **all keyboard, mouse, and controller input is intentionally held** until the pipeline compilation counter at the top of the window reaches 100%. Once `play.log` prints:
```text
pipelines: every queued one is made, the title gets its input
```
your controller, keyboard, and mouse will immediately work!

Right after the counter reaches 100%, the title lands on its idle screen, which can look like a plain grey screen that waits for a **Start** press — that is expected, not a hang. Press **Enter** (keyboard) or **Start**/**A** (controller) to continue to the title menu.

---

## 3. Updating GPU Drivers, Moving the Cache, or Updating `larp.exe`

- **Driver updates (v1.1.7+):** Native Windows pipeline caches are automatically scoped by adapter, driver version, and PIX mode (`cache\pipelines\blobs-windows-v1-<adapter>-<driver>-plain`, PR #376), so driver updates safely create a fresh folder without colliding with old blobs. You can delete older driver folders (or the legacy `cache\pipelines\blobs\` folder) to reclaim ~6 GB of disk space.
- **Move pipeline cache to another drive (#512):** Set `LARP_PIPELINE_CACHE_DIR=D:\larp-pipelines` or add `pipeline_cache_dir = D:\larp-pipelines` in `data\7952987A\settings.ini`.
- **Upgrading from yu.3 or yu.4** — Close the game, back up any customized launch scripts, then merge the UPDATE archive’s `Larp` directory with the existing one. Retain `data`, `cache`, `controls.ini`, `options.ini` and `game-dir.txt`. Set the frame-rate cap in F10. The old `options.ini` frame_rate entry is ignored.
- **Deleting `Larp\cache` never touches your saves** — saves always live in `Larp\data\`.

---

## 4. Migrating Game Saves (Darner / VIctory / FoxHound ↔ Larp)

Saves are **100% compatible** across Darner, VIctory, FoxHound, and Larp because they all use the same Xbox save container format — **as long as you copy BOTH `saves` and `storage` into the exact folder level**:

1. **Close the game completely.**
2. Open your source save directory:
   - **Darner:** `%LOCALAPPDATA%\darner\data\7952987A\`
   - **VIctory / FoxHound:** `%LOCALAPPDATA%\victory\data\7952987A\`
3. Copy **both** the **`saves`** folder and the **`storage`** folder.
4. Paste them directly into **`Larp\data\7952987A\`** so the final paths are:
   - `Larp\data\7952987A\saves\`
   - `Larp\data\7952987A\storage\`

> [!IMPORTANT]
> If you only copy `saves` without `storage`, or accidentally create an extra nested folder (`Larp\data\7952987A\7952987A\saves`), the game will treat the profile as empty, start from scratch, and overwrite it! Always keep a backup copy first.
