//! XeSS-FG CUDA (`xess-cuda`) frame generation support.
//!
//! Integrates the MIT-licensed `dlssg_for_sm86` (`xess-cuda`) Streamline proxy
//! so users who explicitly choose `frame_generator = xess-cuda` (or
//! `LARP_FRAME_GENERATOR=xess-cuda`) can run Intel XeSS-FG Model 15 through
//! Streamline on native Windows NVIDIA GPUs (driver R580+, up to 4x MFG)
//! without affecting any default frame generation path when `xess-cuda` is not
//! selected.

pub mod cuda {
    use std::path::{Path, PathBuf};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicBool, Ordering};

    const PROXY_DIR: &str = "xess-cuda";
    const PROXY_DLL: &str = "version.dll";
    /// Minimum NVIDIA public driver version (`580.00`) required by the bundled
    /// `dlssg_for_sm86` (`xess-cuda`) runtime.
    pub(crate) const MIN_NVIDIA_DRIVER: u32 = 58000;

    /// Companion files expected under `<xess-cuda>\` beside `version.dll`.
    const REQUIRED_COMPANIONS: [&str; 4] = [
        "dlssg_sm86/backend/sm86_backend.dll",
        "dlssg_sm86/kernels/fg_kernels.dll",
        "dlssg_sm86/runtime/nvngx_dlssg.dll",
        "dlssg_sm86/xefg/xefg_kernels.dll",
    ];

    static START_SET: AtomicBool = AtomicBool::new(false);
    static REQUESTED_AT_START: AtomicBool = AtomicBool::new(false);
    static ACTIVE: AtomicBool = AtomicBool::new(false);
    static PROXY_PATH: OnceLock<PathBuf> = OnceLock::new();
    static WHY_NOT: OnceLock<String> = OnceLock::new();
    static PRELOAD: OnceLock<Result<PathBuf, String>> = OnceLock::new();

    /// Returns whether a setting string selects `xess-cuda`.
    pub fn is_xess_cuda_value(value: &str) -> bool {
        let t = value.trim();
        t.eq_ignore_ascii_case("xess-cuda") || t == "5"
    }

    /// Records the `frame_generator` choice read from `settings.ini` at process
    /// startup, before mod/proxy initialization. `LARP_FRAME_GENERATOR` in the
    /// environment always overrides this value.
    pub fn set_requested_at_start(requested: bool) {
        REQUESTED_AT_START.store(requested, Ordering::Release);
        START_SET.store(true, Ordering::Release);
    }

    /// Whether `xess-cuda` was requested for this launch via
    /// `LARP_FRAME_GENERATOR` or `settings.ini`.
    pub fn requested_at_start() -> bool {
        if let Some(val) = std::env::var_os("LARP_FRAME_GENERATOR")
            .and_then(|v| v.into_string().ok())
            .filter(|v| !v.trim().is_empty())
        {
            return is_xess_cuda_value(&val);
        }
        START_SET.load(Ordering::Acquire) && REQUESTED_AT_START.load(Ordering::Acquire)
    }

    /// Whether the `xess-cuda` proxy was preloaded for this run.
    pub fn active() -> bool {
        ACTIVE.load(Ordering::Acquire)
    }

    /// Path of the loaded `xess-cuda` proxy DLL, if active.
    pub fn path() -> Option<&'static Path> {
        PROXY_PATH.get().map(PathBuf::as_path)
    }

    /// Why `xess-cuda` could not be loaded in this run, if preloading failed.
    pub fn status_reason() -> Option<&'static str> {
        WHY_NOT.get().map(String::as_str)
    }

    /// Human-readable engine name reported in logs and UI overlays.
    pub fn engine_name() -> &'static str {
        "xess-cuda"
    }

    fn backend_forced_non_streamline() -> bool {
        std::env::var("LARP_FG_BACKEND").ok().is_some_and(|v| {
            let t = v.trim();
            !t.is_empty()
                && !t.eq_ignore_ascii_case("streamline")
                && !t.eq_ignore_ascii_case("sl")
        })
    }

    fn validate_proxy_layout(proxy: &Path) -> Result<(), String> {
        if !proxy.is_file() {
            return Err(format!("{} not found", proxy.display()));
        }
        let dir = proxy
            .parent()
            .ok_or_else(|| format!("{} has no parent directory", proxy.display()))?;
        for rel in REQUIRED_COMPANIONS {
            let candidate = dir.join(rel);
            if !candidate.is_file() {
                return Err(format!(
                    "missing xess-cuda companion {} beside {}",
                    rel.replace('/', "\\"),
                    proxy.display()
                ));
            }
        }
        Ok(())
    }

    fn resolve_proxy_path_with(
        env_val: Option<&str>,
        exe_dir: Option<&Path>,
    ) -> Result<PathBuf, String> {
        let proxy = if let Some(raw) = env_val.map(str::trim).filter(|v| !v.is_empty()) {
            let p = PathBuf::from(raw);
            if p.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("dll"))
            {
                p
            } else {
                p.join(PROXY_DLL)
            }
        } else {
            let dir = exe_dir.ok_or_else(|| {
                "cannot resolve larp.exe directory and LARP_XESS_CUDA_PATH is unset".to_owned()
            })?;
            dir.join(PROXY_DIR).join(PROXY_DLL)
        };
        validate_proxy_layout(&proxy)?;
        Ok(proxy)
    }

    fn resolve_proxy_path() -> Result<PathBuf, String> {
        let env_val = std::env::var("LARP_XESS_CUDA_PATH").ok();
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        resolve_proxy_path_with(env_val.as_deref(), exe_dir.as_deref())
    }

    fn query_nvidia_driver_version() -> Result<Option<u32>, String> {
        use windows::Win32::Graphics::Dxgi::{
            CreateDXGIFactory1, CreateDXGIFactory2, DXGI_ADAPTER_DESC1, DXGI_ADAPTER_FLAG_REMOTE,
            DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_CREATE_FACTORY_FLAGS,
            DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IDXGIAdapter1, IDXGIDevice, IDXGIFactory1,
            IDXGIFactory6,
        };
        use windows::core::Interface;

        let skip_flags = (DXGI_ADAPTER_FLAG_SOFTWARE.0 | DXGI_ADAPTER_FLAG_REMOTE.0) as u32;
        let check_adapter = |adapter: &IDXGIAdapter1| -> Option<Result<u32, String>> {
            // SAFETY: querying DXGI adapter descriptor on a live adapter interface.
            let desc: DXGI_ADAPTER_DESC1 = unsafe { adapter.GetDesc1() }.ok()?;
            if (desc.Flags & skip_flags) != 0 {
                return None;
            }
            if desc.VendorId != 0x10DE {
                return None;
            }
            // SAFETY: querying UMD version for IDXGIDevice on this adapter.
            let ver = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
                .map(|umd| crate::host::Host::nvidia_driver_version_from_umd(umd as u64))
                .map_err(|e| format!("CheckInterfaceSupport failed: {e}"));
            Some(ver)
        };

        // SAFETY: standard DXGI factory creation and high-performance adapter enumeration.
        if let Ok(factory6) =
            unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) }
        {
            for index in 0..32 {
                // SAFETY: sequential adapter enumeration on a live factory.
                let Ok(adapter) = (unsafe {
                    factory6.EnumAdapterByGpuPreference::<IDXGIAdapter1>(
                        index,
                        DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                    )
                }) else {
                    break;
                };
                if let Some(res) = check_adapter(&adapter) {
                    return res.map(Some);
                }
            }
            return Ok(None);
        }

        // SAFETY: fallback DXGI 1.1 enumeration.
        let factory = unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }
            .map_err(|e| format!("CreateDXGIFactory1 failed: {e}"))?;
        for index in 0..32 {
            // SAFETY: sequential adapter enumeration on a live factory.
            let Ok(adapter) = (unsafe { factory.EnumAdapters1(index) }) else {
                break;
            };
            if let Some(res) = check_adapter(&adapter) {
                return res.map(Some);
            }
        }
        Ok(None)
    }

    fn evaluate_preconditions(
        wine: bool,
        backend_forced_ngx: bool,
        streamline_dir: Result<PathBuf, String>,
        proxy: Result<PathBuf, String>,
        driver: Result<Option<u32>, String>,
    ) -> Result<PathBuf, String> {
        if wine {
            return Err("requires native Windows (unavailable under Wine/Proton)".to_owned());
        }
        if backend_forced_ngx {
            return Err(
                "blocked by LARP_FG_BACKEND (xess-cuda requires Streamline)".to_owned(),
            );
        }
        streamline_dir.map_err(|why| format!("Streamline runtime incomplete ({why})"))?;
        let proxy_path = proxy?;
        match driver {
            Ok(Some(version)) if version >= MIN_NVIDIA_DRIVER => Ok(proxy_path),
            Ok(Some(version)) => Err(format!(
                "requires NVIDIA driver R580+ (detected {}.{:02})",
                version / 100,
                version % 100
            )),
            Ok(None) => Err("requires an NVIDIA GPU".to_owned()),
            Err(why) => Err(format!("could not verify NVIDIA driver ({why})")),
        }
    }

    fn load_proxy_library(path: &Path) -> Result<(), String> {
        use std::os::windows::ffi::OsStrExt;
        use windows_sys::Win32::Foundation::GetLastError;
        use windows_sys::Win32::System::LibraryLoader::LoadLibraryW;

        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        // SAFETY: NUL-terminated wide path to `xess-cuda\version.dll`, intentionally kept
        // loaded for the process lifetime so Streamline sees its NGX/DLSS-G hooks.
        let module = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            // SAFETY: querying the thread-local Win32 error code immediately after failure.
            let err = unsafe { GetLastError() };
            return Err(format!(
                "LoadLibraryW({}) failed with Windows error {err}",
                path.display()
            ));
        }
        Ok(())
    }

    /// Preloads `xess-cuda\version.dll` before Streamline initializes.
    ///
    /// Safe to call more than once; later calls return the cached outcome.
    /// Never preloads unless `xess-cuda` was requested via `set_requested_at_start`
    /// or `LARP_FRAME_GENERATOR=xess-cuda`.
    pub fn preload() -> Result<PathBuf, String> {
        PRELOAD
            .get_or_init(|| {
                if !requested_at_start() {
                    let msg = "xess-cuda was not selected at startup".to_owned();
                    let _ = WHY_NOT.set(msg.clone());
                    return Err(msg);
                }
                let streamline = crate::slfg::find_runtime().map_err(|missing| {
                    let places: Vec<String> = missing
                        .searched
                        .iter()
                        .map(|p| p.display().to_string())
                        .collect();
                    format!("{} missing from [{}]", missing.file, places.join(", "))
                });
                let path = evaluate_preconditions(
                    crate::host::on_wine(),
                    backend_forced_non_streamline(),
                    streamline,
                    resolve_proxy_path(),
                    query_nvidia_driver_version(),
                )
                .inspect_err(|why| {
                    let _ = WHY_NOT.set(why.clone());
                })?;

                let abs = std::path::absolute(&path).unwrap_or(path);
                if let Err(why) = load_proxy_library(&abs) {
                    let _ = WHY_NOT.set(why.clone());
                    return Err(why);
                }
                let _ = PROXY_PATH.set(abs.clone());
                ACTIVE.store(true, Ordering::Release);
                Ok(abs)
            })
            .clone()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn make_valid_proxy_tree(root: &Path) -> PathBuf {
            let proxy = root.join("version.dll");
            std::fs::write(&proxy, b"proxy").unwrap();
            for rel in REQUIRED_COMPANIONS {
                let p = root.join(rel);
                std::fs::create_dir_all(p.parent().unwrap()).unwrap();
                std::fs::write(p, b"dll").unwrap();
            }
            proxy
        }

        #[test]
        fn is_xess_cuda_value_matches_name_and_choice_index() {
            assert!(is_xess_cuda_value("xess-cuda"));
            assert!(is_xess_cuda_value(" XeSS-CUDA "));
            assert!(is_xess_cuda_value("5"));
            assert!(!is_xess_cuda_value("xess"));
            assert!(!is_xess_cuda_value("dlss"));
            assert!(!is_xess_cuda_value("4"));
            assert!(!is_xess_cuda_value(""));
        }

        #[test]
        fn resolve_proxy_path_prefers_env_override_and_checks_companions() {
            let unique = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let temp = std::env::temp_dir().join(format!("larp_xefg_test_{unique}"));
            let custom = temp.join("custom");
            let exe = temp.join("exe");
            let default_dir = exe.join(PROXY_DIR);
            std::fs::create_dir_all(&custom).unwrap();
            std::fs::create_dir_all(&default_dir).unwrap();

            let custom_proxy = make_valid_proxy_tree(&custom);
            let _ = make_valid_proxy_tree(&default_dir);

            // Env points to folder.
            assert_eq!(
                resolve_proxy_path_with(Some(&custom.to_string_lossy()), Some(&exe)).unwrap(),
                custom_proxy
            );
            // Env points directly to DLL.
            assert_eq!(
                resolve_proxy_path_with(Some(&custom_proxy.to_string_lossy()), Some(&exe))
                    .unwrap(),
                custom_proxy
            );
            // Default resolves beside exe.
            assert_eq!(
                resolve_proxy_path_with(None, Some(&exe)).unwrap(),
                default_dir.join("version.dll")
            );

            // Missing companion fails cleanly.
            std::fs::remove_file(default_dir.join(REQUIRED_COMPANIONS[3])).unwrap();
            let err = resolve_proxy_path_with(None, Some(&exe)).unwrap_err();
            assert!(err.contains("xefg_kernels.dll"), "{err}");

            let _ = std::fs::remove_dir_all(temp);
        }

        #[test]
        fn evaluate_preconditions_gates_wine_backend_runtime_gpu_and_driver() {
            let proxy = PathBuf::from(r"C:\larp\bin\xess-cuda\version.dll");
            let sl = PathBuf::from(r"C:\larp\bin\streamline");

            assert!(
                evaluate_preconditions(true, false, Ok(sl.clone()), Ok(proxy.clone()), Ok(Some(62140)))
                    .unwrap_err()
                    .contains("Wine")
            );
            assert!(
                evaluate_preconditions(false, true, Ok(sl.clone()), Ok(proxy.clone()), Ok(Some(62140)))
                    .unwrap_err()
                    .contains("LARP_FG_BACKEND")
            );
            assert!(
                evaluate_preconditions(
                    false,
                    false,
                    Err("sl.interposer.dll missing".into()),
                    Ok(proxy.clone()),
                    Ok(Some(62140))
                )
                .unwrap_err()
                .contains("Streamline")
            );
            assert!(
                evaluate_preconditions(false, false, Ok(sl.clone()), Ok(proxy.clone()), Ok(None))
                    .unwrap_err()
                    .contains("NVIDIA GPU")
            );
            assert!(
                evaluate_preconditions(
                    false,
                    false,
                    Ok(sl.clone()),
                    Ok(proxy.clone()),
                    Ok(Some(57283))
                )
                .unwrap_err()
                .contains("R580+")
            );
            assert_eq!(
                evaluate_preconditions(false, false, Ok(sl.clone()), Ok(proxy.clone()), Ok(Some(58000)))
                    .unwrap(),
                proxy
            );
            assert_eq!(
                evaluate_preconditions(false, false, Ok(sl), Ok(proxy.clone()), Ok(Some(62140)))
                    .unwrap(),
                proxy
            );
        }
    }
}
