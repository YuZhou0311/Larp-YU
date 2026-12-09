//! Compiles D3D12 Memory Allocator and the layer's two C functions over it (`d3d12ma/`), for
//! `src/texheap.rs`, plus the small SM 6.6 DoF-bypass shaders (`dof_shaders/`) embedded by
//! `src/dof.rs`. Only a Windows target has D3D12.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

fn main() {
    println!("cargo:rerun-if-changed=d3d12ma");
    // The directory line covers files added or removed; these name the files
    // compiled below and the header both of them include, so an edit of one
    // reruns the build even where a directory timestamp would not.
    println!("cargo:rerun-if-changed=d3d12ma/D3D12MemAlloc.cpp");
    println!("cargo:rerun-if-changed=d3d12ma/D3D12MemAlloc.h");
    println!("cargo:rerun-if-changed=d3d12ma/shim.cpp");
    println!("cargo:rerun-if-changed=dof_shaders");
    println!("cargo:rerun-if-changed=dof_shaders/zero_tile.cs.hlsl");
    println!("cargo:rerun-if-changed=dof_shaders/cs_composite_pass.cs.hlsl");
    println!("cargo:rerun-if-changed=dof_shaders/ps_composite_pass.ps.hlsl");
    println!("cargo:rerun-if-env-changed=DXC");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include("d3d12ma")
        .file("d3d12ma/D3D12MemAlloc.cpp")
        .file("d3d12ma/shim.cpp")
        .warnings(false)
        .compile("larp_d3d12ma");

    compile_dof_shaders();
}

fn dxc() -> PathBuf {
    if let Some(named) = std::env::var_os("DXC").filter(|d| !d.is_empty()) {
        return named.into();
    }
    #[cfg(windows)]
    {
        let kits = Path::new(r"C:\Program Files (x86)\Windows Kits\10\bin");
        let mut found: Vec<PathBuf> = std::fs::read_dir(kits)
            .into_iter()
            .flatten()
            .flatten()
            .map(|version| version.path().join("x64").join("dxc.exe"))
            .filter(|exe| exe.is_file())
            .collect();
        found.sort();
        if let Some(newest) = found.pop() {
            return newest;
        }
    }
    "dxc".into()
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

fn compile_dof_shaders() {
    let manifest_dir = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    let compiler = dxc();
    if compiler.is_file() {
        println!("cargo:rerun-if-changed={}", compiler.display());
    }
    let compiler_time = compiler.is_file().then(|| modified(&compiler)).flatten();
    let specs = [
        ("zero_tile.cs.hlsl", "cs_6_6", "dof_zero_tile"),
        ("cs_composite_pass.cs.hlsl", "cs_6_6", "dof_cs_composite"),
        ("ps_composite_pass.ps.hlsl", "ps_6_6", "dof_ps_composite"),
    ];
    let heaps = [(1_000_000u32, "1m"), (2_097_152u32, "2m")];
    for (src_name, profile, out_stem) in specs {
        let src = manifest_dir.join("dof_shaders").join(src_name);
        let src_time = modified(&src);
        for (heap_size, tag) in heaps {
            let dst = out_dir.join(format!("{out_stem}.{tag}.dxil"));
            if modified(&dst).is_some_and(|made| {
                Some(made) >= src_time && compiler_time.is_none_or(|c| made >= c)
            }) {
                continue;
            }
            let part = out_dir.join(format!("{out_stem}.{tag}.dxil.part"));
            let run = Command::new(&compiler)
                .args([
                    "-nologo",
                    "-T",
                    profile,
                    "-E",
                    "main",
                    "-HV",
                    "2021",
                    "-O3",
                    "-Qstrip_reflect",
                    "-Qstrip_debug",
                ])
                .arg(format!("-DLARP_VIEW_HEAP_SIZE={heap_size}u"))
                .arg(&src)
                .arg("-Fo")
                .arg(&part)
                .output()
                .unwrap_or_else(|e| {
                    panic!(
                        "dxc ({}) did not start for {}: {e}; name the compiler in DXC",
                        compiler.display(),
                        src.display()
                    )
                });
            assert!(
                run.status.success(),
                "dof shader {} ({tag}) failed:\n{}",
                src.display(),
                String::from_utf8_lossy(&run.stderr)
            );
            std::fs::rename(&part, &dst)
                .unwrap_or_else(|e| panic!("rename {} -> {}: {e}", part.display(), dst.display()));
        }
    }
}
