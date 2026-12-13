//! Offline packer. Built only in a disposable workspace by build.py.
use larp_shader::emit;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::PathBuf;

fn main() -> std::io::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let mut input = BufReader::new(File::open(args.next().unwrap())?);
    let dest = PathBuf::from(args.next().unwrap());
    let mut header = [0; 8];
    input.read_exact(&mut header)?;
    assert_eq!(&header, b"VICPSHD1");
    emit::set_host_nvidia(true);
    emit::set_host_native16(true);
    emit::set_view_heap_limit(999_999);
    emit::set_view_title_limit(606_782);
    emit::set_host_max_wave(std::env::var("WAVE").unwrap().parse().unwrap());
    let mut keys = vec![
        (
            "adc5c689b0552cc2e68bbcb196db73b24cfdeed06ecdaa221c975f785c7d5356",
            "475176d6b494ca94057e488d992505e11013c7260374172dc84fcc1293753fb0",
            "b399f475d9e96991fa73e8155d0fa213378322939004a291c7e902640b9c7919",
        ),
        (
            "89a622617919c92a6ae19bdc9f706ab1776b62fd02c769fbc73af0c494059da8",
            "cc2b2e5611c05818c42406e26d5c64c61e99dce711e8ea30a1cb178ae43b8634",
            "80e4d0980ee68cec6eb1639f1bc484a2d21f1dc35e11b07443c46a55c13cbf4d",
        ),
    ];
    while !keys.is_empty() {
        let mut size = [0; 4];
        input.read_exact(&mut size)?;
        let size = u32::from_le_bytes(size) as usize;
        assert!(size > 0 && size <= 64 << 20);
        let mut bytes = vec![0; size];
        input.read_exact(&mut bytes)?;
        let digest = blake3::hash(&bytes).to_hex();
        let Some(index) = keys.iter().position(|k| k.0 == digest.as_str()) else {
            continue;
        };
        let (source, original, linked) = keys.swap_remove(index);
        let mut baseline = emit::translate(&bytes).expect("baseline");
        emit::LINK.with(|flag| flag.set(true));
        let mut trial = emit::translate(&bytes).expect("linked");
        emit::LINK.with(|flag| flag.set(false));
        let old = std::mem::take(&mut baseline.dxil);
        let new = std::mem::take(&mut trial.dxil);
        assert_eq!(baseline, trial, "resource plan changed");
        assert_eq!(blake3::hash(&old).to_hex().as_str(), original);
        assert_eq!(blake3::hash(&new).to_hex().as_str(), linked);
        std::fs::write(dest.join(format!("{}.dxil", &source[..16])), new)?;
    }
    Ok(())
}
