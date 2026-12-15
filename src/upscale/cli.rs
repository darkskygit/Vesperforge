//! `vesperforge upscale`: standalone super-resolution of image files.
//!
//! ```text
//! vesperforge upscale -w RealESRGAN_x4plus.pth -i in.jpg -o out.png
//! vesperforge upscale --inspect up2x-latest-no-denoise.pth
//! vesperforge upscale --convert pro-conservative-up3x.pth pro3x.safetensors
//! vesperforge upscale --self-test
//! ```

use std::{
    collections::BTreeMap,
    error::Error,
    ffi::{OsStr, OsString},
    fs,
    io::{self, Write},
    path::PathBuf,
    process::ExitCode,
    time::{Duration, Instant},
};

type CliResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

use super::{
    Arch, Precision, RunOptions, Tiling, Upscaler, arch_of, gpu_memory, parse_kind, prepare, pth, reset_peak_memory,
    synthetic_checkpoint,
};
use crate::cli_args::split_long_flag;
use crate::image_job::{EncodeFormat, ImageFrame};
use crate::protocol::UpscaleModelKind;

pub const USAGE: &str = "\
vesperforge upscale: native Apple MLX Real-ESRGAN / Real-CUGAN super-resolution

USAGE:
  vesperforge upscale -w <weights> -i <input> -o <output> [options]
  vesperforge upscale --inspect <weights>
  vesperforge upscale --convert <weights> <out.safetensors>
  vesperforge upscale --self-test [--size N] [--tile N]

WEIGHTS:
  .safetensors, PyTorch ZIP .pth (params_ema/params wrappers) or legacy .pth
  (Real-CUGAN). The architecture is detected from the tensors:
  RealESRGAN_x4plus, RealESRGAN_x2plus, RealESRGAN_x4plus_anime_6B,
  realesr-general-x4v3, Real-CUGAN up2x/up3x/up4x and Pro up2x/up3x.

OPTIONS:
  -w, --weights <path>   checkpoint
  -i, --input <path>     PNG / JPEG / WebP / HEIC / TIFF input
  -o, --output <path>    output; the format follows the extension
  -m, --model <name>     expected product (e.g. realesr-general-x4v3,
                         real_cugan_pro3x); rejects mismatching weights
      --tile <px>        core tile size in input pixels (default 512)
      --whole            one pass over the whole image (no tiling)
      --halo <px>        independent tiles with this halo (approximate below
                         the receptive field; default is exact tiling)
      --fp32             FP32 execution (default FP16)
      --no-clamp         keep values outside [0, 1] before 8-bit encoding
      --format <f>       png | jpeg | webp | tiff (overrides the extension)
      --quality <q>      lossy quality 0..1 (default 0.92)
      --json             print the receipt as one JSON object
  -h, --help             this help
  -V, --version          print version
";

#[derive(Debug, Default)]
struct Args {
    weights: Option<PathBuf>,
    input: Option<PathBuf>,
    output: Option<PathBuf>,
    model: Option<UpscaleModelKind>,
    tile: u32,
    whole: bool,
    halo: Option<u32>,
    fp32: bool,
    no_clamp: bool,
    format: Option<EncodeFormat>,
    quality: f32,
    json: bool,
    inspect: Option<PathBuf>,
    convert: Option<(PathBuf, PathBuf)>,
    self_test: bool,
    size: u32,
    help: bool,
    version: bool,
}

fn parse(argv: &[impl AsRef<OsStr>]) -> CliResult<Args> {
    let mut a = Args { tile: 512, quality: 0.92, size: 96, ..Args::default() };
    let mut it = argv.iter().map(|arg| arg.as_ref().to_os_string());
    while let Some(arg) = it.next() {
        let (flag, mut inline) = split_long_flag(arg)?;
        let has_inline = inline.is_some();
        let no_value = || -> CliResult<()> {
            if has_inline {
                return Err(format!("{flag} does not take a value").into());
            }
            Ok(())
        };
        let mut value = || -> CliResult<OsString> {
            inline
                .take()
                .or_else(|| it.next())
                .ok_or_else(|| format!("{flag} needs a value").into())
        };
        let mut text = || -> CliResult<String> {
            value()?
                .into_string()
                .map_err(|_| format!("{flag} requires UTF-8 text").into())
        };
        match flag.as_str() {
            "-h" | "--help" => {
                no_value()?;
                a.help = true;
            }
            "-V" | "--version" => {
                no_value()?;
                a.version = true;
            }
            "-w" | "--weights" => a.weights = Some(value()?.into()),
            "-i" | "--input" => a.input = Some(value()?.into()),
            "-o" | "--output" => a.output = Some(value()?.into()),
            "-m" | "--model" => {
                let v = text()?;
                a.model = Some(parse_kind(&v).ok_or_else(|| format!("unknown model {v}"))?);
            }
            "--tile" => a.tile = number(&text()?, &flag)?,
            "--size" => a.size = number(&text()?, &flag)?,
            "--halo" => a.halo = Some(number(&text()?, &flag)?),
            "--whole" => {
                no_value()?;
                a.whole = true;
            }
            "--fp32" => {
                no_value()?;
                a.fp32 = true;
            }
            "--no-clamp" => {
                no_value()?;
                a.no_clamp = true;
            }
            "--json" => {
                no_value()?;
                a.json = true;
            }
            "--format" => {
                let v = text()?;
                a.format = Some(
                    EncodeFormat::from_extension(std::path::Path::new(&format!("x.{v}")))
                        .ok_or_else(|| format!("unknown format {v}"))?,
                );
            }
            "--quality" => {
                let v = text()?;
                a.quality = v.parse().map_err(|_| format!("invalid --quality {v}"))?;
            }
            "--inspect" => a.inspect = Some(value()?.into()),
            "--convert" => {
                if has_inline {
                    return Err("--convert requires two paths: --convert <src> <dst>".into());
                }
                let src = value()?;
                let dst = it.next().ok_or_else(|| format!("{flag} needs a value"))?;
                a.convert = Some((src.into(), dst.into()));
            }
            "--self-test" => {
                no_value()?;
                a.self_test = true;
            }
            other => return Err(format!("unknown argument {other} (see --help)").into()),
        }
    }
    if a.tile == 0 {
        return Err("--tile must be positive".into());
    }
    Ok(a)
}

fn number(v: &str, flag: &str) -> Result<u32, String> {
    v.parse().map_err(|_| format!("invalid {flag} {v}"))
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1u64 << 20) as f64
}

/// Peak resident set size of this process in bytes.
pub fn peak_rss() -> usize {
    // SAFETY: getrusage fills a zeroed struct.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) } != 0 {
        return 0;
    }
    // macOS reports bytes.
    usage.ru_maxrss as usize
}

fn options(a: &Args) -> RunOptions {
    let tiling = match (a.whole, a.halo) {
        (true, _) => Tiling::Whole,
        (false, Some(h)) => Tiling::Halo(h),
        (false, None) => Tiling::Exact,
    };
    RunOptions { tiling, tile: a.tile, clamp: !a.no_clamp }
}

pub fn main(args: Vec<OsString>) -> ExitCode {
    crate::signal::install();
    let mut stdout = io::stdout().lock();
    match run_to(&args, &mut stdout) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            if error
                .downcast_ref::<io::Error>()
                .is_some_and(|err| err.kind() == io::ErrorKind::BrokenPipe)
            {
                return ExitCode::SUCCESS;
            }
            if crate::signal::interrupted() {
                return ExitCode::from(130);
            }
            eprintln!("vesperforge upscale: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Runs the CLI with arguments after the program name, writing output to `output`.
pub fn run_to(argv: &[impl AsRef<OsStr>], output_sink: &mut dyn Write) -> CliResult<()> {
    let a = parse(argv)?;
    if a.version {
        writeln!(output_sink, "vesperforge upscale {}", env!("CARGO_PKG_VERSION"))?;
        output_sink.flush()?;
        return Ok(());
    }
    if a.help || argv.is_empty() {
        output_sink.write_all(USAGE.as_bytes())?;
        output_sink.flush()?;
        return Ok(());
    }
    if let Some(path) = &a.inspect {
        return inspect_to(path, output_sink);
    }
    if let Some((src, dst)) = &a.convert {
        return convert_to(src, dst, output_sink);
    }
    if a.self_test {
        return self_test_to(&a, output_sink);
    }
    let weights = a.weights.as_ref().ok_or("missing --weights")?;
    let input = a.input.as_ref().ok_or("missing --input")?;
    let output = a.output.as_ref().ok_or("missing --output")?;
    let precision = if a.fp32 { Precision::Fp32 } else { Precision::Fp16 };

    let t0 = Instant::now();
    let upscaler = Upscaler::load(weights, a.model, precision)?;
    let t_load = t0.elapsed();
    let t1 = Instant::now();
    let frame = ImageFrame::read(input)?;
    let (iw, ih, alpha) = (frame.width(), frame.height(), frame.has_alpha());
    let t_decode = t1.elapsed();
    reset_peak_memory();
    let mut yields = 0u64;
    crate::signal::check()?;
    let t2 = Instant::now();
    let (out, stats) = upscaler.run(frame, &options(&a), &mut || yields += 1)?;
    crate::signal::check()?;
    let t_run = t2.elapsed();
    let (_, gpu_peak, _) = gpu_memory();
    let t3 = Instant::now();
    out.write(output, a.format, a.quality)?;
    let t_encode = t3.elapsed();
    let receipt = serde_json::json!({
        "model": upscaler.arch().family(),
        "kind": upscaler.arch().kind(),
        "arch": format!("{:?}", upscaler.arch()),
        "precision": format!("{precision:?}"),
        "tiling": format!("{:?}", options(&a).tiling),
        "tile": a.tile,
        "input": [iw, ih],
        "alpha": alpha,
        "output": [out.width(), out.height()],
        "tiles": stats.tiles,
        "yields": yields,
        "se_barriers": stats.se_barriers,
        "halo_px": stats.halo,
        "load_ms": ms(t_load),
        "decode_ms": ms(t_decode),
        "upscale_ms": ms(t_run),
        "encode_write_ms": ms(t_encode),
        "gpu_peak_mib": mib(gpu_peak),
        "rss_peak_mib": mib(peak_rss()),
    });
    if a.json {
        writeln!(output_sink, "{receipt}")?;
    } else {
        writeln!(
            output_sink,
            "{} {}x{} -> {}x{} ({:?}, {:?}, tile {}): load {:.1} ms, decode {:.1} ms, upscale {:.1} ms, \
             encode+write {:.1} ms, {} tiles, {} yields, {} SE barriers, GPU peak {:.1} MiB, RSS peak {:.1} MiB",
            upscaler.arch().family(),
            iw,
            ih,
            out.width(),
            out.height(),
            precision,
            options(&a).tiling,
            a.tile,
            ms(t_load),
            ms(t_decode),
            ms(t_run),
            ms(t_encode),
            stats.tiles,
            yields,
            stats.se_barriers,
            mib(gpu_peak),
            mib(peak_rss()),
        )?;
    }
    output_sink.flush()?;
    Ok(())
}

fn inspect_to(path: &std::path::Path, output_sink: &mut dyn Write) -> CliResult<()> {
    let checkpoint = pth::load(path)?;
    let prepared = prepare(&checkpoint, None)?;
    let params: usize = prepared.tensors.iter().map(|t| t.data.len()).sum();
    writeln!(
        output_sink,
        "{}",
        serde_json::json!({
            "container": format!("{:?}", checkpoint.container),
            "wrapper": checkpoint.wrapper,
            "scalars": checkpoint.scalars,
            "metadata": checkpoint.metadata,
            "family": prepared.arch.family(),
            "arch": format!("{:?}", prepared.arch),
            "kind": prepared.arch.kind(),
            "scale": prepared.arch.scale(),
            "exact_halo_px": prepared.arch.exact_halo(),
            "tensors": prepared.tensors.len(),
            "parameters": params,
        })
    )?;
    output_sink.flush()?;
    Ok(())
}

fn convert_to(src: &std::path::Path, dst: &std::path::Path, output_sink: &mut dyn Write) -> CliResult<()> {
    let checkpoint = pth::load(src)?;
    let prepared = prepare(&checkpoint, None)?;
    let mut out = pth::Checkpoint::default();
    for t in &prepared.tensors {
        let data = t.data.iter().flat_map(|v| v.to_le_bytes()).collect();
        out.tensors.insert(t.name.clone(), pth::Tensor { dtype: pth::DType::F32, shape: t.shape.clone(), data });
    }
    let mut meta = BTreeMap::from([("vf.upscale.arch".to_owned(), format!("{:?}", prepared.arch))]);
    if let Arch::Cugan { pro: true, .. } = prepared.arch {
        meta.insert("vf.cugan.pro".into(), "true".into());
    }
    fs::write(dst, pth::write_safetensors(&out, &meta))?;
    writeln!(output_sink, "{} -> {} ({})", src.display(), dst.display(), prepared.arch.family())?;
    output_sink.flush()?;
    Ok(())
}

/// Synthetic weights for every registered topology, written to and read back
/// from all three containers, then tiled vs whole parity on the GPU.
fn self_test_to(a: &Args, output_sink: &mut dyn Write) -> CliResult<()> {
    use UpscaleModelKind as K;
    let size = a.size.max(8);
    let (w, h) = (size + 7, size - 3);
    let pixels: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let (x, y) = ((i % w) as f32, (i / w) as f32);
            let r = 127.5 + 100.0 * (x * 0.21).sin() * (y * 0.13).cos();
            let g = 127.5 + 90.0 * ((x + y) * 0.07).sin();
            let b = ((x as u32 * 37 + y as u32 * 11) % 256) as f32;
            [r as u8, g as u8, b as u8]
        })
        .collect();
    let mut failed = 0;
    for kind in [
        K::RealEsrganX4Plus,
        K::RealEsrganX2Plus,
        K::RealEsrganAnime6B,
        K::RealEsrganGeneralX4V3,
        K::RealCugan2x,
        K::RealCugan3x,
        K::RealCugan4x,
        K::RealCuganPro2x,
        K::RealCuganPro3x,
    ] {
        crate::signal::check()?;
        let arch = arch_of(kind);
        let checkpoint = synthetic_checkpoint(arch, 7, pth::DType::F16);
        let specs = pth::synth::specs_of(&checkpoint);
        let pro = matches!(arch, Arch::Cugan { pro: true, .. });
        let bytes = match arch {
            Arch::Cugan { pro: false, .. } => pth::synth::torch_legacy(&specs, false),
            Arch::Cugan { .. } => pth::synth::torch_zip(&specs, None, pro, true),
            _ => pth::synth::torch_zip(&specs, Some("params_ema"), false, false),
        };
        let upscaler = Upscaler::from_bytes(&bytes, Some(kind), Precision::Fp16)?;
        let frame = || ImageFrame::from_rgb8(w, h, pixels.clone()).map_err(|e| e.to_string());
        let run = |tiling| -> CliResult<_> {
            let options = RunOptions { tiling, tile: a.tile.min(size / 2).max(8), clamp: true };
            let t = Instant::now();
            let (out, stats) = upscaler.run(frame()?, &options, &mut || {})?;
            Ok((out.to_f32()?, stats, t.elapsed()))
        };
        let (whole, _, tw) = run(Tiling::Whole)?;
        let (tiled, stats, tt) = run(Tiling::Exact)?;
        let (psnr, max) = compare(&whole, &tiled);
        let ok = psnr > 115.0 && max <= 1.0 / 255.0;
        failed += usize::from(!ok);
        writeln!(
            output_sink,
            "{:<24} whole {:>7.1} ms | exact tiles {:>3} ({} SE barriers) {:>7.1} ms | PSNR {} dB, max |d| {:.2e} {}",
            format!("{kind:?}"),
            ms(tw),
            stats.tiles,
            stats.se_barriers,
            ms(tt),
            if psnr.is_infinite() { "inf".to_owned() } else { format!("{psnr:.1}") },
            max,
            if ok { "ok" } else { "FAIL" }
        )?;
    }
    output_sink.flush()?;
    if failed > 0 {
        return Err(format!("{failed} topologies failed tiled-vs-whole parity").into());
    }
    Ok(())
}

/// PSNR (peak 1.0) and max absolute difference of two images.
pub fn compare(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len(), "compared images differ in size");
    let mut sse = 0.0f64;
    let mut max = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = f64::from(x) - f64::from(y);
        sse += d * d;
        max = max.max(d.abs());
    }
    let mse = sse / a.len().max(1) as f64;
    (if mse == 0.0 { f64::INFINITY } else { -10.0 * mse.log10() }, max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_version_flags() {
        assert!(parse(&["-V"]).unwrap().version);
        assert!(parse(&["--version"]).unwrap().version);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_non_utf8_flags_and_text_but_accepts_paths() {
        use std::os::unix::ffi::OsStrExt;

        for (arg, message) in [
            (b"--\xff".as_slice(), "Expected a UTF-8 option name"),
            (b"--tile=\xff".as_slice(), "--tile requires UTF-8 text"),
        ] {
            let error = parse(&[OsStr::from_bytes(arg)]).unwrap_err();
            assert_eq!(error.to_string(), message);
        }

        let path = OsStr::from_bytes(b"weights=\xff");
        for argv in [
            vec![OsStr::new("--weights"), path],
            vec![OsStr::from_bytes(b"--weights=weights=\xff")],
        ] {
            assert_eq!(parse(&argv).unwrap().weights.unwrap().as_os_str(), path);
        }
    }

    #[test]
    fn parses_equals_flags_and_handles_broken_pipe() {
        let parsed = parse(&[
            "--weights=/tmp/w.safetensors",
            "--input=/tmp/in.png",
            "--output=/tmp/out.png",
            "--tile=256",
            "--quality=0.85",
            "--json",
        ])
        .unwrap();
        assert_eq!(parsed.weights.as_deref(), Some(std::path::Path::new("/tmp/w.safetensors")));
        assert_eq!(parsed.tile, 256);
        assert!((parsed.quality - 0.85).abs() < 1e-6);
        assert!(parsed.json);

        assert!(parse(&["--json=true"]).is_err());
        assert!(parse(&["--convert=a.pth"]).is_err());

        struct BrokenPipeWriter;
        impl Write for BrokenPipeWriter {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let err = run_to(&["--version"], &mut BrokenPipeWriter).unwrap_err();
        assert!(
            err.downcast_ref::<io::Error>()
                .is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe)
        );
    }
}
