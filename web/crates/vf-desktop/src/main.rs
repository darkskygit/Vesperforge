use std::process::ExitCode;

#[cfg(target_os = "macos")]
const INFO_PLIST_BYTES: &[u8; 318] = br#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key>
    <string>dev.vesperforge.desktop</string>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
"#;

#[cfg(target_os = "macos")]
#[used]
#[unsafe(link_section = "__TEXT,__info_plist")]
static INFO_PLIST: [u8; INFO_PLIST_BYTES.len()] = *INFO_PLIST_BYTES;

#[cfg(target_os = "macos")]
fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("--help" | "-h") => {
            println!(
                "Usage: vf-desktop [--connect URL] [--data-dir PATH] [--token-env VAR] [--theme light|dark|system] [--size WxH] [--demo <scene>] [--open-url <vesperforge://...>]\n\
                 \x20      vf-desktop --version\n\
                 \x20      vf-desktop --check-idle-cpu [secs]\n\
                 \x20      vf-desktop --bench-scenes <a,b> [--size WxH] [--dpr N] [--theme light|dark] [--warmup N] [--frames N] [--out FILE]\n\
                 \x20      vf-desktop --capture-demos [--all|--scenes a,b] [--sizes WxH] [--themes light,dark] [--dpr N] --out DIR"
            );
            ExitCode::SUCCESS
        }
        Some("--version") => {
            println!("vf-desktop {}", env!("CARGO_PKG_VERSION"));
            ExitCode::SUCCESS
        }
        Some("--capture-demos") => {
            #[cfg(feature = "visual-fixture")]
            {
                let rest = args.get(1..).unwrap_or(&[]);
                match vf_desktop::headless::run_capture_demos(rest) {
                    Ok(count) => {
                        println!("captured {count} pngs");
                        ExitCode::SUCCESS
                    }
                    Err(err) => {
                        eprintln!("vf-desktop: {err}");
                        ExitCode::FAILURE
                    }
                }
            }
            #[cfg(not(feature = "visual-fixture"))]
            {
                eprintln!("vf-desktop: --capture-demos requires the visual-fixture feature");
                ExitCode::FAILURE
            }
        }
        Some("--bench-scenes") => {
            #[cfg(feature = "visual-fixture")]
            {
                match vf_desktop::bench::run_bench_scenes(&args) {
                    Ok(json) => {
                        println!("{json}");
                        ExitCode::SUCCESS
                    }
                    Err(err) => {
                        eprintln!("vf-desktop: {err}");
                        ExitCode::FAILURE
                    }
                }
            }
            #[cfg(not(feature = "visual-fixture"))]
            {
                eprintln!("vf-desktop: --bench-scenes requires the visual-fixture feature");
                ExitCode::FAILURE
            }
        }
        Some("--check-idle-cpu") => {
            let secs = args
                .get(1)
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(3)
                .clamp(1, 60);
            match vf_desktop::window::run_check_idle_cpu(secs) {
                Ok((json, pass)) => {
                    println!("{json}");
                    if pass {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::FAILURE
                    }
                }
                Err(err) => {
                    eprintln!("vf-desktop: {err}");
                    ExitCode::FAILURE
                }
            }
        }
        _ => match vf_desktop::window::run_window_cli(&args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                eprintln!("vf-desktop: {err}");
                ExitCode::FAILURE
            }
        },
    }
}

#[cfg(not(target_os = "macos"))]
fn main() -> ExitCode {
    eprintln!("vf-desktop requires macOS on Apple silicon");
    ExitCode::from(2)
}
