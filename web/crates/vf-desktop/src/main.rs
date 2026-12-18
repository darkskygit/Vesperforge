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
    if args.first().map(String::as_str) == Some("--version") {
        println!("vf-desktop {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    #[cfg(feature = "visual-fixture")]
    if args.first().map(String::as_str) == Some("--capture-demos") {
        let rest = args.get(1..).unwrap_or(&[]);
        return match vf_desktop::headless::run_capture_demos(rest) {
            Ok(count) => {
                println!("captured {count} pngs");
                ExitCode::SUCCESS
            }
            Err(err) => {
                eprintln!("vf-desktop: {err}");
                ExitCode::FAILURE
            }
        };
    }
    ExitCode::SUCCESS
}

#[cfg(not(target_os = "macos"))]
fn main() -> ExitCode {
    eprintln!("vf-desktop requires macOS on Apple silicon");
    ExitCode::from(2)
}
