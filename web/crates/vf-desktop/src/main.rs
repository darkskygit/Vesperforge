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
    if std::env::args().nth(1).as_deref() == Some("--version") {
        println!("vf-desktop {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }
    ExitCode::SUCCESS
}

#[cfg(not(target_os = "macos"))]
fn main() -> ExitCode {
    eprintln!("vf-desktop requires macOS on Apple silicon");
    ExitCode::from(2)
}
