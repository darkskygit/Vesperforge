//! Standalone Real-ESRGAN / Real-CUGAN super-resolution (see `--help`).

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(error) = vesperforge::upscale::cli::run(&args) {
        eprintln!("vesperforge-upscale: {error}");
        std::process::exit(1);
    }
}
