//! Standalone Real-ESRGAN / Real-CUGAN super-resolution (see `--help`).

fn main() {
    vesperforge::signal::install();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Err(error) = vesperforge::upscale::cli::run(&args) {
        if vesperforge::signal::interrupted() {
            std::process::exit(130);
        }
        eprintln!("vesperforge-upscale: {error}");
        std::process::exit(1);
    }
}
