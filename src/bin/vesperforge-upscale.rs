//! Standalone Real-ESRGAN / Real-CUGAN super-resolution (see `--help`).

use std::io;
use std::process::ExitCode;

fn main() -> ExitCode {
    vesperforge::signal::install();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut stdout = io::stdout().lock();
    match vesperforge::upscale::cli::run_to(&args, &mut stdout) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            if error
                .downcast_ref::<io::Error>()
                .is_some_and(|err| err.kind() == io::ErrorKind::BrokenPipe)
            {
                return ExitCode::SUCCESS;
            }
            if vesperforge::signal::interrupted() {
                return ExitCode::from(130);
            }
            eprintln!("vesperforge-upscale: {error}");
            ExitCode::FAILURE
        }
    }
}
