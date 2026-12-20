use std::{env, fs, process::ExitCode};
use tegra_dla::{MAX_FILE, Module};
fn main() -> ExitCode {
    let files: Vec<_> = env::args_os().skip(1).collect();
    if files.is_empty() {
        eprintln!("usage: inspect FILE.dla ...");
        return ExitCode::FAILURE;
    }
    let mut status = ExitCode::SUCCESS;
    for file in files {
        let Ok(data) = fs::metadata(&file).and_then(|m| {
            if m.len() > MAX_FILE as u64 {
                return Err(std::io::Error::other("file too large"));
            }
            fs::read(&file)
        }) else {
            eprintln!("{file:?} unreadable or too large");
            status = ExitCode::FAILURE;
            continue;
        };
        match Module::parse(&data) {
            Err(err) => {
                eprintln!("{file:?} {err:?}");
                status = ExitCode::FAILURE;
            }
            Ok(m) => {
                let digest: String = m.fingerprint().iter().map(|x| format!("{x:02x}")).collect();
                println!(
                    "{file:?} {digest} {:?} -> {:?} {} addresses",
                    m.input,
                    m.output,
                    m.segments.len()
                );
            }
        }
    }
    status
}
