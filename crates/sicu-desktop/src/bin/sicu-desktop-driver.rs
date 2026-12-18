//! The desktop driver as a program: one JSON request per line on stdin, one reply on stdout.
//!
//! `sicu-desktop-driver [--app NAME] [--allow-coordinate-input] [--diagnose]`

use sicu_core::gui::{answer, Driver};
use sicu_desktop::Desktop;
use std::io::{BufRead, Write};
use std::time::Duration;

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();
    let mut driver = Desktop::new()?;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--app" => {
                let name = args
                    .next()
                    .ok_or_else(|| anyhow::anyhow!("--app needs a name"))?;
                driver.target(&name, Duration::MAX)?;
            }
            "--allow-coordinate-input" => driver.enable_coordinate_input()?,
            "--diagnose" => {
                let report = driver.diagnose(Duration::MAX)?;
                println!("{}", serde_json::to_string_pretty(&report)?);
                return Ok(());
            }
            other => anyhow::bail!("unknown argument '{other}'; use --app NAME, --allow-coordinate-input or --diagnose"),
        }
    }
    let mut stdout = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        writeln!(stdout, "{}", answer(&mut driver, &line?))?;
        stdout.flush()?;
    }
    Ok(())
}
