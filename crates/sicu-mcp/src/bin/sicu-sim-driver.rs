//! The simulated GUI as a JSONL subprocess driver: a template for real drivers.

use sicu_mcp::driver::{answer, SimDriver};
use std::io::{BufRead, Write};

fn main() -> std::io::Result<()> {
    let mut driver = SimDriver::default();
    let mut stdout = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        writeln!(stdout, "{}", answer(&mut driver, &line?))?;
        stdout.flush()?;
    }
    Ok(())
}
