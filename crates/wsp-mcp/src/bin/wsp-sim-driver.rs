//! The simulated GUI as a JSONL subprocess driver: a template for real drivers.

use std::io::{BufRead, Write};
use wsp_mcp::driver::{answer, SimDriver};

fn main() -> std::io::Result<()> {
    let mut driver = SimDriver::default();
    let mut stdout = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        writeln!(stdout, "{}", answer(&mut driver, &line?))?;
        stdout.flush()?;
    }
    Ok(())
}
