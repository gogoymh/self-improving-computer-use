//! Standalone MCP server; the same as `sicu mcp_serve`.

use clap::Parser;

#[derive(Parser)]
#[command(
    name = "sicu-mcp-server",
    about = "Local MCP server for computer-use decisions"
)]
struct Cli {
    #[command(flatten)]
    args: sicu_mcp::ServeArgs,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .init();
    sicu_mcp::run_stdio(Cli::parse().args)
}
