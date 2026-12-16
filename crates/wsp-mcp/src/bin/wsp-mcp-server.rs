//! Standalone MCP server; the same as `wsp-cu-dm mcp_serve`.

use clap::Parser;

#[derive(Parser)]
#[command(
    name = "wsp-mcp-server",
    about = "Local MCP server for computer-use decisions"
)]
struct Cli {
    #[command(flatten)]
    args: wsp_mcp::ServeArgs,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .init();
    wsp_mcp::run_stdio(Cli::parse().args)
}
