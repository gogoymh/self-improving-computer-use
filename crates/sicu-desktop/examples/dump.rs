fn main() -> anyhow::Result<()> {
    use sicu_core::gui::Driver;
    let app = std::env::args().nth(1).unwrap();
    let mut d = sicu_desktop::Desktop::new()?;
    let t = std::time::Duration::MAX;
    d.target(&app, t)?;
    let obs = d.observe(t).ok();
    println!(
        "{}",
        serde_json::json!({"observation": obs, "menus": d.menus().unwrap_or_default()})
    );
    Ok(())
}
