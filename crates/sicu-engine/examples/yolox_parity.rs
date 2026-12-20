use anyhow::{ensure, Context, Result};
use candle_core::Device;
use sicu_engine::yolox::YoloxS;
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let device = if args.get(3).map(String::as_str) == Some("metal") {
        Device::new_metal(0)?
    } else {
        Device::Cpu
    };
    let model = YoloxS::load(
        std::path::Path::new(args.get(1).context("weights")?),
        &device,
    )?;
    let tensors =
        candle_core::safetensors::load(args.get(2).context("reference tensors")?, &device)?;
    for (i, t) in model.raw(&tensors["input"], false)?.into_iter().enumerate() {
        let error = (&t - &tensors[&format!("level{i}")])?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        println!(
            "stride {} {:?}: maximum absolute error {error}",
            8 << i,
            t.dims()
        );
        ensure!(error < 1e-4, "upstream YOLOX-S output differs");
    }
    if args.iter().any(|arg| arg == "--batch") {
        // Different inputs catch accidental broadcasting or mixing of the image axis.
        let frames = (0..8)
            .map(|i| &tensors["input"] + (i as f64) * 0.125)
            .collect::<candle_core::Result<Vec<_>>>()?;
        let input = candle_core::Tensor::cat(&frames, 0)?;
        let all = model.raw(&input, false)?;
        for (i, x) in frames.iter().enumerate() {
            let single = model.raw(x, false)?;
            for (a, b) in all.iter().zip(single) {
                ensure!(a.dim(0)? == 8, "batch axis was lost");
                let err = (a.narrow(0, i, 1)? - b)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                ensure!(err < 1e-4, "batched inference differs at row {i}: {err}");
            }
        }
        let heads = model.raw(&input, true)?;
        let losses = heads
            .iter()
            .map(|head| head.sqr()?.mean_all())
            .collect::<candle_core::Result<Vec<_>>>()?;
        let grads = candle_core::Tensor::stack(&losses, 0)?
            .mean_all()?
            .backward()?;
        use sicu_engine::bbox_train::Parameters;
        for v in model.parameters() {
            let grad = grads
                .get(v.as_tensor())
                .context("missing batched weight gradient")?;
            ensure!(
                grad.abs()?.max_all()?.to_scalar::<f32>()?.is_finite(),
                "invalid batched weight gradient"
            );
        }
        println!("8 synthetic inputs: all three heads agree with separate inference; one backward produced finite gradients");
    }
    Ok(())
}
