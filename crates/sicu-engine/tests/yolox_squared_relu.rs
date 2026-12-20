use anyhow::{Context, Result};
use candle_core::{Device, Tensor, Var};
use sicu_engine::{
    bbox_train::{DetectorTrainer, Parameters},
    tensor_file::TensorFile,
    yolox::{squared_relu, Activation, YoloxS, PARAMETER_COUNT, SIGNATURE, SIGNATURE_RELU2},
};

fn test_devices() -> Vec<Device> {
    #[allow(unused_mut)]
    let mut devices = vec![Device::Cpu];
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        devices.push(
            Device::new_metal(0).expect("Metal device required when feature `metal` is enabled"),
        );
    }
    devices
}

#[test]
fn fused_squared_relu_forward_and_backward_match_analytical_and_finite_diff_on_cpu_and_metal(
) -> Result<()> {
    let inputs = [-4.0f32, -0.25, -0.0, 0.0, 0.5, 1.5, 3.0];
    let weights = [2.0f32, -1.0, 5.0, -3.0, 4.0, -2.0, 0.5];
    let expected_y = [0.0f32, 0.0, 0.0, 0.0, 0.25, 2.25, 9.0];
    let expected_dx = [0.0f32, 0.0, 0.0, 0.0, 4.0, -6.0, 3.0];

    let shape = (2, 2, 3, 4);
    let n = 2 * 2 * 3 * 4;
    let batch_vals: Vec<f32> = (0..n)
        .map(|i| {
            let v = ((i as i32 * 13) % 29 - 14) as f32 * 0.15;
            if v.abs() < 0.05 {
                0.3
            } else {
                v
            }
        })
        .collect();
    let batch_w: Vec<f32> = (0..n)
        .map(|i| ((i as i32 * 9) % 17 - 8) as f32 * 0.2)
        .collect();

    for dev in test_devices() {
        let x = Var::from_slice(&inputs, inputs.len(), &dev)?;
        let w = Tensor::from_slice(&weights, weights.len(), &dev)?;
        let y = squared_relu(x.as_tensor())?;
        for (got, want) in y.to_vec1::<f32>()?.iter().zip(&expected_y) {
            assert!(
                (got - want).abs() <= 1e-6,
                "fwd mismatch on {dev:?}: {got} vs {want}"
            );
        }
        let grads = (&y * &w)?.sum_all()?.backward()?;
        let dx = grads
            .get(x.as_tensor())
            .context("missing 1D gradient")?
            .to_vec1::<f32>()?;
        for (got, want) in dx.iter().zip(&expected_dx) {
            assert!(
                (got - want).abs() <= 1e-6,
                "bwd mismatch on {dev:?}: {got} vs {want}"
            );
        }

        // Non-contiguous 4D view + central finite difference check.
        let base = Var::from_slice(&batch_vals, (2, 4, 2, 3), &dev)?;
        let view = base.as_tensor().permute((0, 2, 3, 1))?;
        assert!(!view.is_contiguous());
        assert_eq!(view.dims(), &[2, 2, 3, 4]);
        let w4 = Tensor::from_slice(&batch_w, shape, &dev)?;
        let g4 = (squared_relu(&view)? * &w4)?.sum_all()?.backward()?;
        let got_base_grad = g4
            .get(base.as_tensor())
            .context("missing 4D base gradient")?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let eps = 1e-3f64;
        for idx in 0..n {
            let mut plus = batch_vals.clone();
            let mut minus = batch_vals.clone();
            plus[idx] += eps as f32;
            minus[idx] -= eps as f32;
            let lp = (squared_relu(
                &Tensor::from_slice(&plus, (2, 4, 2, 3), &Device::Cpu)?.permute((0, 2, 3, 1))?,
            )? * Tensor::from_slice(&batch_w, shape, &Device::Cpu)?)?
            .sum_all()?
            .to_scalar::<f32>()? as f64;
            let lm = (squared_relu(
                &Tensor::from_slice(&minus, (2, 4, 2, 3), &Device::Cpu)?.permute((0, 2, 3, 1))?,
            )? * Tensor::from_slice(&batch_w, shape, &Device::Cpu)?)?
            .sum_all()?
            .to_scalar::<f32>()? as f64;
            let num = ((lp - lm) / (2.0 * eps)) as f32;
            assert!(
                (got_base_grad[idx] - num).abs() < 2e-3,
                "4D finite-diff mismatch at {idx} on {dev:?}: {} vs {num}",
                got_base_grad[idx]
            );
        }
    }
    Ok(())
}

#[test]
fn yolox_relu2_eight_image_backward_and_checkpoint_version_roundtrip() -> Result<()> {
    let side = 64usize;
    let pixels: Vec<f32> = (0..8 * 3 * side * side)
        .map(|i| ((i * 23 + 11) % 256) as f32)
        .collect();
    let eval_pixels: Vec<f32> = (0..3 * side * side)
        .map(|i| (((i * 17 + 5) % 200) as f32 - 100.0) * 0.01)
        .collect();

    for dev in test_devices() {
        sicu_engine::with_autorelease_pool(|| -> Result<()> {
            let model = YoloxS::seeded(&dev, 42, Activation::default())?;
            assert_eq!(model.activation(), Activation::SquaredRelu);

            let batch = Tensor::from_slice(&pixels, (8, 3, side, side), &dev)?;
            let heads = model.raw(&batch, true)?;
            let loss = Tensor::stack(
                &[
                    heads[0].sqr()?.mean_all()?,
                    heads[1].sqr()?.mean_all()?,
                    heads[2].sqr()?.mean_all()?,
                ],
                0,
            )?
            .mean_all()?;
            let grads = loss.backward()?;

            let mut total = 0usize;
            for v in model.parameters() {
                let g = grads.get(v.as_tensor()).context("missing parameter grad")?;
                let vals = g.flatten_all()?.to_vec1::<f32>()?;
                assert!(vals.iter().all(|x| x.is_finite()));
                total += vals.len();
            }
            assert_eq!(total, PARAMETER_COUNT);

            let dir = tempfile::tempdir()?;
            let relu2_file = dir.path().join("relu2.safetensors");
            model.save(&relu2_file)?;
            assert!(TensorFile::open(&relu2_file)?.contains(SIGNATURE_RELU2));

            let reloaded = YoloxS::load(&relu2_file, &dev)?;
            assert_eq!(reloaded.activation(), Activation::SquaredRelu);
            let probe = Tensor::from_slice(&eval_pixels, (1, 3, side, side), &dev)?;
            for (a, b) in model
                .raw(&probe, false)?
                .iter()
                .zip(&reloaded.raw(&probe, false)?)
            {
                assert_eq!((a - b)?.abs()?.max_all()?.to_scalar::<f32>()?, 0.0);
            }

            let silu_file = dir.path().join("silu.safetensors");
            model.with_activation(Activation::Silu).save(&silu_file)?;
            assert!(TensorFile::open(&silu_file)?.contains(SIGNATURE));
            let DetectorTrainer::YoloxS(legacy) = DetectorTrainer::load(&silu_file, &dev, false)?
            else {
                anyhow::bail!("expected YoloxS trainer");
            };
            assert_eq!(legacy.activation(), Activation::Silu);
            Ok(())
        })?;
    }
    Ok(())
}
