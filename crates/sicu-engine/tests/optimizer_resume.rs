use candle_core::{Device, Tensor, Var};
use sicu_engine::{Optimizer, OptimizerKind};

#[test]
fn adamw_restores_update_count_and_next_parameter_update() -> anyhow::Result<()> {
    let dev = &Device::Cpu;
    let weight = Var::new(&[1.0f32, -2.0], dev)?;
    let kind = OptimizerKind::AdamW;
    let cfg = kind.config();
    let mut continuous = Optimizer::new(kind, &[&weight])?;
    assert_eq!(continuous.steps(), 0);
    let first = Tensor::new(&[0.75f32, -0.4], dev)?;
    continuous.step(&[&weight], &[Some(&first)], &cfg)?;
    assert_eq!(continuous.steps(), 1);
    let mut state = std::collections::HashMap::new();
    continuous.write_state(&mut state)?;
    let saved = weight.to_vec1::<f32>()?;
    let restored_weight = Var::new(saved.as_slice(), dev)?;
    let mut restored = Optimizer::new(kind, &[&restored_weight])?;
    restored.read_state(&state)?;
    assert_eq!(restored.steps(), 1);
    let next = Tensor::new(&[-0.25f32, 0.1], dev)?;
    continuous.step(&[&weight], &[Some(&next)], &cfg)?;
    restored.step(&[&restored_weight], &[Some(&next)], &cfg)?;
    assert_eq!((continuous.steps(), restored.steps()), (2, 2));
    let expected = weight.to_vec1::<f32>()?;
    assert_ne!(expected, saved);
    assert_eq!(restored_weight.to_vec1::<f32>()?, expected);
    Ok(())
}
