//! Muon against values worked out outside this code base's tensor math: hand examples, a Jacobi SVD
//! in F64, and the AdamW update written out as it was before Muon existed.

use candle_core::{DType, Device, Tensor, Var};
use sicu_core::prompt::DecisionQuestion;
use sicu_engine::model::muon::{orthogonalize, update_scale};
use sicu_engine::{
    AdamWConfig, DecisionEngine, DeviceChoice, EngineOptions, ImageProfile, LoraConfig, LoraModel,
    MuonConfig, Optimizer, OptimizerConfig, OptimizerKind, TrainInput,
};

const EPS: f64 = 1e-8;

struct Rng(u64);

impl Rng {
    /// About normal: the sum of 12 uniforms in `[-0.5, 0.5]`.
    fn normal(&mut self) -> f64 {
        (0..12)
            .map(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .sum()
    }
    fn matrix(&mut self, rows: usize, cols: usize) -> Vec<f64> {
        (0..rows * cols).map(|_| self.normal()).collect()
    }
}

fn tensor(values: &[f64], shape: (usize, usize), dev: &Device) -> Tensor {
    let v: Vec<f32> = values.iter().map(|&x| x as f32).collect();
    Tensor::from_vec(v, shape, dev).unwrap()
}

fn vec_of(t: &Tensor) -> Vec<f32> {
    t.to_device(&Device::Cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1()
        .unwrap()
}

fn bits(t: &Tensor) -> Vec<u32> {
    vec_of(t).iter().map(|v| v.to_bits()).collect()
}

fn rms(v: &[f32]) -> f64 {
    (v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
}

fn assert_close(got: &[f32], want: &[f64], tol: f64) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (f64::from(*g) - w).abs() <= tol,
            "[{i}]: {g} vs {w} (tolerance {tol})"
        );
    }
}

/// One-sided Jacobi SVD in F64 of a `rows x cols` matrix with `rows <= cols`: rows are rotated until
/// they are orthogonal. Returns `(U, S, V^T)`, `U` and `V^T` row-major with `rows` components.
fn svd(m: &[f64], rows: usize, cols: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    assert!(rows <= cols);
    let mut a = m.to_vec();
    let mut ut = vec![0.0; rows * rows];
    for i in 0..rows {
        ut[i * rows + i] = 1.0;
    }
    let rotate = |x: &mut [f64], n: usize, p: usize, q: usize, c: f64, s: f64| {
        for j in 0..n {
            let (xp, xq) = (x[p * n + j], x[q * n + j]);
            x[p * n + j] = c * xp - s * xq;
            x[q * n + j] = s * xp + c * xq;
        }
    };
    for _ in 0..60 {
        for p in 0..rows {
            for q in p + 1..rows {
                let dot = |i: usize, k: usize| -> f64 {
                    (0..cols).map(|j| a[i * cols + j] * a[k * cols + j]).sum()
                };
                let (pp, qq, pq) = (dot(p, p), dot(q, q), dot(p, q));
                if pq.abs() <= 1e-15 * (pp * qq).sqrt() {
                    continue;
                }
                let z = (qq - pp) / (2.0 * pq);
                let t = z.signum() / (z.abs() + (1.0 + z * z).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                rotate(&mut a, cols, p, q, c, c * t);
                rotate(&mut ut, rows, p, q, c, c * t);
            }
        }
    }
    let s: Vec<f64> = (0..rows)
        .map(|i| {
            (0..cols)
                .map(|j| a[i * cols + j].powi(2))
                .sum::<f64>()
                .sqrt()
        })
        .collect();
    for i in 0..rows {
        for j in 0..cols {
            a[i * cols + j] /= s[i].max(1e-300);
        }
    }
    let mut u = vec![0.0; rows * rows];
    for i in 0..rows {
        for j in 0..rows {
            u[i * rows + j] = ut[j * rows + i];
        }
    }
    (u, s, a)
}

/// The published scalar iteration on one singular value, five times.
fn newton_schulz(mut x: f64) -> f64 {
    for _ in 0..5 {
        x = 3.4445 * x - 4.7750 * x.powi(3) + 2.0315 * x.powi(5);
    }
    x
}

fn transpose(m: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..cols * rows)
        .map(|k| m[(k % rows) * cols + k / rows])
        .collect()
}

fn devices() -> Vec<Device> {
    #[allow(unused_mut)]
    let mut out = vec![Device::Cpu];
    #[cfg(all(feature = "metal", target_os = "macos"))]
    out.push(Device::new_metal(0).expect("a metal device"));
    out
}

/// `[3, 4]` has the one singular value 5, normalized to 1, and the iteration takes 1 to 0.6964364
/// (worked out with 40 decimal digits). `diag(3, 4)` has 0.6 and 0.8 after normalizing.
#[test]
fn muon_orthogonalizes_small_matrices_to_hand_computed_values() {
    for dev in devices() {
        let row = [3.0, 4.0];
        let want = [0.4178618, 0.5571491];
        for shape in [(1, 2), (2, 1)] {
            let o = orthogonalize(&tensor(&row, shape, &dev), 5, EPS).unwrap();
            assert_eq!(o.dims2().unwrap(), shape);
            assert_close(&vec_of(&o), &want, 2e-6);
        }
        let o = orthogonalize(&tensor(&[3.0, 0.0, 0.0, 4.0], (2, 2), &dev), 5, EPS).unwrap();
        assert_close(&vec_of(&o), &[0.7228762, 0.0, 0.0, 1.1192039], 1e-5);
        // One iteration: 3.4445 - 4.7750 + 2.0315 = 0.7010.
        let o = orthogonalize(&tensor(&row, (1, 2), &dev), 1, EPS).unwrap();
        assert_close(&vec_of(&o), &[0.6 * 0.7010, 0.8 * 0.7010], 2e-6);
    }
}

/// Two whole steps on `W = [1, 1]` with lr 0.1, weight decay 0.5 and the gradients `[0.6, 0.8]` and
/// `[0, 1]`: a row has one direction, so each step is `W * 0.95 - 0.1 * 0.2 * sqrt(2) * 0.6964364`
/// times the unit vector of the (Nesterov) momentum.
#[test]
fn muon_step_matches_hand_computed_momentum_weight_decay_and_scale() {
    for dev in devices() {
        for (nesterov, want) in [
            (true, [[0.9381810, 0.9342414], [0.8873596, 0.8682236]]),
            (false, [[0.9381810, 0.9342414], [0.8852029, 0.8687895]]),
        ] {
            let w = Var::from_tensor(&tensor(&[1.0, 1.0], (1, 2), &dev)).unwrap();
            let mut opt = Optimizer::new(OptimizerKind::Muon, &[&w]).unwrap();
            let cfg = OptimizerConfig::Muon(MuonConfig {
                lr: 0.1,
                weight_decay: 0.5,
                nesterov,
                ..MuonConfig::default()
            });
            for (g, want) in [[0.6, 0.8], [0.0, 1.0]].iter().zip(want) {
                let g = tensor(g, (1, 2), &dev);
                let norm = opt.step(&[&w], &[Some(&g)], &cfg).unwrap();
                assert!((norm - 1.0).abs() < 1e-6);
                assert_close(&vec_of(&w), &want, 3e-6);
            }
        }
    }
}

/// `O = U f(S / |M|_F) V^T` with `U`, `S`, `V` from the Jacobi SVD, and its singular values near 1.
#[test]
fn muon_singular_values_are_near_one_and_match_an_independent_svd() {
    for dev in devices() {
        for (rows, cols, seed) in [(16, 96, 3u64), (16, 2048, 4), (4, 16, 5), (16, 16, 6)] {
            let m = Rng(seed).matrix(rows, cols);
            let (u, s, vt) = svd(&m, rows, cols);
            let norm = s.iter().map(|x| x * x).sum::<f64>().sqrt();
            let fs: Vec<f64> = s.iter().map(|x| newton_schulz(x / norm)).collect();
            let mut want = vec![0.0; rows * cols];
            for i in 0..rows {
                for j in 0..cols {
                    want[i * cols + j] = (0..rows)
                        .map(|k| u[i * rows + k] * fs[k] * vt[k * cols + j])
                        .sum();
                }
            }
            // A square random matrix has directions below 1% of its norm, which the small ridge on
            // the Gram matrix moves by a few percent of their size.
            let tol = if rows == cols { 4e-3 } else { 1e-4 };
            let wide = orthogonalize(&tensor(&m, (rows, cols), &dev), 5, EPS).unwrap();
            assert_close(&vec_of(&wide), &want, tol);
            // The tall case is the transpose of the same thing.
            let mt = transpose(&m, rows, cols);
            let tall = orthogonalize(&tensor(&mt, (cols, rows), &dev), 5, EPS).unwrap();
            assert_close(&vec_of(&tall), &transpose(&want, rows, cols), tol);

            let o: Vec<f64> = vec_of(&wide).iter().map(|&x| f64::from(x)).collect();
            let (_, so, _) = svd(&o, rows, cols);
            let (lo, hi) = so
                .iter()
                .fold((f64::MAX, 0f64), |(l, h), &x| (l.min(x), h.max(x)));
            eprintln!("{rows}x{cols} on {dev:?}: singular values {lo:.4}..{hi:.4}");
            let floor = if rows == cols { 0.5 } else { 0.68 };
            assert!(lo > floor && hi < 1.21, "{so:?}");
        }
    }
}

/// Zero, below-eps and rank-deficient gradients under the one rule of the module docs.
#[test]
fn muon_never_turns_zero_tiny_or_missing_directions_into_a_full_update() {
    let (rows, cols) = (16, 256);
    let base = Rng(8).matrix(rows, cols);
    // |O| of an ordinary gradient: 16 directions of size about 1.
    let size = |o: &Tensor| rms(&vec_of(o)) * (cols as f64).sqrt();
    for dev in devices() {
        for shape in [(rows, cols), (cols, rows)] {
            let ortho = |scale: f64| {
                let m: Vec<f64> = base.iter().map(|x| x * scale).collect();
                orthogonalize(&tensor(&m, shape, &dev), 5, EPS).unwrap()
            };
            let zero = ortho(0.0);
            assert!(vec_of(&zero).iter().all(|&v| v == 0.0));
            let full = size(&ortho(1e-3));
            assert!((0.7..1.2).contains(&full), "{full}");
            // Below eps the update shrinks in proportion to the gradient, as g / eps does.
            for scale in [1e-10, 1e-12, 1e-16, 1e-24, 1e-40] {
                let got = size(&ortho(scale));
                assert!(
                    got.is_finite() && got <= 1.2 * scale / EPS,
                    "gradient {scale:e}: update size {got:e}"
                );
            }
            // Far above eps the size does not matter.
            let (a, b) = (vec_of(&ortho(1e-3)), vec_of(&ortho(1.0)));
            assert_close(&a, &b.iter().map(|&x| x as f64).collect::<Vec<_>>(), 1e-4);
        }

        // Rank 3 of 16: three directions near 1 and nothing else, also with many iterations.
        let (l, r) = (Rng(9).matrix(rows, 3), Rng(10).matrix(3, cols));
        let m: Vec<f64> = (0..rows * cols)
            .map(|k| {
                (0..3)
                    .map(|j| l[(k / cols) * 3 + j] * r[j * cols + k % cols])
                    .sum()
            })
            .collect();
        for steps in [5, 10] {
            let o = orthogonalize(&tensor(&m, (rows, cols), &dev), steps, EPS).unwrap();
            let o: Vec<f64> = vec_of(&o).iter().map(|&x| f64::from(x)).collect();
            assert!(o.iter().all(|x| x.is_finite()));
            let (_, mut s, _) = svd(&o, rows, cols);
            s.sort_by(|a, b| b.total_cmp(a));
            assert!(s[2] > 0.65 && s[0] < 1.25, "{steps} steps: {s:?}");
            assert!(s[3] < 1e-3, "{steps} steps: noise became an update: {s:?}");
        }
    }
}

fn engine(dir: &std::path::Path, device: DeviceChoice) -> DecisionEngine {
    let opts = EngineOptions {
        device,
        image_profile: ImageProfile::FastCpu,
        load_vision: true,
    };
    DecisionEngine::load(dir, opts).unwrap()
}

fn lora(engine: &DecisionEngine, kind: OptimizerKind) -> LoraModel<'_> {
    let mut model = LoraModel::new(
        &engine.model,
        LoraConfig {
            rank: 4,
            alpha: 8.0,
            ..LoraConfig::default()
        },
        engine.decision_cfg.attention_mode,
        engine.decision_cfg.temperature,
    )
    .unwrap();
    model.set_optimizer(kind).unwrap();
    model
}

fn examples(engine: &DecisionEngine) -> Vec<(TrainInput, usize)> {
    [
        ("Open the network panel.", 1usize),
        ("Close the window.", 2),
    ]
    .iter()
    .map(|(task, label)| {
        let q = DecisionQuestion {
            state: "Window: Settings.".into(),
            instructions: (*task).into(),
            options: (0..4)
                .map(|i| (format!("e{i}"), format!("Element {i} at [{i}, 2, 3, 4]")))
                .collect(),
        };
        (engine.prepare_train_input(&q, None).unwrap(), *label)
    })
    .collect()
}

fn muon(lr: f64) -> OptimizerConfig {
    OptimizerKind::Muon.config().with_lr(lr)
}

/// One step over both examples; returns the mean loss before it.
fn train_step(
    model: &mut LoraModel<'_>,
    data: &[(TrainInput, usize)],
    opt: &OptimizerConfig,
) -> f64 {
    let mut grads = model.new_grads().unwrap();
    let mut loss = 0.0;
    for (x, l) in data {
        let w = 1.0 / data.len() as f64;
        loss += w * f64::from(model.accumulate(x, &[*l], 4, w, &mut grads).unwrap().loss);
    }
    model.step_with(&mut grads, opt).unwrap();
    assert!(grads.is_empty());
    loss
}

/// `B` starts at zero, so every `A` has a gradient of exactly zero in the first step.
#[test]
fn muon_first_lora_step_leaves_a_alone_and_moves_b_by_the_update_scale() {
    let dir = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(dir.path(), 21).unwrap();
    let engine = engine(dir.path(), DeviceChoice::Cpu);
    let data = examples(&engine);
    let mut model = lora(&engine, OptimizerKind::Muon);
    let a_before: Vec<_> = (0..model.adapter_count())
        .map(|i| bits(model.param(i, false)))
        .collect();
    let lr = 1e-2;
    train_step(&mut model, &data, &muon(lr));
    for (i, before) in a_before.iter().enumerate() {
        assert!(bits(model.param(i, false)) == *before, "A of {i} moved");
        let b = model.param(i, true);
        let (rows, cols) = b.dims2().unwrap();
        let v = vec_of(b);
        assert!(v.iter().all(|x| x.is_finite()));
        // All directions at 1.2 at most: the elements' root mean square is at most 1.2 * 0.2 lr.
        let max = 1.21 * lr * update_scale(rows, cols, 0.2) / (rows.max(cols) as f64).sqrt();
        let got = rms(&v);
        assert!(got > 0.0 && got <= max, "B of {i}: {got} vs {max}");
    }
    // From the second step on A trains too.
    train_step(&mut model, &data, &muon(lr));
    assert!((0..a_before.len()).all(|i| bits(model.param(i, false)) != a_before[i]));
    for i in 0..a_before.len() {
        assert!(vec_of(model.param(i, false)).iter().all(|x| x.is_finite()));
    }
}

#[test]
fn muon_lora_training_lowers_the_loss_with_half_the_optimizer_state() {
    let dir = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(dir.path(), 12).unwrap();
    let engine = engine(dir.path(), DeviceChoice::Cpu);
    let data = examples(&engine);
    let mut model = lora(&engine, OptimizerKind::Muon);
    assert_eq!(model.optimizer_state_bytes(), 4 * model.trainable_params());
    assert_eq!(
        lora(&engine, OptimizerKind::AdamW).optimizer_state_bytes(),
        8 * model.trainable_params()
    );
    let losses: Vec<f64> = (0..12)
        .map(|_| train_step(&mut model, &data, &muon(5e-2)))
        .collect();
    eprintln!("muon losses {losses:?}");
    assert!(losses[11] < 0.8 * losses[0], "{losses:?}");
}

/// The AdamW update as it was written before Muon was added (commit e703657).
struct OldAdamW {
    m: Tensor,
    v: Tensor,
    steps: i32,
}

impl OldAdamW {
    fn new(var: &Var) -> Self {
        Self {
            m: var.as_tensor().zeros_like().unwrap(),
            v: var.as_tensor().zeros_like().unwrap(),
            steps: 0,
        }
    }

    fn step(&mut self, var: &Var, g: &Tensor, clip: f64, opt: &AdamWConfig) {
        let mut update = || -> candle_core::Result<()> {
            self.steps += 1;
            let t = self.steps;
            let (bc1, bc2) = (1.0 - opt.beta1.powi(t), 1.0 - opt.beta2.powi(t));
            let g = (g.detach() * clip)?;
            self.m = ((&self.m * opt.beta1)? + (&g * (1.0 - opt.beta1))?)?;
            self.v = ((&self.v * opt.beta2)? + (g.sqr()? * (1.0 - opt.beta2))?)?;
            let update = ((&self.m / bc1)? / ((&self.v / bc2)?.sqrt()? + opt.eps)?)?;
            let mut next = var.as_tensor().clone();
            if opt.weight_decay > 0.0 {
                next = (&next * (1.0 - opt.lr * opt.weight_decay))?;
            }
            var.set(&(next - (update * opt.lr)?)?)
        };
        update().unwrap();
    }
}

fn global_clip(grads: &[&Tensor], max: f64) -> f64 {
    let sq: f64 = grads
        .iter()
        .map(|g| {
            let s = g.sqr().unwrap().sum_all().unwrap();
            f64::from(s.to_scalar::<f32>().unwrap())
        })
        .sum();
    if sq.sqrt() > max {
        max / sq.sqrt()
    } else {
        1.0
    }
}

/// Adding Muon changed no bit of AdamW training, with and without weight decay.
#[test]
fn adamw_next_to_muon_is_bit_identical_to_the_update_before_it() {
    let dir = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(dir.path(), 12).unwrap();
    #[allow(unused_mut)]
    let mut choices = vec![DeviceChoice::Cpu];
    #[cfg(all(feature = "metal", target_os = "macos"))]
    choices.push(DeviceChoice::Metal);
    for device in choices {
        let engine = engine(dir.path(), device);
        let data = examples(&engine);
        for weight_decay in [0.0, 0.1] {
            // As `LoraModel::new` leaves it: AdamW without being asked for.
            let mut model = LoraModel::new(
                &engine.model,
                LoraConfig::default(),
                engine.decision_cfg.attention_mode,
                engine.decision_cfg.temperature,
            )
            .unwrap();
            let params = |m: &LoraModel<'_>| -> Vec<Var> {
                (0..m.adapter_count())
                    .flat_map(|i| [m.param(i, false).clone(), m.param(i, true).clone()])
                    .collect()
            };
            let vars = params(&model);
            let copies: Vec<Var> = vars
                .iter()
                .map(|v| Var::from_tensor(&v.as_tensor().copy().unwrap()).unwrap())
                .collect();
            let mut old: Vec<OldAdamW> = copies.iter().map(OldAdamW::new).collect();
            for step in 0..4 {
                let opt = AdamWConfig {
                    lr: 1e-2 / (step + 1) as f64,
                    weight_decay,
                    ..AdamWConfig::default()
                };
                let mut grads = model.new_grads().unwrap();
                for (x, l) in &data {
                    model.accumulate(x, &[*l], 4, 0.5, &mut grads).unwrap();
                }
                let gs: Vec<Tensor> = (0..model.adapter_count())
                    .flat_map(|i| [(i, false), (i, true)])
                    .map(|(i, b)| model.grad(&grads, i, b).unwrap().copy().unwrap())
                    .collect();
                let clip = global_clip(&gs.iter().collect::<Vec<_>>(), opt.max_grad_norm);
                for ((var, state), g) in copies.iter().zip(&mut old).zip(&gs) {
                    state.step(var, g, clip, &opt);
                }
                model.step(&mut grads, &opt).unwrap();
            }
            for (i, (now, before)) in vars.iter().zip(&copies).enumerate() {
                assert!(bits(now) == bits(before), "parameter {i} on {device:?}");
            }
        }
    }
}

/// Muon updates matrices; a bias next to one gets exactly the AdamW update.
#[test]
fn muon_updates_a_parameter_that_is_not_a_matrix_with_adamw() {
    let dev = Device::Cpu;
    let mut rng = Rng(31);
    let matrix = Var::from_tensor(&tensor(&rng.matrix(4, 8), (4, 8), &dev)).unwrap();
    let start = tensor(&rng.matrix(1, 8), (1, 8), &dev).squeeze(0).unwrap();
    let bias = Var::from_tensor(&start).unwrap();
    let reference = Var::from_tensor(&start.copy().unwrap()).unwrap();
    let mut old = OldAdamW::new(&reference);
    let mut opt = Optimizer::new(OptimizerKind::Muon, &[&matrix, &bias]).unwrap();
    // One momentum for the matrix, two moments for the bias.
    assert_eq!(opt.state_bytes(), 4 * (32 + 2 * 8));
    let cfg = OptimizerConfig::Muon(MuonConfig {
        lr: 1e-2,
        weight_decay: 0.1,
        ..MuonConfig::default()
    });
    let before = bits(&matrix);
    for _ in 0..3 {
        let gm = tensor(&rng.matrix(4, 8), (4, 8), &dev);
        let gb = tensor(&rng.matrix(1, 8), (1, 8), &dev).squeeze(0).unwrap();
        let clip = global_clip(&[&gm, &gb], 1.0);
        opt.step(&[&matrix, &bias], &[Some(&gm), Some(&gb)], &cfg)
            .unwrap();
        let adamw = AdamWConfig {
            lr: 1e-2,
            weight_decay: 0.1,
            ..AdamWConfig::default()
        };
        old.step(&reference, &gb, clip, &adamw);
    }
    assert!(bits(&bias) == bits(&reference));
    assert!(bits(&matrix) != before);
    // A parameter without a gradient keeps its value.
    let before = bits(&matrix);
    let g = start.ones_like().unwrap();
    opt.step(&[&matrix, &bias], &[None, Some(&g)], &cfg)
        .unwrap();
    assert!(bits(&matrix) == before);
}

#[test]
fn muon_settings_are_checked_and_round_trip_through_the_report() {
    let cfg = OptimizerKind::Muon.config();
    let json = serde_json::to_value(cfg).unwrap();
    assert_eq!(json["name"], "muon");
    assert_eq!(json["momentum"], 0.95);
    assert_eq!(json["nesterov"], true);
    assert_eq!(json["ns_steps"], 5);
    assert_eq!(
        serde_json::from_value::<OptimizerConfig>(json).unwrap(),
        cfg
    );
    assert_eq!(OptimizerConfig::default().kind(), OptimizerKind::AdamW);
    assert!(OptimizerKind::from_str_name("sgd").is_err());

    let w = Var::zeros((2, 2), DType::F32, &Device::Cpu).unwrap();
    let g = Tensor::ones((2, 2), DType::F32, &Device::Cpu).unwrap();
    let mut opt = Optimizer::new(OptimizerKind::Muon, &[&w]).unwrap();
    let mut refuses = |cfg: OptimizerConfig| opt.step(&[&w], &[Some(&g)], &cfg).is_err();
    assert!(refuses(OptimizerKind::AdamW.config()), "state of the other");
    let d = MuonConfig::default();
    assert!(refuses(OptimizerConfig::Muon(MuonConfig {
        momentum: 1.0,
        ..d
    })));
    assert!(refuses(OptimizerConfig::Muon(MuonConfig {
        ns_steps: 0,
        ..d
    })));
}

/// The same LoRA steps on the CPU and on Metal, there on both matmul paths. The backbone runs in
/// BF16 on Metal, so the gradients are taken once, on the CPU, and only the optimizer differs.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[test]
fn muon_steps_agree_between_cpu_and_metal() {
    use sicu_engine::accel::with_path;
    let metal = Device::new_metal(0).unwrap();
    let shapes = [(16, 2048), (6144, 16), (16, 64), (64, 16)];
    let run = |dev: &Device| -> Vec<Vec<f32>> {
        let mut rng = Rng(77);
        let vars: Vec<Var> = shapes
            .iter()
            .map(|&s| Var::from_tensor(&tensor(&rng.matrix(s.0, s.1), s, dev)).unwrap())
            .collect();
        let refs: Vec<&Var> = vars.iter().collect();
        let mut opt = Optimizer::new(OptimizerKind::Muon, &refs).unwrap();
        for _ in 0..5 {
            let grads: Vec<Tensor> = shapes
                .iter()
                .map(|&s| tensor(&rng.matrix(s.0, s.1), s, dev))
                .collect();
            let grads: Vec<Option<&Tensor>> = grads.iter().map(Some).collect();
            opt.step(&refs, &grads, &muon(1e-1)).unwrap();
        }
        vars.iter().map(|v| vec_of(v)).collect()
    };
    let cpu = run(&Device::Cpu);
    for accel in [false, true] {
        let gpu = with_path(accel, || run(&metal));
        let worst = cpu
            .iter()
            .flatten()
            .zip(gpu.iter().flatten())
            .fold(0f32, |w, (a, b)| w.max((a - b).abs()));
        eprintln!("muon cpu vs metal (accelerator {accel}): max difference {worst:e}");
        // Five updates of 0.1 * 0.2 each.
        assert!(worst < 2e-5, "{worst}");
    }
}
