//! The Neural Accelerator path (M5, `accel`) against candle's Metal kernels and the CPU.
//!
//! On a GPU without the accelerators (M1 to M4) `accel::status()` is off and the products below
//! run candle's matmul on both sides; the comparisons then hold trivially, and
//! `neural_accel_detected_on_m5` checks that an M5 is not missed.
#![cfg(all(feature = "metal", target_os = "macos"))]

use candle_core::{DType, Device, Tensor, Var, D};
use sicu_engine::accel::{self, Op};
use sicu_engine::gdn::gdn_scan;
use sicu_engine::gdn_chunked::{gdn_chunked, tri_inv};

fn metal() -> Device {
    Device::new_metal(0).expect("a metal device")
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| ((self.next() % 2001) as f32 / 1000.0 - 1.0) * scale)
            .collect()
    }
}

fn max_abs(t: &Tensor) -> f32 {
    t.to_dtype(DType::F32)
        .unwrap()
        .abs()
        .unwrap()
        .flatten_all()
        .unwrap()
        .max(0)
        .unwrap()
        .to_scalar::<f32>()
        .unwrap()
}

fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
    let a = a
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    let b = b
        .to_device(&Device::Cpu)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    max_abs(&(a - b).unwrap())
}

#[test]
fn neural_accel_detected_on_m5() {
    let s = accel::status();
    eprintln!("{} (path {})", s.reason, s.path());
    assert!(s.reason.starts_with("neural accelerators "));
    let chip = std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default();
    if chip.contains("M5") && std::env::var("SICU_NEURAL_ACCEL").as_deref() != Ok("off") {
        assert!(s.on, "an {chip} must use the accelerators: {}", s.reason);
    }
    if std::env::var("SICU_NEURAL_ACCEL").as_deref() == Ok("off") {
        assert!(!s.on && s.reason.contains("SICU_NEURAL_ACCEL=off"));
    }
}

/// Random shapes, aligned and not, every operand layout the kernel takes, broadcast batches:
/// the accelerator against candle's Metal matmul and the CPU, in BF16, F16 and F32.
#[test]
fn neural_accel_matmul_matches_metal_and_cpu() {
    let dev = metal();
    let mut rng = Rng(7);
    let mut shapes: Vec<(usize, usize, usize, usize)> = vec![
        (1, 1, 1, 1),
        (1, 128, 64, 64),
        (1, 37, 70, 45),
        (3, 129, 255, 65),
        (2, 1, 300, 17),
        (1, 300, 16, 6144),
    ];
    for _ in 0..12 {
        shapes.push((
            1 + rng.below(3),
            1 + rng.below(300),
            1 + rng.below(300),
            1 + rng.below(300),
        ));
    }
    for (i, &(batch, m, k, n)) in shapes.iter().enumerate() {
        for dtype in [DType::BF16, DType::F16, DType::F32] {
            let a_cpu = Tensor::from_vec(rng.vec(batch * m * k, 1.0), (batch, m, k), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            let b_cpu = Tensor::from_vec(rng.vec(batch * k * n, 1.0), (batch, k, n), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap();
            // The CPU reference in F32 from the same rounded inputs.
            let want = a_cpu
                .to_dtype(DType::F32)
                .unwrap()
                .matmul(&b_cpu.to_dtype(DType::F32).unwrap())
                .unwrap();
            let scale = max_abs(&want).max(1.0);
            let tol = match dtype {
                DType::F32 => 1e-5,
                DType::F16 => 2e-3,
                _ => 1e-2,
            } * scale;
            let a = a_cpu.to_device(&dev).unwrap();
            // The right operand as stored (k x n) and as a transposed weight (n x k).
            let b_plain = b_cpu.to_device(&dev).unwrap();
            let b_weight = b_cpu
                .transpose(1, 2)
                .unwrap()
                .contiguous()
                .unwrap()
                .to_device(&dev)
                .unwrap()
                .transpose(1, 2)
                .unwrap();
            let a_trans = a_cpu
                .transpose(1, 2)
                .unwrap()
                .contiguous()
                .unwrap()
                .to_device(&dev)
                .unwrap()
                .transpose(1, 2)
                .unwrap();
            for (left, right) in [
                (&a, &b_plain),
                (&a, &b_weight),
                (&a_trans, &b_plain),
                (&a_trans, &b_weight),
            ] {
                let on =
                    accel::with_path(true, || accel::matmul(Op::TextLinear, left, right)).unwrap();
                let off =
                    accel::with_path(false, || accel::matmul(Op::TextLinear, left, right)).unwrap();
                assert_eq!(on.dims(), &[batch, m, n]);
                assert_eq!(on.dtype(), dtype);
                let (d_cpu, d_metal) = (max_diff(&on, &want), max_diff(&on, &off));
                assert!(
                    d_cpu <= tol && d_metal <= 2.0 * tol,
                    "case {i} {dtype:?} [{batch},{m},{k},{n}]: accel vs cpu {d_cpu}, vs metal \
                     {d_metal}, tolerance {tol}"
                );
            }
        }
    }
    // A batch broadcast against one weight, as projections do.
    let x = Tensor::from_vec(rng.vec(2 * 33 * 40, 1.0), (2, 33, 40), &dev).unwrap();
    let w = Tensor::from_vec(rng.vec(40 * 19, 1.0), (40, 19), &dev).unwrap();
    let on = accel::with_path(true, || accel::matmul(Op::TextLinear, &x, &w)).unwrap();
    let want = x
        .to_device(&Device::Cpu)
        .unwrap()
        .broadcast_matmul(&w.to_device(&Device::Cpu).unwrap())
        .unwrap();
    assert!(max_diff(&on, &want) < 1e-4);
}

/// Gradients of both operands through the accelerator's backward pass (the same kernel).
#[test]
fn neural_accel_matmul_gradients_match_cpu() {
    let dev = metal();
    let mut rng = Rng(11);
    for &(batch, m, k, n, broadcast) in &[
        (1, 37, 70, 45, false),
        (2, 65, 33, 129, false),
        (3, 20, 50, 30, true),
    ] {
        let a_data = rng.vec(batch * m * k, 1.0);
        let b_rows = if broadcast { 1 } else { batch };
        let b_data = rng.vec(b_rows * k * n, 1.0);
        let probe = rng.vec(batch * m * n, 1.0);
        let grads = |device: &Device, on: bool| {
            let a = Var::from_vec(a_data.clone(), (batch, m, k), device).unwrap();
            let b = if broadcast {
                Var::from_vec(b_data.clone(), (k, n), device).unwrap()
            } else {
                Var::from_vec(b_data.clone(), (batch, k, n), device).unwrap()
            };
            let p = Tensor::from_vec(probe.clone(), (batch, m, n), device).unwrap();
            let y = accel::with_path(on, || accel::matmul(Op::Lora, a.as_tensor(), b.as_tensor()))
                .unwrap();
            let store = (y * p).unwrap().sum_all().unwrap().backward().unwrap();
            (
                store.get(a.as_tensor()).unwrap().clone(),
                store.get(b.as_tensor()).unwrap().clone(),
            )
        };
        let (ga, gb) = grads(&dev, true);
        let (ra, rb) = grads(&Device::Cpu, false);
        let (da, db) = (max_diff(&ga, &ra), max_diff(&gb, &rb));
        let tol = 1e-4 * max_abs(&rb).max(max_abs(&ra)).max(1.0);
        assert!(
            da < tol && db < tol,
            "[{batch},{m},{k},{n}] dA {da} dB {db} tol {tol}"
        );
    }
}

#[test]
fn neural_accel_linear_matches_candle_linear() {
    let dev = metal();
    let mut rng = Rng(3);
    let w = Tensor::from_vec(rng.vec(96 * 80, 0.2), (96, 80), &dev)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let bias = Tensor::from_vec(rng.vec(96, 0.2), 96, &dev)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let x = Tensor::from_vec(rng.vec(1 * 50 * 80, 1.0), (1, 50, 80), &dev)
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
    let lin = accel::Linear::new(candle_nn::Linear::new(w, Some(bias)), Op::VisionLinear);
    use candle_nn::Module;
    let on = accel::with_path(true, || lin.forward(&x)).unwrap();
    let off = accel::with_path(false, || lin.forward(&x)).unwrap();
    assert_eq!(on.dims(), &[1, 50, 96]);
    let tol = 1e-2 * max_abs(&off).max(1.0);
    assert!(max_diff(&on, &off) <= tol);
}

#[test]
fn neural_accel_tri_inv_inverts_unit_lower_triangles() {
    let dev = metal();
    let mut rng = Rng(5);
    for c in [1usize, 5, 64] {
        let l = Tensor::from_vec(rng.vec(3 * c * c, 0.3), (3, c, c), &Device::Cpu).unwrap();
        let mask: Vec<f32> = (0..c * c)
            .map(|i| f32::from(u8::from(i % c < i / c)))
            .collect();
        let strict = l
            .broadcast_mul(&Tensor::from_vec(mask, (c, c), &Device::Cpu).unwrap())
            .unwrap();
        let eye = Tensor::eye(c, DType::F32, &Device::Cpu).unwrap();
        let m = strict.broadcast_add(&eye).unwrap();
        for device in [Device::Cpu, dev.clone()] {
            let t = tri_inv(&l.to_device(&device).unwrap())
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap();
            let prod = m.matmul(&t).unwrap();
            let err = max_diff(
                &prod,
                &eye.broadcast_as((3, c, c)).unwrap().contiguous().unwrap(),
            );
            assert!(err < 1e-4, "c={c} on {device:?}: |M T - I| = {err}");
        }
    }
}

/// Packed inputs of the training scan, and the same values split for the chunked form.
struct ScanInputs {
    qk: Vec<f32>,
    vab: Vec<f32>,
    n: usize,
    t: usize,
    dk: usize,
    dv: usize,
}

fn scan_inputs(n: usize, t: usize, dk: usize, dv: usize, seed: u64) -> ScanInputs {
    let mut rng = Rng(seed);
    let mut qk = Vec::with_capacity(n * t * 2 * dk);
    let mut vab = Vec::with_capacity(n * t * (dv + 2));
    for _ in 0..n * t {
        let mut unit = |scale: f32| {
            let v = rng.vec(dk, 1.0);
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-3);
            v.into_iter().map(move |x| x / norm * scale)
        };
        let q: Vec<f32> = unit((dk as f32).powf(-0.5)).collect();
        let k: Vec<f32> = unit(1.0).collect();
        qk.extend(q);
        qk.extend(k);
        vab.extend(rng.vec(dv, 1.0));
        vab.push(0.6 + 0.39 * (rng.vec(1, 1.0)[0] + 1.0) / 2.0); // alpha in (0.6, 0.99)
        vab.push((rng.vec(1, 1.0)[0] + 1.0) / 2.0); // beta in (0, 1)
    }
    ScanInputs {
        qk,
        vab,
        n,
        t,
        dk,
        dv,
    }
}

/// `(q, k, v, log_alpha, beta)` vars of `s` on `device`.
fn split(s: &ScanInputs, device: &Device) -> [Var; 5] {
    let qk = Tensor::from_vec(s.qk.clone(), (s.n, s.t, 2 * s.dk), &Device::Cpu).unwrap();
    let vab = Tensor::from_vec(s.vab.clone(), (s.n, s.t, s.dv + 2), &Device::Cpu).unwrap();
    let var =
        |t: Tensor| Var::from_tensor(&t.contiguous().unwrap().to_device(device).unwrap()).unwrap();
    [
        var(qk.narrow(2, 0, s.dk).unwrap()),
        var(qk.narrow(2, s.dk, s.dk).unwrap()),
        var(vab.narrow(2, 0, s.dv).unwrap()),
        var(vab
            .narrow(2, s.dv, 1)
            .unwrap()
            .squeeze(2)
            .unwrap()
            .log()
            .unwrap()),
        var(vab.narrow(2, s.dv + 1, 1).unwrap().squeeze(2).unwrap()),
    ]
}

fn chunked_output(vars: &[Var; 5], chunk: usize, on: bool) -> Tensor {
    accel::with_path(on, || {
        gdn_chunked(
            vars[0].as_tensor(),
            vars[1].as_tensor(),
            vars[2].as_tensor(),
            vars[3].as_tensor(),
            vars[4].as_tensor(),
            chunk,
        )
    })
    .unwrap()
}

/// The chunked form equals the sequential scan (CPU) in its output and in every gradient,
/// on the accelerator and with candle's matmul, for chunk sizes that do and do not divide `T`.
#[test]
fn gdn_backward_chunked_matches_sequential_scan() {
    let dev = metal();
    for &(n, t, dk, dv, chunk, seed) in &[
        (2usize, 37usize, 16usize, 12usize, 8usize, 1u64),
        (3, 64, 32, 32, 64, 2),
        (2, 130, 128, 128, 64, 3),
    ] {
        let s = scan_inputs(n, t, dk, dv, seed);
        let probe: Vec<f32> = Rng(seed + 100).vec(n * t * dv, 1.0);
        // Reference: the sequential scan on the CPU, gradients mapped to the split inputs.
        let qk = Var::from_vec(s.qk.clone(), (n, t, 2 * dk), &Device::Cpu).unwrap();
        let vab = Var::from_vec(s.vab.clone(), (n, t, dv + 2), &Device::Cpu).unwrap();
        let p = Tensor::from_vec(probe.clone(), (n, t, dv), &Device::Cpu).unwrap();
        let want = gdn_scan(qk.as_tensor(), vab.as_tensor(), 16).unwrap();
        let store = (&want * &p).unwrap().sum_all().unwrap().backward().unwrap();
        let gqk = store.get(qk.as_tensor()).unwrap();
        let gvab = store.get(vab.as_tensor()).unwrap();
        let alpha = vab
            .as_tensor()
            .narrow(2, dv, 1)
            .unwrap()
            .squeeze(2)
            .unwrap();
        let want_grads = [
            gqk.narrow(2, 0, dk).unwrap(),
            gqk.narrow(2, dk, dk).unwrap(),
            gvab.narrow(2, 0, dv).unwrap(),
            // d/d(log alpha) = alpha * d/d(alpha)
            (gvab.narrow(2, dv, 1).unwrap().squeeze(2).unwrap() * alpha).unwrap(),
            gvab.narrow(2, dv + 1, 1).unwrap().squeeze(2).unwrap(),
        ];
        for (device, on) in [
            (dev.clone(), true),
            (dev.clone(), false),
            (Device::Cpu, false),
        ] {
            let vars = split(&s, &device);
            let out = chunked_output(&vars, chunk, on);
            let scale = max_abs(&want).max(1.0);
            let d = max_diff(&out, &want);
            assert!(
                d < 1e-4 * scale,
                "[{n},{t},{dk},{dv}] chunk {chunk} {device:?} on={on}: output differs by {d}"
            );
            let p = p.to_device(&device).unwrap();
            let store =
                accel::with_path(on, || (out * &p).unwrap().sum_all().unwrap().backward()).unwrap();
            for (i, (var, want)) in vars.iter().zip(&want_grads).enumerate() {
                let got = store.get(var.as_tensor()).unwrap();
                let tol = 1e-3 * max_abs(want).max(1e-2);
                let d = max_diff(got, want);
                assert!(d < tol, "[{n},{t},{dk},{dv}] chunk {chunk} {device:?} on={on}: gradient {i} differs by {d} (tolerance {tol})");
            }
        }
    }
}

/// Central differences of a scalar of the chunked scan on the accelerator path, in F32.
#[test]
fn gdn_backward_chunked_matches_finite_differences_on_the_accelerator() {
    let dev = metal();
    let (n, t, dk, dv, chunk) = (2, 21, 8, 6, 8);
    let s = scan_inputs(n, t, dk, dv, 9);
    let probe = Tensor::from_vec(Rng(19).vec(n * t * dv, 1.0), (n, t, dv), &dev).unwrap();
    let vars = split(&s, &dev);
    let loss = |vars: &[Var; 5]| -> Tensor {
        (chunked_output(vars, chunk, true) * &probe)
            .unwrap()
            .sum_all()
            .unwrap()
    };
    let store = accel::with_path(true, || loss(&vars).backward()).unwrap();
    let mut rng = Rng(23);
    let eps = 1e-2f32;
    for (vi, var) in vars.iter().enumerate() {
        let grad: Vec<f32> = store
            .get(var.as_tensor())
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        let base: Vec<f32> = var.as_tensor().flatten_all().unwrap().to_vec1().unwrap();
        for _ in 0..6 {
            let i = rng.below(base.len());
            let at = |delta: f32| -> f32 {
                let mut v = base.clone();
                v[i] += delta;
                let t = Tensor::from_vec(v, var.shape(), &dev).unwrap();
                let mut shifted = split(&s, &dev);
                shifted[vi] = Var::from_tensor(&t).unwrap();
                loss(&shifted).to_scalar::<f32>().unwrap()
            };
            let numeric = (at(eps) - at(-eps)) / (2.0 * eps);
            let analytic = grad[i];
            let tol = 2e-2 * numeric.abs().max(analytic.abs()).max(0.05);
            assert!(
                (numeric - analytic).abs() < tol,
                "input {vi} element {i}: numeric {numeric} vs analytic {analytic}"
            );
        }
    }
}

fn d3_nano_dir() -> Option<std::path::PathBuf> {
    let root = std::path::PathBuf::from(std::env::var("HOME").ok()?)
        .join(".cache/huggingface/hub/models--vllm-sr--d3.1-nano/snapshots");
    std::fs::read_dir(root)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .find(|p| p.join("model.safetensors").exists())
}

fn desktop(i: usize) -> image::DynamicImage {
    image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(1280, 800, |x, y| {
        let button = (x / 200) % 2 == 0 && (y / 120) % 3 == 1;
        if button {
            image::Rgb([40, 80 + 10 * i as u8, 200])
        } else {
            image::Rgb([236, 236, 240])
        }
    }))
}

fn desktop_question(task: &str) -> sicu_core::prompt::DecisionQuestion {
    sicu_core::prompt::DecisionQuestion {
        state: "Desktop GUI. Window: Settings.".into(),
        instructions: format!("Click the element to: {task}"),
        options: ["Network", "Close window", "Search", "Save"]
            .iter()
            .enumerate()
            .map(|(j, l)| {
                (
                    format!("e{j}"),
                    format!("{l} button at [{}, 150, {}, 270]", 312 * j, 312 * j + 156),
                )
            })
            .collect(),
    }
}

fn max_prob_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
}

/// d3.1-nano on the accelerator path against the standard Metal path and an F32 CPU reference.
///
/// Two BF16 implementations that sum in different orders round about one product in 7,000
/// differently (see `neural_accel_matmul_matches_metal_and_cpu`), and d3.1-nano amplifies that:
/// the standard Metal path itself is 2e-3 to 3e-2 away from the F32 reference on these
/// questions. So the check is that the accelerator path picks the same option and is no further
/// from the F32 reference than the standard path, with at most 1e-3 to spare on average; with the
/// accelerators off both sides must be identical.
#[test]
fn neural_accel_d3_nano_decisions_match_the_standard_path() {
    use sicu_engine::{DecisionEngine, DeviceChoice, EngineOptions, ImageProfile};
    let Some(dir) = d3_nano_dir() else {
        eprintln!("d3.1-nano is not in the Hugging Face cache; skipping");
        return;
    };
    let load = |device| {
        DecisionEngine::load(
            &dir,
            EngineOptions {
                device,
                image_profile: ImageProfile::FastCpu,
                load_vision: true,
            },
        )
        .unwrap()
    };
    let gpu = load(DeviceChoice::Metal);
    let tasks = [
        "open the network settings",
        "close this window",
        "save the document",
    ];
    let questions: Vec<_> = tasks.iter().map(|t| desktop_question(t)).collect();
    let run = |on: bool, i: usize| {
        accel::with_path(on, || gpu.decide_uncached(&questions[i], Some(&desktop(i)))).unwrap()
    };
    if !accel::status().on {
        for i in 0..tasks.len() {
            let (on, off) = (run(true, i), run(false, i));
            assert_eq!(on.probabilities, off.probabilities, "{}", tasks[i]);
        }
        return;
    }
    let cpu = load(DeviceChoice::Cpu);
    let (mut on_err, mut off_err) = (0f32, 0f32);
    for (i, task) in tasks.iter().enumerate() {
        let reference = cpu
            .decide_uncached(&questions[i], Some(&desktop(i)))
            .unwrap();
        let (on, off) = (run(true, i), run(false, i));
        let (e_on, e_off) = (
            max_prob_diff(&on.probabilities, &reference.probabilities),
            max_prob_diff(&off.probabilities, &reference.probabilities),
        );
        eprintln!(
            "{task}: |accel - f32| {e_on:.2e}, |standard - f32| {e_off:.2e}, |accel - standard| {:.2e}",
            max_prob_diff(&on.probabilities, &off.probabilities)
        );
        assert_eq!(
            on.best_index, off.best_index,
            "{task}: {:?} vs {:?}",
            on.probabilities, off.probabilities
        );
        assert_eq!(on.best_index, reference.best_index, "{task}");
        on_err += e_on / tasks.len() as f32;
        off_err += e_off / tasks.len() as f32;
    }
    eprintln!("mean distance from f32: accel {on_err:.2e}, standard {off_err:.2e}");
    assert!(
        on_err <= off_err + 1e-3,
        "the accelerator path is less accurate: {on_err} vs {off_err} from the F32 reference"
    );
}

/// On a tiny checkpoint, where BF16 rounding cannot pile up, decisions agree within 1e-3.
#[test]
fn neural_accel_tiny_decisions_agree_within_1e_3() {
    use sicu_engine::{DecisionEngine, DeviceChoice, EngineOptions, ImageProfile};
    let dir = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(dir.path(), 5).unwrap();
    let engine = DecisionEngine::load(
        dir.path(),
        EngineOptions {
            device: DeviceChoice::Metal,
            image_profile: ImageProfile::FastCpu,
            load_vision: true,
        },
    )
    .unwrap();
    for i in 0..3 {
        let q = desktop_question(["open the network settings", "close this window", "save"][i]);
        // Text only: the tiny vision tower's head size is below what Metal's fused attention takes.
        let run = |on: bool| accel::with_path(on, || engine.decide_uncached(&q, None)).unwrap();
        let d = max_prob_diff(&run(true).probabilities, &run(false).probabilities);
        assert!(d <= 1e-3, "question {i}: probabilities differ by {d}");
    }
}

/// A multi-layer LoRA step on a tiny checkpoint: loss and gradients on the accelerator path equal
/// the standard path's.
#[test]
fn neural_accel_lora_gradients_match_the_standard_path() {
    use sicu_core::prompt::DecisionQuestion;
    use sicu_engine::{
        DecisionEngine, DeviceChoice, EngineOptions, ImageProfile, LoraConfig, LoraModel,
    };
    let dir = tempfile::tempdir().unwrap();
    sicu_testkit::write_checkpoint(dir.path(), 21).unwrap();
    let engine = DecisionEngine::load(
        dir.path(),
        EngineOptions {
            device: DeviceChoice::Metal,
            image_profile: ImageProfile::FastCpu,
            load_vision: true,
        },
    )
    .unwrap();
    let model = LoraModel::new(
        &engine.model,
        LoraConfig::default(),
        engine.decision_cfg.attention_mode,
        engine.decision_cfg.temperature,
    )
    .unwrap();
    model.randomize_b(0.05, 4).unwrap();
    let q = DecisionQuestion {
        state: "Window: Settings.".into(),
        instructions: "Open the network panel.".into(),
        options: (0..4)
            .map(|i| (format!("e{i}"), format!("Element {i} at [{i}, 2, 3, 4]")))
            .collect(),
    };
    let input = engine.prepare_train_input(&q, None).unwrap();
    let run = |on: bool| {
        accel::with_path(on, || {
            let mut grads = model.new_grads().unwrap();
            let out = model.accumulate(&input, &[1], 4, 1.0, &mut grads).unwrap();
            let g: Vec<Tensor> = (0..model.adapter_count())
                .flat_map(|i| {
                    [
                        model.grad(&grads, i, false).cloned(),
                        model.grad(&grads, i, true).cloned(),
                    ]
                })
                .flatten()
                .collect();
            (out.loss, g)
        })
    };
    let (loss_on, g_on) = run(true);
    let (loss_off, g_off) = run(false);
    assert!(
        (loss_on - loss_off).abs() < 1e-2 * loss_off.abs().max(1.0),
        "loss {loss_on} vs {loss_off}"
    );
    assert_eq!(g_on.len(), g_off.len());
    for (i, (a, b)) in g_on.iter().zip(&g_off).enumerate() {
        let tol = 3e-2 * max_abs(b).max(1e-4);
        let d = max_diff(a, b);
        assert!(d <= tol, "gradient {i}: differs by {d}, tolerance {tol}");
    }
    let _ = D::Minus1;
}

#[test]
#[ignore]
fn neural_accel_suite_print() {
    let dev = metal();
    for c in accel::bench::matmul_suite(&dev, 569, 10).unwrap() {
        eprintln!(
            "{:<26} {:>5} {:?} on {:>8.3} ms {:>6.1} TF | off {:>8.3} ms {:>6.1} TF | x{:.2} diff {:.1e}",
            c.name, c.dtype, c.shape, c.accel_on.median_ms, c.accel_on.tflops, c.accel_off.median_ms,
            c.accel_off.tflops, c.speedup, c.max_rel_diff
        );
    }
}

/// Merging a LoRA delta into a weight gives the same weight on both paths (F32).
#[test]
fn neural_accel_low_rank_merge_matches_the_cpu() {
    let mut rng = Rng(11);
    for (rows, cols, rank) in [(37, 70, 3), (256, 128, 16), (1, 1, 1)] {
        let u = rng.vec(rows * rank, 1.0);
        let v = rng.vec(cols * rank, 1.0);
        let base = rng.vec(rows * cols, 1.0);
        let merge = |on: bool| {
            let mut w = base.clone();
            accel::with_path(on, || {
                accel::add_low_rank(&mut w, &u, &v, (rows, cols, rank), 0.75)
            })
            .unwrap();
            w
        };
        let reference: Vec<f32> = (0..rows * cols)
            .map(|idx| {
                let (i, j) = (idx / cols, idx % cols);
                let dot: f64 = (0..rank)
                    .map(|r| u[i * rank + r] as f64 * v[j * rank + r] as f64)
                    .sum();
                (base[idx] as f64 + 0.75 * dot) as f32
            })
            .collect();
        for on in [true, false] {
            let w = merge(on);
            let d = w
                .iter()
                .zip(&reference)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(
                d < 1e-5,
                "{rows}x{cols} rank {rank}, accel {on}: off by {d}"
            );
        }
    }
}
