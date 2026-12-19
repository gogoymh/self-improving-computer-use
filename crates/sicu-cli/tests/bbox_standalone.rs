use std::process::Command;

#[test]
fn original_plan_directory_cannot_dispatch_the_decision_model() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let temp = tempfile::tempdir().unwrap();
    std::fs::write(temp.path().join("plan.json"), "{}").unwrap();
    let python="import runpy,sys,unittest.mock as m;sys.path.insert(0,'scripts');sys.argv=['scripts/train_bbox_conditions.py','cache',sys.argv[1]];p=m.patch('subprocess.run');run=p.start();runpy.run_path(sys.argv[0],run_name='__main__');a=run.call_args.args[0];assert a[a.index('--')+1:]==['screen_bbox','experiment-train','cache',sys.argv[2]]";
    let status = Command::new("python3")
        .current_dir(root)
        .args(["-c", python])
        .arg(temp.path())
        .status()
        .unwrap();
    assert!(status.success());
}

#[test]
fn sealed_wcd90_predictions_reproduce_counts_and_pixel_rounding() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = Command::new("python3")
        .current_dir(root)
        .args(["scripts/replay_bbox_baseline.py"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let measured = String::from_utf8(output.stdout).unwrap();
    assert!(measured.contains("B {'screens': 300, 'iou50_at_48': 92,"));
    assert!(measured.contains("C {'screens': 300, 'iou50_at_48': 98, 'float_center_hit_screens': 206, 'rounded_pixel_hit_screens': 207}"));
}
