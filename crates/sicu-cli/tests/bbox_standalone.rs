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
