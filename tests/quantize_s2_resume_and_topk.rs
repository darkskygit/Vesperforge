//! `vesperforge quantize --recipe oqe`: calibrated 2/3-bit routed experts on a loadable
//! four-layer checkpoint in the official DeepSeek-V4.1-Flash layout, the top-k choice of
//! 3-bit gate and up layers, the `--verify` report, a run interrupted after a layer commit
//! that resumes to the same bytes, and an in-place run that resumes with other calibration
//! settings.

use std::{fs, path::Path};

use serde_json::{Value, json};
use vesperforge::{
    deepseek41_loader::DeepSeek41Manifest,
    quantize::{self, Options, Point, Stop, Target},
};

#[path = "support/quantize_mini.rs"]
mod mini;
use mini::*;


#[test]
fn quantize_s2_resume_and_topk() {
    let dir = TempDir::new("oqe");
    let source = dir.0.join("src");
    fs::create_dir_all(&source).unwrap();
    official_checkpoint(&source);
    let calib = dir.0.join("calib.jsonl");
    corpus(&calib);
    let cache = dir.0.join("cache");

    // An uninterrupted run.
    let whole = dir.0.join("whole");
    let mut log = Vec::new();
    quantize::run(&options(&source, &whole, &calib, &cache), &mut log).unwrap_or_else(|err| {
        panic!("{err}\n{}", String::from_utf8_lossy(&log))
    });
    let log = String::from_utf8(log).unwrap();
    for include_mtp in [true, false] {
        DeepSeek41Manifest::inspect(&whole, include_mtp).unwrap();
    }
    let index: Value = serde_json::from_slice(&fs::read(whole.join("model.safetensors.index.json")).unwrap()).unwrap();
    let files: std::collections::BTreeSet<&str> =
        index["weight_map"].as_object().unwrap().values().map(|file| file.as_str().unwrap()).collect();
    let gu3: Vec<_> = files.iter().filter(|file| file.ends_with("-gu3.safetensors")).collect();
    let gu2: Vec<_> = files.iter().filter(|file| file.ends_with("-gu2.safetensors")).collect();
    let base: Vec<_> = files.iter().filter(|file| file.ends_with("-base.safetensors")).collect();
    assert_eq!((gu3.len(), gu2.len(), base.len()), (1, 3, 4), "{files:?}\n{log}");
    let on_disk = weights(&whole);
    assert_eq!(on_disk.keys().filter(|name| name.contains("-gu")).count(), 4, "unused candidates stay: {:?}", on_disk.keys());
    for i in 2..=5 {
        assert!(!whole.join(format!("model-0000{i}-of-00009.safetensors")).exists(), "lossless layer shard {i} stays");
    }
    let config: Value = serde_json::from_slice(&fs::read(whole.join("config.json")).unwrap()).unwrap();
    // model-layer-LL-gu3.safetensors
    let gu3_layer: usize = gu3[0][12..14].parse().unwrap();
    for layer in 0..4 {
        let bits = if layer == gu3_layer { 3 } else { 2 };
        for projection in ["w1", "w3"] {
            let entry = &config["quantization"][format!("language_model.layers.{layer}.ffn.experts.{projection}")];
            assert_eq!(entry, &json!({"group_size": 64, "bits": bits, "mode": "affine"}), "{layer} {projection}");
        }
        let entry = &config["quantization"][format!("language_model.layers.{layer}.ffn.experts.w2")];
        assert_eq!(entry, &json!({"group_size": 64, "bits": 3, "mode": "affine"}));
    }

    let report: Value = serde_json::from_slice(&fs::read(whole.join("quantize_report.json")).unwrap()).unwrap();
    let metrics = &report["metrics"];
    let bucket = metrics["kld_top128_tail_bucket"].as_f64().unwrap();
    let upper = metrics["kld_strict_upper_bound"].as_f64().unwrap();
    let top1 = metrics["top1_agreement"].as_f64().unwrap();
    let top5 = metrics["top5_recall"].as_f64().unwrap();
    assert!(bucket.is_finite() && upper.is_finite() && 0.0 <= bucket && bucket <= upper, "{report}");
    assert!((0.0..=1.0).contains(&top1) && (0.0..=1.0).contains(&top5), "{report}");
    assert_eq!(metrics["rows"], json!(512), "{report}");
    assert_eq!(report["gu3_layers"], json!([gu3_layer]), "{report}");
    let layers = report["layers"].as_array().unwrap();
    assert_eq!(layers.len(), 4);
    let best = layers
        .iter()
        .max_by(|a, b| a["delta"].as_f64().unwrap().total_cmp(&b["delta"].as_f64().unwrap()))
        .unwrap();
    assert_eq!(best["layer"], json!(gu3_layer), "{report}");
    for layer in layers {
        assert!(layer["mse_gu2"].as_f64().unwrap() > 0.0 && layer["mse_gu3"].as_f64().unwrap() > 0.0, "{report}");
    }

    // A run stopped right after layer 1 commits, then resumed.
    let resumed = dir.0.join("resumed");
    let mut stopped = options(&source, &resumed, &calib, &cache);
    stopped.stop = Stop::at(|point| matches!(point, Point::Committed { output } if *output == "model-layer-01-base.safetensors"));
    let error = quantize::run(&stopped, &mut std::io::sink()).unwrap_err();
    assert!(error.contains("stopped at"), "{error}");
    let mut log = Vec::new();
    quantize::run(&options(&source, &resumed, &calib, &cache), &mut log).unwrap();
    let log = String::from_utf8(log).unwrap();
    assert!(!log.contains("[layer 1/4]") && !log.contains("[layer 2/4]") && log.contains("[layer 3/4]"), "{log}");
    let again = weights(&resumed);
    assert_eq!(again.keys().collect::<Vec<_>>(), on_disk.keys().collect::<Vec<_>>());
    for (name, bytes) in &on_disk {
        assert!(again[name] == *bytes, "{name} differs after the resumed run");
    }
}

#[test]
fn in_place_calibration_resumes_with_other_settings() {
    let dir = TempDir::new("in-place");
    let model = dir.0.join("model");
    fs::create_dir_all(&model).unwrap();
    official_checkpoint(&model);
    let calib = dir.0.join("calib.jsonl");
    corpus(&calib);
    let cache = dir.0.join("cache");
    let in_place = |tokens: u64, bpw: f64| {
        let mut options = options(&model, &model, &calib, &cache);
        options.target = Target::InPlace;
        options.calibration.calib_tokens = tokens;
        options.calibration.bpw = bpw;
        options
    };

    // A corpus too short for two windows stops the run before any source shard goes.
    let error = quantize::run(&in_place(300, 3.0), &mut std::io::sink()).unwrap_err();
    assert!(error.contains("at least 512"), "{error}");
    assert!(model.join(shard_name(2)).exists());

    // Stopped after the repack deleted every source shard and the first layer committed.
    let mut stopped = in_place(1024, 3.0);
    stopped.stop = Stop::at(|point| matches!(point, Point::Committed { output } if *output == "model-layer-00-base.safetensors"));
    let error = quantize::run(&stopped, &mut std::io::sink()).unwrap_err();
    assert!(error.contains("stopped at"), "{error}");
    assert!(!model.join(shard_name(2)).exists(), "the in-place repack keeps a source shard");

    // Other calibration settings calibrate again from the lossless repack.
    let mut log = Vec::new();
    quantize::run(&in_place(768, 3.5), &mut log).unwrap_or_else(|err| panic!("{err}\n{}", String::from_utf8_lossy(&log)));
    let log = String::from_utf8(log).unwrap();
    assert!(log.contains("calibrating again") && log.contains("[layer 1/4]"), "{log}");
    for include_mtp in [true, false] {
        DeepSeek41Manifest::inspect(&model, include_mtp).unwrap();
    }
    let index: Value = serde_json::from_slice(&fs::read(model.join("model.safetensors.index.json")).unwrap()).unwrap();
    let files: std::collections::BTreeSet<&str> =
        index["weight_map"].as_object().unwrap().values().map(|file| file.as_str().unwrap()).collect();
    assert_eq!(files.iter().filter(|file| file.ends_with("-gu3.safetensors")).count(), 4, "{files:?}");
    assert_eq!(files.iter().filter(|file| file.ends_with("-gu2.safetensors")).count(), 0, "{files:?}");
    let report: Value = serde_json::from_slice(&fs::read(model.join("quantize_report.json")).unwrap()).unwrap();
    assert_eq!((report["windows"].as_u64(), report["window_tokens"].as_u64()), (Some(3), Some(256)), "{report}");
    assert_eq!(report["gu3_layers"], json!([0, 1, 2, 3]), "{report}");
    let metrics = &report["metrics"];
    let bucket = metrics["kld_top128_tail_bucket"].as_f64().unwrap();
    assert!(0.0 <= bucket && bucket <= metrics["kld_strict_upper_bound"].as_f64().unwrap(), "{report}");
    assert!(!dir.0.join("model.vf-quantize.work").exists());
}

/// Calibration files in the index and the report beside it.
fn calibrated_files(root: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with("model-layer-") || name.starts_with("rest-") || name == "quantize_report.json")
        .collect();
    names.sort();
    names
}

fn stop_at(mut options: Options, stage: &'static str) -> Options {
    options.stop = Stop::at(move |point| matches!(point, Point::Calibration { stage: at } if *at == stage));
    options
}

#[test]
fn calibration_stages_decide_what_a_rerun_may_change() {
    let dir = TempDir::new("stages");
    let source = dir.0.join("src");
    fs::create_dir_all(&source).unwrap();
    official_checkpoint(&source);
    let calib = dir.0.join("calib.jsonl");
    corpus(&calib);
    let cache = dir.0.join("cache");
    let work = |out: &Path| out.with_file_name(format!("{}.vf-quantize.work", out.file_name().unwrap().to_string_lossy()));
    let staged = |out: &Path| work(out).join("out");
    let stopped = |options: Options, stage| {
        let error = quantize::run(&stop_at(options, stage), &mut std::io::sink()).unwrap_err();
        assert!(error.contains("stopped at"), "{error}");
    };

    // Stopped with the report written and the lossless layers intact: other settings
    // calibrate again.
    let out = dir.0.join("recalibrated");
    stopped(options(&source, &out, &calib, &cache), "reported");
    assert!(staged(&out).join("quantize_report.json").exists());
    let mut other = options(&source, &out, &calib, &cache);
    other.calibration.bpw = 3.5;
    let mut log = Vec::new();
    quantize::run(&other, &mut log).unwrap();
    let log = String::from_utf8(log).unwrap();
    assert!(log.contains("calibrating again"), "{log}");
    let report: Value = serde_json::from_slice(&fs::read(out.join("quantize_report.json")).unwrap()).unwrap();
    assert_eq!(report["gu3_layers"], json!([0, 1, 2, 3]), "{report}");
    DeepSeek41Manifest::inspect(&out, true).unwrap();

    // The same stop, then the lossless recipe: no calibration file and no report stays.
    let out = dir.0.join("lossless");
    stopped(options(&source, &out, &calib, &cache), "reported");
    let mut lossless = options(&source, &out, &calib, &cache);
    lossless.calibration = quantize::Calibration::default();
    let mut log = Vec::new();
    quantize::run(&lossless, &mut log).unwrap();
    let log = String::from_utf8(log).unwrap();
    assert!(log.contains("dropping an unfinished calibration of 4 layers"), "{log}");
    assert_eq!(calibrated_files(&out), Vec::<String>::new());
    for include_mtp in [true, false] {
        DeepSeek41Manifest::inspect(&out, include_mtp).unwrap();
    }
    for i in 2..=5 {
        assert!(out.join(shard_name(i)).exists(), "lossless layer shard {i} is missing");
    }

    // Stopped once the cleaning is recorded: other settings and the lossless recipe are
    // refused, and the same settings finish.
    let out = dir.0.join("cleaning");
    stopped(options(&source, &out, &calib, &cache), "cleaning");
    let mut other = options(&source, &out, &calib, &cache);
    other.calibration.bpw = 3.5;
    let error = quantize::run(&other, &mut std::io::sink()).unwrap_err();
    assert!(error.contains("already deletes the lossless layers"), "{error}");
    let mut lossless = options(&source, &out, &calib, &cache);
    lossless.calibration = quantize::Calibration::default();
    let error = quantize::run(&lossless, &mut std::io::sink()).unwrap_err();
    assert!(error.contains("can only resume with --recipe oqe"), "{error}");
    quantize::run(&options(&source, &out, &calib, &cache), &mut std::io::sink()).unwrap();
    for include_mtp in [true, false] {
        DeepSeek41Manifest::inspect(&out, include_mtp).unwrap();
    }
    assert!(out.join("quantize_report.json").exists());

    // Stopped after the cleaning: the corpus may be gone, the swap still finishes.
    let out = dir.0.join("cleaned");
    let moved = dir.0.join("moved.jsonl");
    stopped(options(&source, &out, &calib, &cache), "cleaned");
    fs::rename(&calib, &moved).unwrap();
    quantize::run(&options(&source, &out, &calib, &cache), &mut std::io::sink()).unwrap();
    fs::rename(&moved, &calib).unwrap();
    for include_mtp in [true, false] {
        DeepSeek41Manifest::inspect(&out, include_mtp).unwrap();
    }
    assert!(!work(&out).exists());
}
