//! `vesperforge quantize --recipe oqh`: calibrated 2/3-bit routed experts on block Hadamard
//! rotated inputs (`"omlx_oqh"`, blocks of 64 on the four-layer checkpoint), checked by the
//! loader and run through the calibrated forward by `--verify`, resumed to the same bytes,
//! switched from `oqe` mid run, and against `oqe` on outlier input channels.

use std::{collections::BTreeSet, fs, path::Path};

use serde_json::{Value, json};
use vesperforge::{
    deepseek41_loader::DeepSeek41Manifest,
    quantize::{self, Options, Point, Recipe, Stop},
};

#[path = "support/quantize_mini.rs"]
mod mini;
use mini::*;

fn oqh(source: &Path, out: &Path, corpus: &Path, cache: &Path) -> Options {
    let mut options = options(source, out, corpus, cache);
    options.calibration.recipe = Recipe::Oqh;
    options
}

fn run(options: &Options) -> String {
    let mut log = Vec::new();
    quantize::run(options, &mut log).unwrap_or_else(|err| panic!("{err}\n{}", String::from_utf8_lossy(&log)));
    String::from_utf8(log).unwrap()
}

fn report(out: &Path) -> Value {
    serde_json::from_slice(&fs::read(out.join("quantize_report.json")).unwrap()).unwrap()
}

/// Dtype, shape and bytes of the tensor `name` of the checkpoint at `root`.
fn tensor(root: &Path, name: &str) -> (String, Vec<u64>, Vec<u8>) {
    let index: Value = serde_json::from_slice(&fs::read(root.join("model.safetensors.index.json")).unwrap()).unwrap();
    let file = index["weight_map"][name].as_str().unwrap_or_else(|| panic!("{name} is not indexed"));
    let bytes = fs::read(root.join(file)).unwrap();
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&bytes[8..8 + len]).unwrap();
    let entry = &header[name];
    let range: Vec<usize> = entry["data_offsets"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    (
        entry["dtype"].as_str().unwrap().to_owned(),
        entry["shape"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect(),
        bytes[8 + len + range[0]..8 + len + range[1]].to_vec(),
    )
}

/// The routed expert MSE of the 2-bit gate and up candidates, summed over the layers.
fn gate_up_mse(report: &Value) -> f64 {
    report["layers"].as_array().unwrap().iter().map(|layer| layer["mse_gu2"].as_f64().unwrap()).sum()
}

#[test]
fn rotated_calibration_loads_resumes_and_switches() {
    let dir = TempDir::new("oqh");
    let source = dir.0.join("src");
    fs::create_dir_all(&source).unwrap();
    official_checkpoint(&source);
    let calib = dir.0.join("calib.jsonl");
    corpus(&calib);
    let cache = dir.0.join("cache");

    let whole = dir.0.join("whole");
    run(&oqh(&source, &whole, &calib, &cache));
    for include_mtp in [true, false] {
        DeepSeek41Manifest::inspect(&whole, include_mtp).unwrap();
    }
    for layer in 0..4 {
        let signs = |projection: &str| tensor(&whole, &format!("language_model.layers.{layer}.ffn.experts.{projection}.oqh_signs"));
        let (w1, w3, w2) = (signs("w1"), signs("w3"), signs("w2"));
        assert_eq!((w1.0.as_str(), w1.1.as_slice(), w2.1.as_slice()), ("BF16", &[1, 64][..], &[1, 64][..]));
        assert_eq!(w1, w3, "layer {layer}: gate and up signs differ");
        assert_ne!(w1.2, w2.2, "layer {layer}: down reuses the gate signs");
        assert!(w1.2.chunks_exact(2).all(|v| v == [0x80, 0x3f] || v == [0x80, 0xbf]));
    }
    let config: Value = serde_json::from_slice(&fs::read(whole.join("config.json")).unwrap()).unwrap();
    let rotated = config["omlx_oqh"]["tensors"].as_object().unwrap();
    assert_eq!(config["omlx_oqh"]["version"], json!(1));
    assert_eq!(rotated.len(), 12);
    for (prefix, entry) in rotated {
        assert!(prefix.starts_with("language_model.layers.") && prefix.contains(".ffn.experts.w"), "{prefix}");
        assert_eq!((entry["block"].as_u64(), entry["group_size"].as_u64()), (Some(64), Some(64)), "{prefix}");
        let bits = entry["bits"].as_u64().unwrap();
        assert!(if prefix.ends_with("w2") { bits == 3 } else { matches!(bits, 2 | 3) }, "{prefix} {bits}");
        assert!(config["quantization"].get(prefix).is_none(), "{prefix} also has a plain layout");
    }
    // The DSpark stage keeps its unrotated MXFP4 experts.
    assert_eq!(config["quantization"]["language_model.mtp.0.ffn.experts.w1"]["mode"], json!("mxfp4"));
    let index: Value = serde_json::from_slice(&fs::read(whole.join("model.safetensors.index.json")).unwrap()).unwrap();
    let names: BTreeSet<&str> = index["weight_map"].as_object().unwrap().keys().map(String::as_str).collect();
    for layer in 0..4 {
        for projection in ["w1", "w3", "w2"] {
            let stem = format!("language_model.layers.{layer}.ffn.experts.{projection}");
            for suffix in [".weight", ".oqh_scales", ".oqh_biases", ".oqh_signs"] {
                assert!(names.contains(format!("{stem}{suffix}").as_str()), "{stem}{suffix}");
            }
            for suffix in [".scales", ".biases"] {
                assert!(!names.contains(format!("{stem}{suffix}").as_str()), "{stem}{suffix}");
            }
        }
    }
    let rotated_report = report(&whole);
    assert_eq!(rotated_report["recipe"], json!("oqh"));
    let metrics = &rotated_report["metrics"];
    let bucket = metrics["kld_top128_tail_bucket"].as_f64().unwrap();
    let upper = metrics["kld_strict_upper_bound"].as_f64().unwrap();
    assert!(bucket.is_finite() && upper.is_finite() && 0.0 <= bucket && bucket <= upper, "{rotated_report}");
    for key in ["top1_agreement", "top5_recall"] {
        assert!((0.0..=1.0).contains(&metrics[key].as_f64().unwrap()), "{rotated_report}");
    }

    // Stopped after layer 1 commits and resumed: the same bytes.
    let resumed = dir.0.join("resumed");
    let mut stopped = oqh(&source, &resumed, &calib, &cache);
    stopped.stop = Stop::at(|point| matches!(point, Point::Committed { output } if *output == "model-layer-01-base.safetensors"));
    assert!(quantize::run(&stopped, &mut std::io::sink()).unwrap_err().contains("stopped at"));
    let log = run(&oqh(&source, &resumed, &calib, &cache));
    assert!(!log.contains("[layer 2/4]") && log.contains("[layer 3/4]"), "{log}");
    let expected = weights(&whole);
    let again = weights(&resumed);
    assert_eq!(again.keys().collect::<Vec<_>>(), expected.keys().collect::<Vec<_>>());
    for (name, bytes) in &expected {
        assert!(again[name] == *bytes, "{name} differs after the resumed run");
    }
    assert_eq!(fs::read(resumed.join("config.json")).unwrap(), fs::read(whole.join("config.json")).unwrap());

    // An oqe run stopped after layer 1, rerun as oqh, calibrates again and ends rotated, with
    // the same bytes as the rotated run.
    let switched = dir.0.join("switched");
    let mut plain = options(&source, &switched, &calib, &cache);
    plain.stop = Stop::at(|point| matches!(point, Point::Committed { output } if *output == "model-layer-01-base.safetensors"));
    assert!(quantize::run(&plain, &mut std::io::sink()).unwrap_err().contains("stopped at"));
    let log = run(&oqh(&source, &switched, &calib, &cache));
    assert!(log.contains("calibrating again") && log.contains("[layer 1/4]"), "{log}");
    let after = weights(&switched);
    for (name, bytes) in &expected {
        assert!(after[name] == *bytes, "{name} differs after the switch to oqh");
    }
    DeepSeek41Manifest::inspect(&switched, true).unwrap();
}

#[test]
fn rotation_lowers_the_error_on_outlier_channels() {
    let dir = TempDir::new("oqh-loud");
    let source = dir.0.join("src");
    fs::create_dir_all(&source).unwrap();
    official_checkpoint_with(&source, true);
    let calib = dir.0.join("calib.jsonl");
    corpus(&calib);
    let cache = dir.0.join("cache");
    let plain = dir.0.join("oqe");
    run(&options(&source, &plain, &calib, &cache));
    let rotated = dir.0.join("oqh");
    run(&oqh(&source, &rotated, &calib, &cache));
    let (plain, rotated) = (report(&plain), report(&rotated));
    let (e_plain, e_rotated) = (gate_up_mse(&plain), gate_up_mse(&rotated));
    let (k_plain, k_rotated) = (
        plain["metrics"]["kld_top128_tail_bucket"].as_f64().unwrap(),
        rotated["metrics"]["kld_top128_tail_bucket"].as_f64().unwrap(),
    );
    eprintln!("2-bit gate and up MSE: oqe {e_plain:.4e}, oqh {e_rotated:.4e}; KL bucket: oqe {k_plain:.4e}, oqh {k_rotated:.4e}");
    // The loud columns fill half of each rotation block, so the rotation spreads them over
    // the block and roughly halves the error.
    assert!(e_rotated < 0.7 * e_plain, "oqh {e_rotated} against oqe {e_plain}");
    assert!(k_rotated < k_plain, "KL bucket: oqh {k_rotated} against oqe {k_plain}");
}
