//! `neeg4speed stream`: live analysis of EEG / PSG data as it arrives.
//!
//! A source (see [`source`]) delivers chunks; the [`engine::Engine`] keeps a ring buffer and, every
//! `step` seconds, analyses the last `window` seconds of every channel. Each window result goes to
//! `windows.jsonl` (and to stdout with `--jsonl -`), into the live dashboard (`--serve`), and at
//! the end into `stream_features.parquet`. The samples themselves are recorded to
//! `recording.vhdr/.eeg/.vmrk` as they arrive, so `neeg4speed run` can process the session later.

pub mod engine;
pub mod lsl;
pub mod server;
pub mod source;

use crate::output::Table;
use crate::raw::ChType;
use anyhow::{bail, Result};
use engine::{Engine, EngineConfig, WindowResult};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub struct StreamConfig {
    pub source: source::Options,
    pub out: PathBuf,
    pub engine: EngineConfig,
    /// keep only these channels (by name, case-insensitive)
    pub pick: Option<Vec<String>>,
    /// NAME=TYPE overrides (eeg, ecg, eog, emg, misc)
    pub types: Vec<(String, ChType)>,
    /// stop after this many seconds of data
    pub duration: Option<f64>,
    /// serve the live dashboard on this address
    pub serve: Option<String>,
    /// also print every window as a JSON line on stdout
    pub jsonl_stdout: bool,
    pub record: bool,
}

/// Samples written to a BrainVision file as they arrive (float32 µV, multiplexed).
struct Recorder {
    w: std::io::BufWriter<std::fs::File>,
}

impl Recorder {
    fn create(vhdr: &Path, names: &[String], sfreq: f64) -> Result<Recorder> {
        let stem = vhdr.file_stem().unwrap().to_string_lossy().to_string();
        let mut h = format!(
            "Brain Vision Data Exchange Header File Version 1.0\n\n[Common Infos]\nCodepage=UTF-8\nDataFile={stem}.eeg\nMarkerFile={stem}.vmrk\nDataFormat=BINARY\nDataOrientation=MULTIPLEXED\nNumberOfChannels={}\nSamplingInterval={}\n\n[Binary Infos]\nBinaryFormat=IEEE_FLOAT_32\n\n[Channel Infos]\n",
            names.len(),
            1e6 / sfreq
        );
        for (i, c) in names.iter().enumerate() {
            h.push_str(&format!("Ch{}={},,1,µV\n", i + 1, c.replace(',', "\\1")));
        }
        std::fs::write(vhdr, h)?;
        std::fs::write(
            vhdr.with_extension("vmrk"),
            format!("Brain Vision Data Exchange Marker File, Version 1.0\n\n[Common Infos]\nCodepage=UTF-8\nDataFile={stem}.eeg\n\n[Marker Infos]\nMk1=New Segment,,1,1,0\n"),
        )?;
        Ok(Recorder { w: std::io::BufWriter::new(std::fs::File::create(vhdr.with_extension("eeg"))?) })
    }
    fn write(&mut self, chunk: &[Vec<f64>]) -> Result<()> {
        let n = chunk.first().map_or(0, |c| c.len());
        for t in 0..n {
            for row in chunk {
                self.w.write_all(&((row[t] * 1e6) as f32).to_le_bytes())?;
            }
        }
        Ok(())
    }
}

/// Long table of every window: one row per (window, channel, feature).
#[derive(Default)]
struct Long {
    t_start: Vec<f64>,
    t_end: Vec<f64>,
    channel: Vec<String>,
    ch_type: Vec<String>,
    feature: Vec<String>,
    value: Vec<f64>,
}

impl Long {
    fn add(&mut self, r: &WindowResult, ch: &str, ty: &str, f: &str, v: f64) {
        self.t_start.push(r.t_start_s);
        self.t_end.push(r.t_end_s);
        self.channel.push(ch.to_string());
        self.ch_type.push(ty.to_string());
        self.feature.push(f.to_string());
        self.value.push(v);
    }
    fn push(&mut self, r: &WindowResult) {
        for c in &r.channels {
            for (f, v) in [("mean_uv", c.mean_uv), ("std_uv", c.std_uv), ("ptp_uv", c.ptp_uv)] {
                self.add(r, &c.name, &c.ch_type, f, v);
            }
            if let Some(b) = &c.bands {
                for (name, abs, rel) in b {
                    self.add(r, &c.name, &c.ch_type, &format!("{name}_abs_uv2"), *abs);
                    self.add(r, &c.name, &c.ch_type, &format!("{name}_rel"), *rel);
                }
            }
            if let Some(e) = &c.eeg {
                for (f, v) in [
                    ("total_power_uv2", e.total_power_uv2),
                    ("spectral_entropy", e.spectral_entropy),
                    ("hjorth_mobility", e.hjorth_mobility),
                    ("hjorth_complexity", e.hjorth_complexity),
                    ("aperiodic_slope", e.aperiodic_slope),
                    ("median_frequency_hz", e.median_frequency_hz),
                    ("theta_beta_ratio", e.theta_beta_ratio),
                    ("line_noise_ratio", e.line_noise_ratio),
                ] {
                    self.add(r, &c.name, &c.ch_type, f, v);
                }
            }
            self.add(r, &c.name, &c.ch_type, "n_flags", c.flags.len() as f64);
        }
        if let Some(h) = &r.heart {
            for (f, v) in [("heart_rate_bpm", h.heart_rate_bpm), ("rmssd_ms", h.rmssd_ms), ("sdnn_ms", h.sdnn_ms), ("beats", h.beats as f64), ("ecg_quality", h.quality)] {
                self.add(r, &h.channel, "ecg", f, v);
            }
        }
        if let Some(s) = &r.stage {
            for (c, p) in &s.proba {
                self.add(r, &s.eeg, "stage", &format!("proba_{c}"), *p);
            }
        }
    }
    fn write(&self, p: &Path) -> Result<()> {
        let mut t = Table::new();
        t.f64("t_start_s", self.t_start.clone())
            .f64("t_end_s", self.t_end.clone())
            .str("channel", self.channel.clone())
            .str("ch_type", self.ch_type.clone())
            .str("feature", self.feature.clone())
            .f64("value", self.value.clone());
        t.write(p)
    }
}

pub fn run(cfg: StreamConfig) -> Result<()> {
    std::fs::create_dir_all(&cfg.out)?;
    let mut src = source::open(&cfg.source)?;
    let info = src.info().clone();
    // channel selection and roles
    let keep: Vec<usize> = match &cfg.pick {
        Some(p) => {
            let low: Vec<String> = p.iter().map(|s| s.trim().to_lowercase()).collect();
            let k: Vec<usize> = (0..info.ch_names.len()).filter(|&i| low.contains(&info.ch_names[i].to_lowercase())).collect();
            if k.is_empty() {
                bail!("--pick matched none of the stream's channels: {}", info.ch_names.join(", "));
            }
            k
        }
        None => (0..info.ch_names.len()).collect(),
    };
    let names: Vec<String> = keep.iter().map(|&i| info.ch_names[i].clone()).collect();
    let types: Vec<ChType> = names
        .iter()
        .map(|n| cfg.types.iter().find(|(k, _)| k.eq_ignore_ascii_case(n)).map(|(_, t)| *t).unwrap_or_else(|| engine::classify(n)))
        .collect();
    let mut ecfg = cfg.engine.clone();
    if ecfg.line_freq.is_none() {
        ecfg.line_freq = Some(50.0);
    }
    let roles: Vec<String> = names.iter().zip(&types).map(|(n, t)| format!("{n}:{}", t.as_str())).collect();
    eprintln!("stream: {} channels at {} Hz [{}]", names.len(), info.sfreq, roles.join(" "));
    std::fs::write(
        cfg.out.join("stream_info.json"),
        serde_json::to_string_pretty(&serde_json::json!({
            "source": cfg.source.spec, "sfreq": info.sfreq, "channels": names, "types": types.iter().map(|t| t.as_str()).collect::<Vec<_>>(),
            "window_s": ecfg.window_s, "step_s": ecfg.step_s, "line_freq": ecfg.line_freq, "staging": ecfg.stage,
            "started": chrono::Local::now().to_rfc3339(),
        }))?,
    )?;

    let mut eng = Engine::new(ecfg.clone(), names.clone(), types.clone(), info.sfreq);
    let mut rec = if cfg.record { Some(Recorder::create(&cfg.out.join("recording.vhdr"), &names, info.sfreq)?) } else { None };
    let mut jsonl = std::io::BufWriter::new(std::fs::File::create(cfg.out.join("windows.jsonl"))?);
    let mut long = Long::default();
    let state = Arc::new(Mutex::new(server::LiveState::new(&names, &types, info.sfreq, &cfg.source.spec)));
    if let Some(addr) = &cfg.serve {
        server::spawn(addr, state.clone())?;
    }
    let stop = Arc::new(AtomicBool::new(false));
    {
        let s = stop.clone();
        let _ = ctrlc::set_handler(move || s.store(true, Ordering::SeqCst));
    }
    let max_samples = cfg.duration.map(|d| (d * info.sfreq) as usize);
    let t0 = std::time::Instant::now();
    let mut n_windows = 0usize;
    let mut compute = 0.0f64;
    while !stop.load(Ordering::SeqCst) {
        let Some(mut chunk) = src.next_chunk()? else { break };
        if chunk.first().map_or(true, |c| c.is_empty()) {
            continue;
        }
        if cfg.pick.is_some() {
            chunk = keep.iter().map(|&i| std::mem::take(&mut chunk[i])).collect();
        }
        if let Some(m) = max_samples {
            let left = m.saturating_sub(eng.n_seen);
            if left == 0 {
                break;
            }
            for c in chunk.iter_mut() {
                c.truncate(left);
            }
        }
        if let Some(r) = rec.as_mut() {
            r.write(&chunk)?;
        }
        let results = eng.push(&chunk);
        let mut st = state.lock().unwrap();
        st.view = eng.view(ecfg.view_s, 600);
        st.seconds = eng.n_seen as f64 / info.sfreq;
        for r in &results {
            let line = serde_json::to_string(r)?;
            writeln!(jsonl, "{line}")?;
            if cfg.jsonl_stdout {
                println!("{line}");
            }
            long.push(r);
            compute += r.compute_ms;
            n_windows += 1;
            if !cfg.jsonl_stdout {
                let hr = r.heart.as_ref().map(|h| format!(" HR {:.0}", h.heart_rate_bpm)).unwrap_or_default();
                let sg = eng.last_stage.as_ref().map(|s| format!(" stage {} ({:.0}%)", s.stage, 100.0 * s.confidence)).unwrap_or_default();
                let al = if r.alerts.is_empty() { String::new() } else { format!("  ! {}", r.alerts.join("; ")) };
                eprintln!("[{:>8.1} s] window {:>4}: {:.1} ms{hr}{sg}{al}", r.t_end_s, r.index, r.compute_ms);
            }
            st.push(r, eng.last_stage.clone());
        }
        drop(st);
        if !results.is_empty() {
            jsonl.flush()?;
        }
    }
    if let Some(mut r) = rec {
        r.w.flush()?;
    }
    jsonl.flush()?;
    if !long.value.is_empty() {
        long.write(&cfg.out.join("stream_features.parquet"))?;
    }
    let secs = eng.n_seen as f64 / info.sfreq;
    let summary = serde_json::json!({
        "seconds_of_data": secs, "windows": n_windows, "wall_seconds": t0.elapsed().as_secs_f64(),
        "mean_compute_ms_per_window": if n_windows > 0 { compute / n_windows as f64 } else { 0.0 },
        "stopped": chrono::Local::now().to_rfc3339(),
    });
    std::fs::write(cfg.out.join("stream_summary.json"), serde_json::to_string_pretty(&summary)?)?;
    eprintln!(
        "stream ended: {:.1} s of data, {} windows, {:.1} ms per window on average. Outputs in {}",
        secs,
        n_windows,
        if n_windows > 0 { compute / n_windows as f64 } else { 0.0 },
        cfg.out.display()
    );
    if let Some(s) = &cfg.serve {
        state.lock().unwrap().ended = true;
        eprintln!("the dashboard at http://{s} stays up; press Ctrl-C to quit");
        while !stop.load(Ordering::SeqCst) {
            std::thread::sleep(std::time::Duration::from_millis(200));
        }
    }
    Ok(())
}
