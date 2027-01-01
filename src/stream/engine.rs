//! Rolling-window analysis of a live stream: channel roles, per-window features, heart rate,
//! provisional sleep stage and quality alerts.

use crate::features::bandpower::{epoch_features, BANDS};
use crate::features::hrv::welch_full;
use crate::features::nk::ecg_process;
use crate::raw::{ChType, Raw};
use serde::Serialize;
use std::collections::VecDeque;

/// Role of a channel, from its name (EEG 10-05 labels incl. bipolar `C3-A2` / `EEG Fpz-Cz`, ECG/EKG,
/// EOG/LOC/ROC/E1/E2, EMG/chin/leg, and other PSG signals: respiration, SpO2, position, ...).
pub fn classify(name: &str) -> ChType {
    let l = name.trim().to_lowercase();
    let l = l.strip_prefix("eeg").map(|s| s.trim_start_matches([' ', '_', '-'])).unwrap_or(&l).to_string();
    let first = l.split(['-', ' ', ':', '/']).next().unwrap_or("").to_string();
    let has = |k: &[&str]| k.iter().any(|w| l.contains(w));
    if has(&["ecg", "ekg"]) {
        return ChType::Ecg;
    }
    if has(&["eog", "loc", "roc"]) || first == "e1" || first == "e2" {
        return ChType::Eog;
    }
    if has(&["emg", "chin", "leg", "tib", "ment"]) {
        return ChType::Emg;
    }
    if has(&["resp", "flow", "thor", "abd", "spo2", "sao2", "pleth", "pos", "snore", "pulse", "hr", "temp", "light", "event", "status", "trigger"]) {
        return ChType::Misc;
    }
    let montage = crate::channels::is_montage_name(&first);
    if montage {
        ChType::Eeg
    } else {
        ChType::Misc
    }
}

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub window_s: f64,
    pub step_s: f64,
    pub line_freq: Option<f64>,
    /// provisional sleep staging every 30 s (needs an EEG channel, >= 5 min of data, >= 80 Hz)
    pub stage: bool,
    /// seconds of history kept for staging
    pub history_s: f64,
    /// seconds of raw trace kept for the live view
    pub view_s: f64,
    /// peak-to-peak (µV) above which an EEG window is flagged as artefact
    pub artefact_uv: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct ChannelWindow {
    pub name: String,
    #[serde(rename = "type")]
    pub ch_type: String,
    pub mean_uv: f64,
    pub std_uv: f64,
    pub ptp_uv: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bands: Option<Vec<(String, f64, f64)>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub eeg: Option<EegExtra>,
    pub flags: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct EegExtra {
    pub total_power_uv2: f64,
    pub spectral_entropy: f64,
    pub hjorth_mobility: f64,
    pub hjorth_complexity: f64,
    pub aperiodic_slope: f64,
    pub median_frequency_hz: f64,
    pub theta_beta_ratio: f64,
    pub line_noise_ratio: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Heart {
    pub channel: String,
    pub beats: usize,
    pub heart_rate_bpm: f64,
    pub rmssd_ms: f64,
    pub sdnn_ms: f64,
    pub quality: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct StageOut {
    pub stage: String,
    pub confidence: f64,
    pub proba: Vec<(String, f64)>,
    pub epoch_start_s: f64,
    pub eeg: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct WindowResult {
    pub index: usize,
    pub t_start_s: f64,
    pub t_end_s: f64,
    pub wall_time: String,
    pub compute_ms: f64,
    pub channels: Vec<ChannelWindow>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heart: Option<Heart>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stage: Option<StageOut>,
    pub alerts: Vec<String>,
}

pub struct Engine {
    pub cfg: EngineConfig,
    pub names: Vec<String>,
    pub types: Vec<ChType>,
    pub sfreq: f64,
    buf: Vec<VecDeque<f64>>,
    /// total samples received
    pub n_seen: usize,
    next_end: usize,
    index: usize,
    next_stage_end: usize,
    pub last_stage: Option<StageOut>,
}

fn median_freq(freqs: &[f64], psd: &[f64], lo: f64, hi: f64) -> f64 {
    let idx: Vec<usize> = (0..freqs.len()).filter(|&i| freqs[i] >= lo && freqs[i] <= hi).collect();
    let tot: f64 = idx.iter().map(|&i| psd[i]).sum();
    let mut acc = 0.0;
    for &i in &idx {
        acc += psd[i];
        if acc >= tot / 2.0 {
            return freqs[i];
        }
    }
    f64::NAN
}

fn stats(x: &[f64]) -> (f64, f64, f64) {
    let n = x.len().max(1) as f64;
    let m = x.iter().sum::<f64>() / n;
    let sd = (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n).sqrt();
    let (mn, mx) = x.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
    (m, sd, mx - mn)
}

impl Engine {
    pub fn new(cfg: EngineConfig, names: Vec<String>, types: Vec<ChType>, sfreq: f64) -> Engine {
        let w = (cfg.window_s * sfreq).round() as usize;
        let n = names.len();
        Engine { next_end: w, next_stage_end: (300.0 * sfreq) as usize, cfg, names, types, sfreq, buf: vec![VecDeque::new(); n], n_seen: 0, index: 0, last_stage: None }
    }

    fn keep_len(&self) -> usize {
        let s = if self.cfg.stage { self.cfg.history_s.max(self.cfg.window_s) } else { self.cfg.window_s };
        ((s.max(self.cfg.view_s) + 1.0) * self.sfreq) as usize
    }

    /// Append a chunk (volts) and return the results of every window it completes.
    pub fn push(&mut self, chunk: &[Vec<f64>]) -> Vec<WindowResult> {
        let n = chunk.first().map_or(0, |c| c.len());
        let keep = self.keep_len();
        for (b, c) in self.buf.iter_mut().zip(chunk) {
            b.extend(c.iter().map(|v| v * 1e6));
            while b.len() > keep {
                b.pop_front();
            }
        }
        self.n_seen += n;
        let mut out = vec![];
        while self.n_seen >= self.next_end {
            out.push(self.window(self.next_end));
            self.next_end += ((self.cfg.step_s * self.sfreq).round() as usize).max(1);
        }
        out
    }

    /// The last `n` samples (µV) of channel `c` ending at absolute sample `end`.
    fn tail(&self, c: usize, end: usize, n: usize) -> Vec<f64> {
        let b = &self.buf[c];
        let start_abs = self.n_seen - b.len();
        let e = end - start_abs;
        let s = e.saturating_sub(n);
        b.range(s..e).copied().collect()
    }

    pub fn view(&self, seconds: f64, max_points: usize) -> Vec<Vec<f32>> {
        let n = ((seconds * self.sfreq) as usize).min(self.buf.first().map_or(0, |b| b.len()));
        let step = (n / max_points.max(1)).max(1);
        self.buf.iter().map(|b| b.range(b.len() - n..).step_by(step).map(|v| *v as f32).collect()).collect()
    }

    fn window(&mut self, end: usize) -> WindowResult {
        let t0 = std::time::Instant::now();
        let sf = self.sfreq;
        let w = (self.cfg.window_s * sf).round() as usize;
        let line = self.cfg.line_freq.unwrap_or(50.0);
        use rayon::prelude::*;
        let chans: Vec<ChannelWindow> = (0..self.names.len())
            .into_par_iter()
            .map(|c| {
                let x = self.tail(c, end, w);
                let (m, sd, ptp) = stats(&x);
                let t = self.types[c];
                let mut flags = vec![];
                if x.iter().any(|v| !v.is_finite()) {
                    flags.push("missing samples".into());
                }
                let mut cw = ChannelWindow { name: self.names[c].clone(), ch_type: t.as_str().into(), mean_uv: m, std_uv: sd, ptp_uv: ptp, bands: None, eeg: None, flags };
                if !matches!(t, ChType::Misc | ChType::Stim) && sd < 0.5 {
                    cw.flags.push("flat".into());
                }
                if matches!(t, ChType::Eeg | ChType::Eog | ChType::Emg) && x.len() >= (2.0 * sf) as usize && sd > 0.0 && x.iter().all(|v| v.is_finite()) {
                    let f = epoch_features(&x, sf);
                    cw.bands = Some(BANDS.iter().enumerate().map(|(k, b)| (b.2.to_string(), f.abs[k], f.rel[k])).collect());
                    if t == ChType::Eeg {
                        let nper = ((4.0 * sf) as usize).min(x.len());
                        let (freqs, psd) = welch_full(&x, sf, "hann", nper, nper / 2, nper, true, false);
                        let band = |lo: f64, hi: f64| -> f64 { (0..freqs.len()).filter(|&i| freqs[i] >= lo && freqs[i] < hi).map(|i| psd[i]).sum() };
                        let lnr = if line + 1.0 < sf / 2.0 { band(line - 1.0, line + 1.0) / band(1.0, 45.0).max(1e-30) } else { f64::NAN };
                        cw.eeg = Some(EegExtra {
                            total_power_uv2: f.total_abs_pow,
                            spectral_entropy: f.spectral_entropy,
                            hjorth_mobility: f.hjorth_mobility,
                            hjorth_complexity: f.hjorth_complexity,
                            aperiodic_slope: f.aperiodic_slope,
                            median_frequency_hz: median_freq(&freqs, &psd, 1.0, 30.0),
                            theta_beta_ratio: f.abs[1] / f.abs[4],
                            line_noise_ratio: lnr,
                        });
                        if ptp > self.cfg.artefact_uv {
                            cw.flags.push("artefact (large amplitude)".into());
                        }
                        if lnr > 1.0 {
                            cw.flags.push(format!("line noise ({line:.0} Hz)"));
                        }
                    }
                }
                cw
            })
            .collect();

        let mut alerts: Vec<String> = chans.iter().flat_map(|c| c.flags.iter().map(move |f| format!("{}: {f}", c.name))).collect();

        // heart: the first ECG channel
        let heart = self.types.iter().position(|t| *t == ChType::Ecg).and_then(|c| {
            let x: Vec<f64> = self.tail(c, end, w).iter().map(|v| v * 1e-6).collect();
            let p = ecg_process(&x, sf.round() as i64).ok()?;
            let rr: Vec<f64> = p.rpeaks.windows(2).map(|r| (r[1] - r[0]) as f64 / sf * 1000.0).collect();
            let n = rr.len();
            let (hr, rmssd, sdnn) = if n >= 2 {
                let m = rr.iter().sum::<f64>() / n as f64;
                let d: Vec<f64> = rr.windows(2).map(|a| a[1] - a[0]).collect();
                let rmssd = (d.iter().map(|v| v * v).sum::<f64>() / d.len().max(1) as f64).sqrt();
                let sdnn = (rr.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt();
                (60000.0 / m, rmssd, sdnn)
            } else {
                (f64::NAN, f64::NAN, f64::NAN)
            };
            let q = if p.quality.is_empty() { f64::NAN } else { p.quality.iter().filter(|v| v.is_finite()).sum::<f64>() / p.quality.len() as f64 };
            Some(Heart { channel: self.names[c].clone(), beats: p.rpeaks.len(), heart_rate_bpm: hr, rmssd_ms: rmssd, sdnn_ms: sdnn, quality: q })
        });
        if let Some(h) = &heart {
            if h.heart_rate_bpm.is_finite() && !(40.0..=150.0).contains(&h.heart_rate_bpm) {
                alerts.push(format!("heart rate {:.0} bpm", h.heart_rate_bpm));
            }
        }

        // provisional sleep stage every 30 s once 5 min are in
        let mut stage = None;
        if self.cfg.stage && end >= self.next_stage_end && sf > 80.0 {
            self.next_stage_end = end + (30.0 * sf) as usize;
            stage = self.stage_now(end);
            if stage.is_some() {
                self.last_stage = stage.clone();
            }
        }

        let r = WindowResult {
            index: self.index,
            t_start_s: (end - w) as f64 / sf,
            t_end_s: end as f64 / sf,
            wall_time: chrono::Local::now().format("%Y-%m-%dT%H:%M:%S%.3f").to_string(),
            compute_ms: t0.elapsed().as_secs_f64() * 1000.0,
            channels: chans,
            heart,
            stage,
            alerts,
        };
        self.index += 1;
        r
    }

    /// YASA staging on the kept history; the stage of its last complete 30-s epoch.
    fn stage_now(&self, end: usize) -> Option<StageOut> {
        let sf = self.sfreq;
        let pick = |pref: &[&str], t: ChType| -> Option<usize> {
            for p in pref {
                if let Some(i) = self.names.iter().position(|n| self.types[self.names.iter().position(|m| m == n).unwrap()] == t && n.to_lowercase().replace("eeg", "").trim().starts_with(p)) {
                    return Some(i);
                }
            }
            self.types.iter().position(|x| *x == t)
        };
        let eeg = pick(&["c4", "c3", "cz", "fpz", "f4", "f3"], ChType::Eeg)?;
        let eog = pick(&[], ChType::Eog);
        let emg = pick(&[], ChType::Emg);
        let n = self.buf[eeg].len().min(end);
        let epochs = n / (30.0 * sf) as usize;
        if epochs < 10 {
            return None;
        }
        let n = epochs * (30.0 * sf) as usize;
        let mut idx = vec![eeg];
        idx.extend(eog);
        idx.extend(emg);
        let raw = Raw {
            data: idx.iter().map(|&c| self.tail(c, end, n).iter().map(|v| v * 1e-6).collect()).collect(),
            ch_names: idx.iter().map(|&c| self.names[c].clone()).collect(),
            ch_types: idx.iter().map(|&c| self.types[c]).collect(),
            sfreq: sf,
        };
        let p = crate::yasa::sleep_staging(&raw, &self.names[eeg], eog.map(|c| self.names[c].as_str()), emg.map(|c| self.names[c].as_str())).ok()?;
        let last = p.preds.len().checked_sub(1)?;
        let pr = &p.proba[last];
        Some(StageOut {
            stage: p.preds[last].as_str().to_string(),
            confidence: pr.iter().cloned().fold(0.0, f64::max),
            proba: p.classes.iter().zip(pr).map(|(c, v)| (c.as_str().to_string(), *v)).collect(),
            epoch_start_s: (end - 30 * sf as usize) as f64 / sf,
            eeg: self.names[eeg].clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn channel_roles_from_names() {
        for (n, t) in [
            ("C3", ChType::Eeg), ("EEG Fpz-Cz", ChType::Eeg), ("C4-M1", ChType::Eeg), ("O2-A1", ChType::Eeg), ("POz", ChType::Eeg),
            ("ECG", ChType::Ecg), ("EKG II", ChType::Ecg), ("LOC", ChType::Eog), ("E1-M2", ChType::Eog), ("EOG horizontal", ChType::Eog),
            ("Chin EMG", ChType::Emg), ("Leg L", ChType::Emg), ("SpO2", ChType::Misc), ("Flow", ChType::Misc), ("Thor", ChType::Misc),
        ] {
            assert_eq!(classify(n), t, "{n}");
        }
    }
}
