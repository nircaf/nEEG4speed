//! EOG/EMG resolution and `prep_for_yasa` from HEP_parquet_generation.py.

use super::ops::percentile_select;
use crate::raw::{ChType, Raw};
use anyhow::Result;
use rayon::prelude::*;

/// EOG / EMG resolution of the pipeline. May append the `LOC-ROC` bipolar channel to `raw`
/// (`mne.set_bipolar_reference(raw, ['LOC'], ['ROC'], ['LOC-ROC'], drop_refs=False)`:
/// data = LOC - ROC, appended last, channel type = the anode's type).
pub fn resolve_eog_emg(raw: &mut Raw) -> (Option<String>, Option<String>) {
    let has = |raw: &Raw, n: &str| raw.ch_names.iter().any(|c| c == n);
    let eog = if has(raw, "EOG+") {
        Some("EOG+".to_string())
    } else {
        match (has(raw, "LOC"), has(raw, "ROC")) {
            (true, true) => {
                let a = raw.idx("LOC").unwrap();
                let c = raw.idx("ROC").unwrap();
                let data: Vec<f64> = raw.data[a].iter().zip(&raw.data[c]).map(|(x, y)| x - y).collect();
                let t = raw.ch_types[a];
                raw.add_channel("LOC-ROC", t, data);
                Some("LOC-ROC".to_string())
            }
            (true, false) => Some("LOC".to_string()),
            (false, true) => Some("ROC".to_string()),
            _ => None,
        }
    };
    let emg = if has(raw, "EMG1+") {
        Some("EMG1+".to_string())
    } else if has(raw, "EMG2+") {
        Some("EMG2+".to_string())
    } else {
        None
    };
    (eog, emg)
}

/// Unit detection of `prep_for_yasa`: amplitude = p99 - p1 of the EEG channel, nearest
/// log10 centroid among V (-4), mV (-1), µV (+2). Returns (amplitude, scale) or None if flat.
pub fn detect_scale(x: &[f64]) -> Option<(f64, f64)> {
    let amplitude = percentile_select(x, 99.0) - percentile_select(x, 1.0);
    if amplitude <= 0.0 {
        return None;
    }
    let log_amp = amplitude.log10();
    let centroids = [(1e-4f64).log10(), (1e-1f64).log10(), (1e2f64).log10()];
    let scales = [1.0, 1e-3, 1e-6];
    // python min(): first minimum wins; NaN keys never compare smaller
    let mut best = 0;
    for i in 1..3 {
        if (log_amp - centroids[i]).abs() < (log_amp - centroids[best]).abs() {
            best = i;
        }
    }
    Some((amplitude, scales[best]))
}

/// The filtered (0.1-40 Hz MNE FIR at the raw rate) EEG row written back by prep_for_yasa.
fn filtered_eeg_row(raw: &Raw, ci: usize) -> Result<Vec<f64>> {
    let mut row = vec![raw.data[ci].clone()];
    if raw.ch_types[ci].is_data() {
        let h = crate::dsp::mne_filter::create_filter(raw.sfreq, Some(0.1), Some(40.0), raw.n_times())?;
        crate::dsp::mne_filter::apply_fir_parallel(&mut row, &[0], &h);
    }
    Ok(row.pop().unwrap())
}

/// `prep_for_yasa(raw.copy(), eeg_name)` exactly: returns None when the amplitude is <= 0.
pub fn prep_for_yasa(raw: &Raw, eeg_name: &str) -> Result<Option<Raw>> {
    prep_for_yasa_skip(raw, eeg_name, &[])
}

/// [`prep_for_yasa`] that leaves the rows in `skip` empty (not scaled, not resampled); the
/// row of `eeg_name` itself is always computed. Every other row is bit-identical.
fn prep_for_yasa_skip(raw: &Raw, eeg_name: &str, skip: &[usize]) -> Result<Option<Raw>> {
    let ci = raw.idx(eeg_name).ok_or_else(|| anyhow::anyhow!("{eeg_name} not in raw"))?;
    let scale = match detect_scale(&raw.data[ci]) {
        Some((_, s)) => s,
        None => return Ok(None),
    };
    let filt = filtered_eeg_row(raw, ci)?;
    let mut out = clone_without(raw, skip);
    out.data.par_iter_mut().for_each(|row| row.iter_mut().for_each(|v| *v *= scale));
    out.data[ci] = filt;
    out.resample(100.0);
    Ok(Some(out))
}

/// `raw.clone()` with the rows in `skip` left empty (an empty row stays empty through resample).
fn clone_without(raw: &Raw, skip: &[usize]) -> Raw {
    Raw {
        data: raw.data.iter().enumerate().map(|(i, r)| if skip.contains(&i) { Vec::new() } else { r.clone() }).collect(),
        ch_names: raw.ch_names.clone(),
        ch_types: raw.ch_types.clone(),
        sfreq: raw.sfreq,
    }
}

/// `prep_for_yasa` for several candidates at once; bit-identical to calling [`prep_for_yasa`]
/// per candidate, but the resampling of the non-candidate rows is shared between candidates
/// whose detected scale is 1 (x * 1.0 == x, so the resampled rows are identical).
pub fn prep_for_yasa_many(raw: &Raw, candidates: &[String]) -> Vec<Result<Option<Raw>>> {
    prep_for_yasa_many_lazy(raw, candidates, false)
}

/// [`prep_for_yasa_many`]; with `lazy`, the rows of the candidate electrodes are left empty in
/// every output except each candidate's own (filtered) row. Staging reads only that row (plus
/// EOG/EMG), so predictions are unchanged; the caller rebuilds the other candidates' rows for the
/// selected segment only. Every row that is computed is bit-identical to the non-lazy path.
pub fn prep_for_yasa_many_lazy(raw: &Raw, candidates: &[String], lazy: bool) -> Vec<Result<Option<Raw>>> {
    let skip: Vec<usize> = if lazy { candidates.iter().filter_map(|c| raw.idx(c)).collect() } else { vec![] };
    let scales: Vec<Option<f64>> =
        candidates.par_iter().map(|c| raw.idx(c).and_then(|i| detect_scale(&raw.data[i])).map(|(_, s)| s)).collect();
    let need_base = scales.iter().any(|s| *s == Some(1.0));
    // The shared base (every non-skipped row at 100 Hz) and each candidate's own filtered row are
    // independent: compute them concurrently (same operations, same results).
    let (base, own): (Option<Raw>, Vec<Option<Result<Vec<f64>>>>) = rayon::join(
        || {
            need_base.then(|| {
                let mut b = clone_without(raw, &skip);
                b.resample(100.0);
                b
            })
        },
        || {
            candidates
                .par_iter()
                .zip(scales.par_iter())
                .map(|(c, s)| {
                    (*s == Some(1.0)).then(|| -> Result<Vec<f64>> {
                        let ci = raw.idx(c).unwrap();
                        let filt = filtered_eeg_row(raw, ci)?;
                        let mut one = Raw { data: vec![filt], ch_names: vec![c.clone()], ch_types: vec![ChType::Eeg], sfreq: raw.sfreq };
                        one.resample(100.0);
                        Ok(one.data.pop().unwrap())
                    })
                })
                .collect()
        },
    );
    candidates
        .par_iter()
        .zip(scales.par_iter())
        .zip(own.into_par_iter())
        .map(|((c, s), own)| -> Result<Option<Raw>> {
            match s {
                None => {
                    if raw.idx(c).is_none() {
                        anyhow::bail!("{c} not in raw");
                    }
                    Ok(None)
                }
                Some(s) if *s == 1.0 => {
                    let ci = raw.idx(c).unwrap();
                    let mut out = base.as_ref().unwrap().clone();
                    out.data[ci] = own.unwrap()?;
                    Ok(Some(out))
                }
                Some(_) => prep_for_yasa_skip(raw, c, &skip),
            }
        })
        .collect()
}
