//! Live dashboard: a tiny HTTP server (std only) serving one page that polls `/state.json`.

use super::engine::{StageOut, WindowResult};
use crate::raw::ChType;
use anyhow::{Context, Result};
use serde::Serialize;
use std::io::{Read, Write};
use std::sync::{Arc, Mutex};

const HISTORY: usize = 2880; // windows kept for the trend plots (8 h at 10-s steps)

#[derive(Serialize)]
pub struct LiveState {
    pub source: String,
    pub sfreq: f64,
    pub names: Vec<String>,
    pub types: Vec<String>,
    pub seconds: f64,
    pub ended: bool,
    /// last seconds of every channel (µV, decimated)
    pub view: Vec<Vec<f32>>,
    /// the latest window, in full
    pub latest: Option<WindowResult>,
    /// trends: window end time, mean relative band power over EEG channels, heart rate
    pub t: Vec<f64>,
    pub bands: Vec<[f64; 6]>,
    pub hr: Vec<f64>,
    pub hypnogram: Vec<(f64, String)>,
    pub alerts: Vec<(f64, String)>,
}

impl LiveState {
    pub fn new(names: &[String], types: &[ChType], sfreq: f64, source: &str) -> LiveState {
        LiveState {
            source: source.to_string(),
            sfreq,
            names: names.to_vec(),
            types: types.iter().map(|t| t.as_str().to_string()).collect(),
            seconds: 0.0,
            ended: false,
            view: vec![],
            latest: None,
            t: vec![],
            bands: vec![],
            hr: vec![],
            hypnogram: vec![],
            alerts: vec![],
        }
    }

    pub fn push(&mut self, r: &WindowResult, _last_stage: Option<StageOut>) {
        let mut acc = [0.0; 6];
        let mut n = 0.0;
        for c in r.channels.iter().filter(|c| c.ch_type == "eeg") {
            if let Some(b) = &c.bands {
                for (k, (_, _, rel)) in b.iter().enumerate().take(6) {
                    acc[k] += rel;
                }
                n += 1.0;
            }
        }
        if n > 0.0 {
            acc.iter_mut().for_each(|v| *v /= n);
        }
        self.t.push(r.t_end_s);
        self.bands.push(acc);
        self.hr.push(r.heart.as_ref().map_or(f64::NAN, |h| h.heart_rate_bpm));
        if let Some(s) = &r.stage {
            self.hypnogram.push((s.epoch_start_s, s.stage.clone()));
        }
        for a in &r.alerts {
            self.alerts.push((r.t_end_s, a.clone()));
        }
        if self.alerts.len() > 200 {
            self.alerts.drain(..self.alerts.len() - 200);
        }
        if self.t.len() > HISTORY {
            let d = self.t.len() - HISTORY;
            self.t.drain(..d);
            self.bands.drain(..d);
            self.hr.drain(..d);
        }
        self.latest = Some(r.clone());
    }
}

pub fn spawn(addr: &str, state: Arc<Mutex<LiveState>>) -> Result<()> {
    let l = std::net::TcpListener::bind(addr).with_context(|| format!("serve the dashboard on {addr}"))?;
    eprintln!("live dashboard: http://{addr}");
    std::thread::spawn(move || {
        for s in l.incoming().flatten() {
            let st = state.clone();
            std::thread::spawn(move || {
                let _ = handle(s, st);
            });
        }
    });
    Ok(())
}

fn handle(mut s: std::net::TcpStream, state: Arc<Mutex<LiveState>>) -> Result<()> {
    let mut buf = [0u8; 2048];
    let n = s.read(&mut buf)?;
    let req = String::from_utf8_lossy(&buf[..n]);
    let path = req.split_whitespace().nth(1).unwrap_or("/");
    let (ctype, body) = if path.starts_with("/state.json") {
        // NaN is not JSON: serde_json writes null for it
        ("application/json", serde_json::to_string(&*state.lock().unwrap())?)
    } else {
        ("text/html; charset=utf-8", PAGE.to_string())
    };
    write!(s, "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n", body.len())?;
    s.write_all(body.as_bytes())?;
    Ok(())
}

const PAGE: &str = include_str!("live.html");
