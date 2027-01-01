//! Live data sources. Each yields chunks of samples (volts, one Vec per channel) as they arrive.
//!
//! | spec              | what it reads                                                               |
//! |-------------------|-----------------------------------------------------------------------------|
//! | `replay:FILE`     | any recording nEEG4speed reads (EDF/BDF/BrainVision/CSV), paced in real time |
//! | `follow:FILE`     | a recording that is still being written: EDF/BDF (PSG systems) or CSV        |
//! | `-` / `stdin`     | samples piped in (CSV rows or raw float32)                                  |
//! | `tcp:HOST:PORT`   | connect to a server that sends samples (CSV rows or raw float32)           |
//! | `listen:PORT`     | wait for a device or script to connect and send samples                    |
//! | `lsl:type=EEG`    | a Lab Streaming Layer stream (needs liblsl; `name=...` or `type=...`)       |

use super::lsl;
use crate::edf::read_header;
use anyhow::{anyhow, bail, Context, Result};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct StreamInfo {
    pub ch_names: Vec<String>,
    pub sfreq: f64,
}

pub trait Source: Send {
    fn info(&self) -> &StreamInfo;
    /// The next chunk (`data[channel][sample]`, volts); an empty chunk when nothing arrived yet;
    /// `None` at the end of the stream.
    fn next_chunk(&mut self) -> Result<Option<Vec<Vec<f64>>>>;
}

/// How samples are encoded on stdin / TCP.
#[derive(Clone, Debug)]
pub enum WireFormat {
    /// One row per sample: `v1,v2,...` (comma, tab, semicolon or space); optional `# sfreq = ...`,
    /// `# unit = ...` lines and a header row with channel names; an optional time column is dropped.
    Csv,
    /// Raw little-endian float32, channel-interleaved (needs --channels and --sfreq).
    F32,
}

pub struct Options {
    pub spec: String,
    pub format: WireFormat,
    /// Channel names when the stream carries none (required for f32, optional for headerless CSV).
    pub channels: Option<Vec<String>>,
    pub sfreq: Option<f64>,
    /// Unit of the incoming numbers (CSV / f32): V, mV, uV, nV.
    pub unit: String,
    /// replay: 1 = real time, 2 = twice as fast, 0 = as fast as possible.
    pub speed: f64,
}

pub fn open(o: &Options) -> Result<Box<dyn Source>> {
    let s = o.spec.trim();
    let scale = unit_scale(&o.unit)?;
    if let Some(p) = s.strip_prefix("replay:") {
        return Ok(Box::new(Replay::open(PathBuf::from(p), o.speed)?));
    }
    if let Some(p) = s.strip_prefix("follow:") {
        let p = PathBuf::from(p);
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
        return Ok(match ext.as_str() {
            "edf" | "bdf" => Box::new(FollowEdf::open(p)?),
            _ => Box::new(WireSource::new(Box::new(Tail::open(p)?), o, scale)?),
        });
    }
    if s == "-" || s == "stdin" {
        return Ok(Box::new(WireSource::new(Box::new(std::io::stdin()), o, scale)?));
    }
    if let Some(addr) = s.strip_prefix("tcp:") {
        let c = std::net::TcpStream::connect(addr).with_context(|| format!("connect to {addr}"))?;
        return Ok(Box::new(WireSource::new(Box::new(c), o, scale)?));
    }
    if let Some(port) = s.strip_prefix("listen:") {
        let addr = if port.contains(':') { port.to_string() } else { format!("0.0.0.0:{port}") };
        let l = std::net::TcpListener::bind(&addr).with_context(|| format!("listen on {addr}"))?;
        crate::say!("waiting for a sender on {addr} ...");
        let (c, peer) = l.accept()?;
        crate::say!("connected: {peer}");
        return Ok(Box::new(WireSource::new(Box::new(c), o, scale)?));
    }
    if let Some(q) = s.strip_prefix("lsl:") {
        return Ok(Box::new(lsl::LslSource::open(q)?));
    }
    bail!("unknown source {s:?}: use replay:FILE, follow:FILE, -, tcp:HOST:PORT, listen:PORT or lsl:type=EEG")
}

fn unit_scale(u: &str) -> Result<f64> {
    let u = u.trim().replace(['µ', 'μ'], "u");
    Ok(match u.as_str() {
        "" | "uV" | "uv" => 1e-6,
        "V" | "v" => 1.0,
        "mV" | "mv" => 1e-3,
        "nV" | "nv" => 1e-9,
        _ => bail!("unknown unit {u:?} (use V, mV, uV or nV)"),
    })
}

// ------------------------------------------------------------------------------------------ replay

/// A whole recording played back in chunks of 100 ms, paced against the wall clock.
pub struct Replay {
    info: StreamInfo,
    data: Vec<Vec<f64>>,
    pos: usize,
    speed: f64,
    t0: Instant,
}

impl Replay {
    pub fn open(p: PathBuf, speed: f64) -> Result<Replay> {
        let raw = crate::formats::read_raw(&p)?;
        Ok(Replay { info: StreamInfo { ch_names: raw.ch_names.clone(), sfreq: raw.sfreq }, data: raw.data, pos: 0, speed, t0: Instant::now() })
    }
}

impl Source for Replay {
    fn info(&self) -> &StreamInfo {
        &self.info
    }
    fn next_chunk(&mut self) -> Result<Option<Vec<Vec<f64>>>> {
        let n = self.data.first().map_or(0, |d| d.len());
        if self.pos >= n {
            return Ok(None);
        }
        let step = ((self.info.sfreq / 10.0).round() as usize).max(1);
        let end = (self.pos + step).min(n);
        if self.speed > 0.0 {
            let due = Duration::from_secs_f64(end as f64 / self.info.sfreq / self.speed);
            let el = self.t0.elapsed();
            if due > el {
                std::thread::sleep(due - el);
            }
        }
        let chunk = self.data.iter().map(|d| d[self.pos..end].to_vec()).collect();
        self.pos = end;
        Ok(Some(chunk))
    }
}

// ------------------------------------------------------------------------------------- wire (CSV / f32)

/// CSV rows or float32 frames from any byte stream (stdin, TCP, a growing file).
pub struct WireSource {
    info: StreamInfo,
    r: BufReader<Box<dyn Read + Send>>,
    format: WireFormat,
    scale: f64,
    time_col: Option<usize>,
    delim: Option<char>,
    pending: Vec<Vec<f64>>,
    line: String,
}

fn split_row(l: &str, delim: Option<char>) -> Vec<&str> {
    match delim {
        Some(c) => l.split(c).map(|s| s.trim().trim_matches('"')).collect(),
        None => l.split_whitespace().collect(),
    }
}

fn guess_delim(l: &str) -> Option<char> {
    [',', '\t', ';'].into_iter().find(|c| l.contains(*c))
}

impl WireSource {
    pub fn new(inner: Box<dyn Read + Send>, o: &Options, scale: f64) -> Result<WireSource> {
        let mut r = BufReader::with_capacity(1 << 16, inner);
        let mut sfreq = o.sfreq;
        let mut scale = scale;
        let mut names = o.channels.clone();
        let mut time_col = None;
        let mut delim = None;
        let mut pending = vec![];
        if let WireFormat::Csv = o.format {
            // comments, then a header row (unless --channels was given and the row is numeric)
            let mut line = String::new();
            loop {
                line.clear();
                if read_line_blocking(&mut r, &mut line)? == 0 {
                    bail!("the stream ended before any samples arrived");
                }
                let l = line.trim();
                if l.is_empty() {
                    continue;
                }
                if let Some(c) = l.strip_prefix('#') {
                    if let Some((k, v)) = c.split_once(['=', ':']) {
                        match k.trim().to_lowercase().as_str() {
                            "sfreq" | "fs" | "sampling_rate" | "srate" => sfreq = Some(v.trim().trim_end_matches("Hz").trim().parse()?),
                            "unit" | "units" => scale = unit_scale(v)?,
                            _ => {}
                        }
                    }
                    continue;
                }
                delim = guess_delim(l);
                let cols: Vec<&str> = split_row(l, delim);
                if cols.iter().all(|c| c.parse::<f64>().is_ok()) {
                    // no header: this is already the first sample row
                    let n = names.as_ref().map(|v| v.len()).ok_or_else(|| anyhow!("the CSV stream has no header row: pass --channels"))?;
                    if cols.len() != n {
                        bail!("first row has {} values but --channels names {n}", cols.len());
                    }
                    pending = cols.iter().map(|c| vec![c.parse::<f64>().unwrap() * scale]).collect();
                } else {
                    time_col = cols.iter().position(|c| ["time", "time_s", "t", "seconds", "timestamp"].contains(&c.to_lowercase().as_str()));
                    names = Some(cols.iter().enumerate().filter(|(i, _)| Some(*i) != time_col).map(|(_, c)| c.to_string()).collect());
                }
                break;
            }
        }
        let ch_names = names.ok_or_else(|| anyhow!("pass --channels for a float32 stream"))?;
        let sfreq = sfreq.ok_or_else(|| anyhow!("no sampling rate: send a `# sfreq = 256` line or pass --sfreq"))?;
        if pending.is_empty() {
            pending = vec![vec![]; ch_names.len()];
        }
        Ok(WireSource { info: StreamInfo { ch_names, sfreq }, r, format: o.format.clone(), scale, time_col, delim, pending, line: String::new() })
    }
}

/// `read_line`, retrying on WouldBlock / Interrupted (a tailing file returns 0 until more is written).
fn read_line_blocking<R: BufRead>(r: &mut R, line: &mut String) -> Result<usize> {
    loop {
        match r.read_line(line) {
            Ok(n) => return Ok(n),
            Err(e) if matches!(e.kind(), std::io::ErrorKind::Interrupted | std::io::ErrorKind::WouldBlock) => continue,
            Err(e) => return Err(e.into()),
        }
    }
}

impl Source for WireSource {
    fn info(&self) -> &StreamInfo {
        &self.info
    }
    fn next_chunk(&mut self) -> Result<Option<Vec<Vec<f64>>>> {
        let nch = self.info.ch_names.len();
        let want = ((self.info.sfreq / 10.0).round() as usize).max(1);
        let mut out = std::mem::replace(&mut self.pending, vec![vec![]; nch]);
        match self.format {
            WireFormat::Csv => {
                while out[0].len() < want {
                    self.line.clear();
                    if read_line_blocking(&mut self.r, &mut self.line)? == 0 {
                        return Ok(if out[0].is_empty() { None } else { Some(out) });
                    }
                    let l = self.line.trim();
                    if l.is_empty() || l.starts_with('#') {
                        continue;
                    }
                    let f = split_row(l, self.delim);
                    let vals: Vec<f64> = f.iter().enumerate().filter(|(i, _)| Some(*i) != self.time_col).map(|(_, s)| s.parse::<f64>().unwrap_or(f64::NAN)).collect();
                    if vals.len() != nch {
                        continue; // a torn or malformed row
                    }
                    for (c, v) in vals.into_iter().enumerate() {
                        out[c].push(v * self.scale);
                    }
                }
            }
            WireFormat::F32 => {
                let mut frame = vec![0u8; 4 * nch];
                while out[0].len() < want {
                    match self.r.read_exact(&mut frame) {
                        Ok(()) => {
                            for c in 0..nch {
                                let v = f32::from_le_bytes(frame[4 * c..4 * c + 4].try_into().unwrap()) as f64;
                                out[c].push(v * self.scale);
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                            return Ok(if out[0].is_empty() { None } else { Some(out) });
                        }
                        Err(e) => return Err(e.into()),
                    }
                }
            }
        }
        Ok(Some(out))
    }
}

/// A file read like `tail -f`: reads block until more bytes are appended. Ends after 30 s without growth.
pub struct Tail {
    f: std::fs::File,
    idle: Instant,
}

impl Tail {
    pub fn open(p: PathBuf) -> Result<Tail> {
        Ok(Tail { f: std::fs::File::open(&p).with_context(|| format!("open {}", p.display()))?, idle: Instant::now() })
    }
}

impl Read for Tail {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        loop {
            let n = self.f.read(buf)?;
            if n > 0 {
                self.idle = Instant::now();
                return Ok(n);
            }
            if self.idle.elapsed() > Duration::from_secs(30) {
                return Ok(0);
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

// ------------------------------------------------------------------------------------------ follow EDF

/// An EDF/BDF file that an acquisition system is still writing: new data records are read as they
/// are appended. Channels at a lower rate are interpolated to the fastest channel's rate.
/// Ends after 30 s without a new record.
pub struct FollowEdf {
    info: StreamInfo,
    f: std::fs::File,
    keep: Vec<usize>,
    offsets: Vec<usize>,
    n_samps: Vec<usize>,
    cal: Vec<(f64, f64, f64)>,
    rec_bytes: usize,
    bps: usize,
    next_rec: usize,
    header_bytes: usize,
    per_rec: usize,
    idle: Instant,
}

impl FollowEdf {
    pub fn open(p: PathBuf) -> Result<FollowEdf> {
        let mut f = std::fs::File::open(&p).with_context(|| format!("open {}", p.display()))?;
        let mut fixed = vec![0u8; 256];
        f.read_exact(&mut fixed)?;
        let hb: usize = String::from_utf8_lossy(&fixed[184..192]).trim().parse().context("EDF header size")?;
        let mut buf = vec![0u8; hb];
        f.seek(SeekFrom::Start(0))?;
        f.read_exact(&mut buf)?;
        let h = read_header(&buf)?;
        let ns = h.labels.len();
        let keep: Vec<usize> = (0..ns).filter(|&i| !h.labels[i].ends_with("Annotations")).collect();
        let mut offsets = vec![0usize; ns + 1];
        for i in 0..ns {
            offsets[i + 1] = offsets[i] + h.n_samps[i];
        }
        let per_rec = keep.iter().map(|&i| h.n_samps[i]).max().ok_or_else(|| anyhow!("no signal channels"))?;
        let cal = (0..ns)
            .map(|i| {
                let pr = if h.pmax[i] - h.pmin[i] == 0.0 { 1.0 } else { h.pmax[i] - h.pmin[i] };
                let dr = if h.dmax[i] - h.dmin[i] == 0.0 { 1.0 } else { h.dmax[i] - h.dmin[i] };
                let c = pr / dr;
                let g = match h.units[i].as_str() {
                    "uV" | "µV" | "μV" => 1e-6,
                    "mV" => 1e-3,
                    _ => 1.0,
                };
                (c, h.pmin[i] - h.dmin[i] * c, g)
            })
            .collect();
        Ok(FollowEdf {
            info: StreamInfo { ch_names: keep.iter().map(|&i| h.labels[i].clone()).collect(), sfreq: per_rec as f64 / h.record_length },
            f,
            keep,
            rec_bytes: offsets[ns] * h.bytes_per_sample,
            offsets,
            n_samps: h.n_samps.clone(),
            cal,
            bps: h.bytes_per_sample,
            next_rec: 0,
            header_bytes: hb,
            per_rec,
            idle: Instant::now(),
        })
    }
}

impl Source for FollowEdf {
    fn info(&self) -> &StreamInfo {
        &self.info
    }
    fn next_chunk(&mut self) -> Result<Option<Vec<Vec<f64>>>> {
        let len = self.f.metadata()?.len() as usize;
        let avail = len.saturating_sub(self.header_bytes) / self.rec_bytes.max(1);
        if avail <= self.next_rec {
            if self.idle.elapsed() > Duration::from_secs(30) {
                return Ok(None);
            }
            std::thread::sleep(Duration::from_millis(100));
            return Ok(Some(vec![vec![]; self.keep.len()]));
        }
        self.idle = Instant::now();
        let n = avail - self.next_rec;
        let mut buf = vec![0u8; n * self.rec_bytes];
        self.f.seek(SeekFrom::Start((self.header_bytes + self.next_rec * self.rec_bytes) as u64))?;
        self.f.read_exact(&mut buf)?;
        self.next_rec = avail;
        let mut out = vec![Vec::with_capacity(n * self.per_rec); self.keep.len()];
        for r in 0..n {
            let rec = &buf[r * self.rec_bytes..(r + 1) * self.rec_bytes];
            for (k, &ci) in self.keep.iter().enumerate() {
                let (c, off, g) = self.cal[ci];
                let ns = self.n_samps[ci];
                let vals: Vec<f64> = (0..ns)
                    .map(|j| {
                        let b = &rec[(self.offsets[ci] + j) * self.bps..];
                        let d = if self.bps == 2 { i16::from_le_bytes([b[0], b[1]]) as f64 } else { ((i32::from_le_bytes([0, b[0], b[1], b[2]])) >> 8) as f64 };
                        (d * c + off) * g
                    })
                    .collect();
                if ns == self.per_rec {
                    out[k].extend(vals);
                } else {
                    // linear interpolation up to the record's fastest rate
                    for j in 0..self.per_rec {
                        let x = j as f64 * ns as f64 / self.per_rec as f64;
                        let i0 = (x.floor() as usize).min(ns - 1);
                        let i1 = (i0 + 1).min(ns - 1);
                        let w = x - i0 as f64;
                        out[k].push(vals[i0] * (1.0 - w) + vals[i1] * w);
                    }
                }
            }
        }
        Ok(Some(out))
    }
}
