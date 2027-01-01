//! Lab Streaming Layer inlet, loaded at run time from liblsl (no build-time dependency).
//!
//! Most research amplifiers and acquisition programs (OpenBCI, BrainProducts, g.tec, Muse, Emotiv,
//! ANT, Neuroelectrics, BrainVision Recorder, OpenViBE, ...) publish an LSL stream. The library is
//! searched as $LSL_LIB, then liblsl.so / liblsl.dylib / lsl.dll on the system path (`pip install
//! pylsl` ships one; its path can be given in LSL_LIB).

use super::source::{Source, StreamInfo};
use anyhow::{anyhow, bail, Result};
use libloading::{Library, Symbol};
use std::ffi::{c_char, c_double, c_int, c_uint, c_ulong, c_void, CStr, CString};

type Info = *mut c_void;
type Inlet = *mut c_void;
type Xml = *mut c_void;

pub struct LslSource {
    info: StreamInfo,
    lib: Library,
    inlet: Inlet,
    nch: usize,
    scale: Vec<f64>,
    buf: Vec<f32>,
    ts: Vec<f64>,
}

// the inlet is used from one thread at a time
unsafe impl Send for LslSource {}

fn load() -> Result<Library> {
    let mut cands: Vec<String> = vec![];
    if let Ok(p) = std::env::var("LSL_LIB") {
        cands.push(p);
    }
    cands.extend(["liblsl.so", "liblsl.so.2", "liblsl64.so", "liblsl.dylib", "lsl.dll", "liblsl64.dll"].map(String::from));
    for c in &cands {
        if let Ok(l) = unsafe { Library::new(c) } {
            return Ok(l);
        }
    }
    bail!("liblsl not found: install it (e.g. `pip install pylsl`, or your OS package) and set LSL_LIB to its path")
}

impl LslSource {
    /// `query`: `type=EEG`, `name=MyAmp`, or a bare word (taken as the type).
    pub fn open(query: &str) -> Result<LslSource> {
        let (prop, value) = query.split_once('=').unwrap_or(("type", query));
        let lib = load()?;
        unsafe {
            let resolve: Symbol<unsafe extern "C" fn(*mut Info, c_uint, *const c_char, *const c_char, c_int, c_double) -> c_int> = lib.get(b"lsl_resolve_byprop")?;
            let create: Symbol<unsafe extern "C" fn(Info, c_int, c_int, c_int) -> Inlet> = lib.get(b"lsl_create_inlet")?;
            let count: Symbol<unsafe extern "C" fn(Info) -> c_int> = lib.get(b"lsl_get_channel_count")?;
            let srate: Symbol<unsafe extern "C" fn(Info) -> c_double> = lib.get(b"lsl_get_nominal_srate")?;
            let name: Symbol<unsafe extern "C" fn(Info) -> *const c_char> = lib.get(b"lsl_get_name")?;
            let full: Symbol<unsafe extern "C" fn(Inlet, c_double, *mut c_int) -> Info> = lib.get(b"lsl_get_fullinfo")?;
            let open: Symbol<unsafe extern "C" fn(Inlet, c_double, *mut c_int)> = lib.get(b"lsl_open_stream")?;
            let desc: Symbol<unsafe extern "C" fn(Info) -> Xml> = lib.get(b"lsl_get_desc")?;
            let child: Symbol<unsafe extern "C" fn(Xml, *const c_char) -> Xml> = lib.get(b"lsl_child")?;
            let next: Symbol<unsafe extern "C" fn(Xml, *const c_char) -> Xml> = lib.get(b"lsl_next_sibling_n")?;
            let value_n: Symbol<unsafe extern "C" fn(Xml, *const c_char) -> *const c_char> = lib.get(b"lsl_child_value_n")?;
            let empty: Symbol<unsafe extern "C" fn(Xml) -> c_int> = lib.get(b"lsl_empty")?;

            let (p, v) = (CString::new(prop.trim())?, CString::new(value.trim())?);
            let mut found: Info = std::ptr::null_mut();
            crate::say!("looking for an LSL stream with {}={} ...", prop.trim(), value.trim());
            let n = resolve(&mut found, 1, p.as_ptr(), v.as_ptr(), 1, 30.0);
            if n < 1 || found.is_null() {
                bail!("no LSL stream with {prop}={value} found within 30 s");
            }
            let nch = count(found) as usize;
            let sf = srate(found);
            if !(sf > 0.0) {
                bail!("the LSL stream has an irregular sampling rate; a fixed rate is needed");
            }
            let sname = CStr::from_ptr(name(found)).to_string_lossy().to_string();
            let inlet = create(found, 360, 0, 1);
            if inlet.is_null() {
                bail!("could not open an inlet on {sname}");
            }
            let mut ec: c_int = 0;
            open(inlet, 30.0, &mut ec);
            let fi = full(inlet, 10.0, &mut ec);
            // channel labels and units from <desc><channels><channel><label/><unit/>
            let mut names = vec![];
            let mut scale = vec![];
            if !fi.is_null() {
                let (cs, c) = (CString::new("channels")?, CString::new("channel")?);
                let (lbl, unit) = (CString::new("label")?, CString::new("unit")?);
                let mut ch = child(child(desc(fi), cs.as_ptr()), c.as_ptr());
                while empty(ch) == 0 && names.len() < nch {
                    names.push(CStr::from_ptr(value_n(ch, lbl.as_ptr())).to_string_lossy().to_string());
                    let u = CStr::from_ptr(value_n(ch, unit.as_ptr())).to_string_lossy().to_lowercase();
                    scale.push(match u.as_str() {
                        "v" | "volt" | "volts" => 1.0,
                        "mv" | "millivolts" => 1e-3,
                        "nv" | "nanovolts" => 1e-9,
                        _ => 1e-6, // microvolts, the LSL convention for EEG
                    });
                    ch = next(ch, c.as_ptr());
                }
            }
            if names.len() != nch || names.iter().any(|n| n.is_empty()) {
                names = (1..=nch).map(|i| format!("Ch{i}")).collect();
                scale = vec![1e-6; nch];
            }
            crate::say!("LSL: {sname}, {nch} channels at {sf} Hz");
            let cap = (sf as usize).max(1) * nch;
            Ok(LslSource { info: StreamInfo { ch_names: names, sfreq: sf }, lib, inlet, nch, scale, buf: vec![0.0; cap], ts: vec![0.0; cap / nch.max(1)] })
        }
    }
}

impl Source for LslSource {
    fn info(&self) -> &StreamInfo {
        &self.info
    }
    fn next_chunk(&mut self) -> Result<Option<Vec<Vec<f64>>>> {
        unsafe {
            let pull: Symbol<unsafe extern "C" fn(Inlet, *mut f32, *mut f64, c_ulong, c_ulong, c_double, *mut c_int) -> c_ulong> =
                self.lib.get(b"lsl_pull_chunk_f").map_err(|e| anyhow!("{e}"))?;
            let mut ec: c_int = 0;
            let got = pull(self.inlet, self.buf.as_mut_ptr(), self.ts.as_mut_ptr(), self.buf.len() as c_ulong, self.ts.len() as c_ulong, 0.2, &mut ec) as usize;
            if ec == -2 {
                return Ok(None); // the stream was lost
            }
            let ns = got / self.nch.max(1);
            let mut out = vec![Vec::with_capacity(ns); self.nch];
            for s in 0..ns {
                for c in 0..self.nch {
                    out[c].push(self.buf[s * self.nch + c] as f64 * self.scale[c]);
                }
            }
            Ok(Some(out))
        }
    }
}
