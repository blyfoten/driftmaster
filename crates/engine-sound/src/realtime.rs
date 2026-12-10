//! Game thread ↔ audio thread.
//!
//! ```text
//!  game thread                                   audio callback
//!  ───────────                                   ──────────────
//!  physics / telemetry → Params ──┐
//!  SynthController::frame()  ─────┼─ SPSC ──→  SynthRenderer::render()
//!  SynthController::set_sound()   │              (drains, never blocks,
//!    builds the new EngineSynth ──┘               never allocates)
//!  SynthController::poll() ←── old synths (dropped here), pops
//! ```
//!
//! The audio side only ever does `try_recv`/`try_send`; everything that
//! allocates or takes time (building a synth: pulse calibration, muffler
//! search) happens on the game thread. A rebuilt synth is cross-faded in over
//! 40 ms, and the old one is sent back to be dropped off the audio thread.

use crate::layers::Pop;
use crate::params::{Events, Params};
use crate::profiles::VehicleProfile;
use crate::synth::{EngineSynth, Inputs, SoundConfig};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TryRecvError, TrySendError};

enum ToAudio {
    Frame(Params, Inputs),
    Settings(Box<SoundConfig>),
    Replace(Box<EngineSynth>),
    Volume(f64),
}

enum FromAudio {
    Retired(Box<EngineSynth>),
    Pops([Pop; 16], usize),
    Clock(f64),
}

const QUEUE: usize = 256;
const SLICE: usize = 128;

/// Game-thread handle.
pub struct SynthController {
    tx: SyncSender<ToAudio>,
    rx: Receiver<FromAudio>,
    sr: f64,
    vehicle: VehicleProfile,
    sound: SoundConfig,
    /// Events that could not be sent because the queue was full; merged into
    /// the next frame so a clunk or bang is never lost.
    carry: Events,
    audio_time: f64,
    pops: Vec<Pop>,
}

/// Audio-thread handle. `Send`; move it into the audio callback.
pub struct SynthRenderer {
    rx: Receiver<ToAudio>,
    tx: SyncSender<FromAudio>,
    synth: Box<EngineSynth>,
    fading_out: Option<Box<EngineSynth>>,
    fade: usize,
    fade_len: usize,
    pop_buf: Vec<Pop>,
    scratch: Vec<f32>,
    clock_tick: usize,
}

/// Build a synth for `sound` and split it into the two thread handles.
pub fn channel(sample_rate: f64, sound: SoundConfig, vehicle: VehicleProfile) -> (SynthController, SynthRenderer) {
    let synth = Box::new(EngineSynth::new(sample_rate, &sound, &vehicle));
    let (tx, rx_a) = sync_channel(QUEUE);
    let (tx_a, rx) = sync_channel(QUEUE);
    let ctl = SynthController {
        tx,
        rx,
        sr: sample_rate,
        vehicle,
        sound,
        carry: Events::default(),
        audio_time: 0.0,
        pops: Vec::with_capacity(64),
    };
    let ren = SynthRenderer {
        rx: rx_a,
        tx: tx_a,
        synth,
        fading_out: None,
        fade: 0,
        fade_len: (0.04 * sample_rate) as usize,
        pop_buf: Vec::with_capacity(64),
        scratch: vec![0.0; SLICE * 2],
        clock_tick: 0,
    };
    (ctl, ren)
}

impl SynthController {
    /// Send one frame of physics. Call once per game frame.
    pub fn frame(&mut self, params: &Params, inputs: &Inputs) {
        let mut p = *params;
        merge(&mut p.ev, &self.carry);
        match self.tx.try_send(ToAudio::Frame(p, *inputs)) {
            Ok(()) => self.carry = Events::default(),
            Err(TrySendError::Full(_)) => self.carry = p.ev,
            Err(TrySendError::Disconnected(_)) => {}
        }
    }

    pub fn sound(&self) -> &SoundConfig {
        &self.sound
    }

    /// Change the sound. Mix/tone/FX/volume changes apply live; a new engine
    /// or turbo builds a new synth HERE (takes a few ms) and cross-fades to it.
    pub fn set_sound(&mut self, mut sound: SoundConfig) {
        sound.sanitise();
        let rebuild = sound.engine != self.sound.engine || sound.turbo != self.sound.turbo;
        let msg = if rebuild {
            ToAudio::Replace(Box::new(EngineSynth::new(self.sr, &sound, &self.vehicle)))
        } else {
            ToAudio::Settings(Box::new(sound.clone()))
        };
        let _ = self.tx.send(msg);
        self.sound = sound;
    }

    /// The car changed (gear teeth / final drive for the whine): rebuilds.
    pub fn set_vehicle(&mut self, vehicle: VehicleProfile) {
        self.vehicle = vehicle;
        let s = EngineSynth::new(self.sr, &self.sound, &self.vehicle);
        let _ = self.tx.send(ToAudio::Replace(Box::new(s)));
    }

    pub fn set_volume(&mut self, v: f64) {
        self.sound.volume = v.clamp(0.0, 1.0);
        let _ = self.tx.try_send(ToAudio::Volume(self.sound.volume));
    }

    /// Drop retired synths and collect pops. Call once per frame.
    pub fn poll(&mut self) {
        loop {
            match self.rx.try_recv() {
                Ok(FromAudio::Retired(s)) => drop(s),
                Ok(FromAudio::Pops(buf, n)) => self.pops.extend_from_slice(&buf[..n]),
                Ok(FromAudio::Clock(t)) => self.audio_time = t,
                Err(_) => break,
            }
        }
    }

    /// Exhaust pops reported by the audio thread since the last call: `time` is
    /// on the audio clock (compare with [`Self::audio_time`]).
    pub fn take_pops(&mut self) -> Vec<Pop> {
        std::mem::take(&mut self.pops)
    }

    /// Seconds rendered by the audio thread, as of the last `poll`.
    pub fn audio_time(&self) -> f64 {
        self.audio_time
    }
}

fn merge(into: &mut Events, from: &Events) {
    into.cut = into.cut.max(from.cut);
    into.lash = into.lash.max(from.lash);
    into.engage = into.engage.max(from.engage);
    into.bov = into.bov.max(from.bov);
    into.shift_done = into.shift_done.max(from.shift_done);
    into.pop = into.pop.max(from.pop);
}

impl SynthRenderer {
    fn drain(&mut self) {
        loop {
            match self.rx.try_recv() {
                Ok(ToAudio::Frame(p, i)) => {
                    self.synth.update(&p, &i);
                    if let Some(old) = &mut self.fading_out {
                        old.update(&p, &i);
                    }
                }
                Ok(ToAudio::Settings(s)) => self.synth.apply_settings(&s),
                Ok(ToAudio::Volume(v)) => self.synth.set_volume(v),
                Ok(ToAudio::Replace(mut s)) => {
                    // Start the new synth where the old one is.
                    s.continue_from(&self.synth);
                    let old = std::mem::replace(&mut self.synth, s);
                    if let Some(prev) = self.fading_out.replace(old) {
                        let _ = self.tx.try_send(FromAudio::Retired(prev));
                    }
                    self.fade = 0;
                }
                Err(TryRecvError::Empty) | Err(TryRecvError::Disconnected) => break,
            }
        }
    }

    /// Fill an interleaved buffer. Real-time safe.
    pub fn render(&mut self, out: &mut [f32], channels: usize) {
        let ch = channels.max(1);
        let mut i = 0;
        while i < out.len() {
            self.drain();
            let n = ((out.len() - i) / ch).min(SLICE);
            if n == 0 {
                break;
            }
            let dst = &mut out[i..i + n * ch];
            self.synth.render(dst, ch);
            if let Some(old) = &mut self.fading_out {
                let tmp = &mut self.scratch[..n * ch];
                old.render(tmp, ch);
                for f in 0..n {
                    let a = ((self.fade + f) as f32 / self.fade_len as f32).min(1.0);
                    for c in 0..ch {
                        let k = f * ch + c;
                        dst[k] = dst[k] * a + tmp[k] * (1.0 - a);
                    }
                }
                self.fade += n;
                if self.fade >= self.fade_len {
                    if let Some(old) = self.fading_out.take() {
                        if let Err(TrySendError::Full(FromAudio::Retired(o))) = self.tx.try_send(FromAudio::Retired(old)) {
                            // Queue full: keep it rather than free on this thread.
                            self.fading_out = Some(o);
                            self.fade = self.fade_len;
                        }
                    }
                }
            }
            i += n * ch;
        }
        // Report pops and the clock (allocation-free: pop_buf has capacity).
        self.pop_buf.clear();
        self.synth.take_pops(&mut self.pop_buf);
        for chunk in self.pop_buf.chunks(16) {
            let mut b = [Pop::default(); 16];
            b[..chunk.len()].copy_from_slice(chunk);
            let _ = self.tx.try_send(FromAudio::Pops(b, chunk.len()));
        }
        self.clock_tick += 1;
        if self.clock_tick % 8 == 0 {
            let _ = self.tx.try_send(FromAudio::Clock(self.synth.time()));
        }
    }

    pub fn sample_rate(&self) -> f64 {
        self.synth.sample_rate()
    }
}
