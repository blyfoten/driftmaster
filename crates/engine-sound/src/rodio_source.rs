//! `rodio::Source` for the audio thread — what `bevy_audio` 0.14 plays.
//!
//! ```ignore
//! let (ctl, ren) = engine_sound::realtime::channel(48_000.0, sound, vehicle);
//! let src = engine_sound::rodio_source::EngineSource::new(ren);
//! sink.append(src); // or a bevy `Decodable` wrapper
//! ```

use crate::realtime::SynthRenderer;
use std::time::Duration;

const CHUNK: usize = 256;

/// Infinite stereo f32 source pulling from a [`SynthRenderer`].
pub struct EngineSource {
    ren: SynthRenderer,
    buf: Vec<f32>,
    pos: usize,
    sr: u32,
}

impl EngineSource {
    pub fn new(ren: SynthRenderer) -> Self {
        let sr = ren.sample_rate().round() as u32;
        EngineSource { ren, buf: vec![0.0; CHUNK * 2], pos: CHUNK * 2, sr }
    }
}

impl Iterator for EngineSource {
    type Item = f32;
    #[inline]
    fn next(&mut self) -> Option<f32> {
        if self.pos >= self.buf.len() {
            self.ren.render(&mut self.buf, 2);
            self.pos = 0;
        }
        let s = self.buf[self.pos];
        self.pos += 1;
        Some(s)
    }
}

impl rodio::Source for EngineSource {
    fn current_frame_len(&self) -> Option<usize> {
        Some(self.buf.len() - self.pos)
    }
    fn channels(&self) -> u16 {
        2
    }
    fn sample_rate(&self) -> u32 {
        self.sr
    }
    fn total_duration(&self) -> Option<Duration> {
        None
    }
}
