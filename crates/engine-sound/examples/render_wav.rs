//! Render a scripted drive to a WAV file.
//!
//! cargo run --release --example render_wav -- [engine] [vehicle] [turbo] [out.wav]
//! e.g. cargo run --release --example render_wav -- v8cross sports 0 v8.wav

use engine_sound::EngineSim;
use std::io::Write;

fn write_wav(path: &str, sr: u32, data: &[f32]) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let bytes = (data.len() * 2) as u32;
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + bytes).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&2u16.to_le_bytes())?; // stereo
    f.write_all(&sr.to_le_bytes())?;
    f.write_all(&(sr * 4).to_le_bytes())?;
    f.write_all(&4u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&bytes.to_le_bytes())?;
    for &s in data {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let engine = a.get(1).map(String::as_str).unwrap_or("v8cross");
    let vehicle = a.get(2).map(String::as_str).unwrap_or("sports");
    let turbo = a.get(3).map(|s| s == "1").unwrap_or(false);
    let out = a.get(4).cloned().unwrap_or_else(|| format!("{engine}.wav"));
    let sr = 48_000u32;
    let mut sim = EngineSim::builtin(sr as f64, engine, vehicle, turbo).expect("unknown engine/vehicle id");

    // (duration s, throttle)
    let script: &[(f64, f64)] = &[
        (2.0, 0.0),  // idle
        (0.4, 0.6),  // blip
        (1.2, 0.0),
        (7.0, 1.0),  // full-throttle pull through the gears
        (2.5, 0.0),  // lift: overrun, crackle
        (3.0, 0.35), // cruise
        (0.2, 1.0),
        (2.0, 0.0),
        (6.0, 1.0),  // second pull: the pipe is hot now
        (3.0, 0.0),  // lift: crackle
    ];
    let mut buf = Vec::new();
    let block = 480; // 10 ms
    let t0 = std::time::Instant::now();
    let mut peak = 0f32;
    let mut pops = Vec::new();
    for &(dur, thr) in script {
        sim.set_throttle(thr);
        let n = (dur * sr as f64) as usize / block;
        for _ in 0..n {
            let mut b = vec![0f32; block * 2];
            sim.render(&mut b, 2);
            peak = b.iter().fold(peak, |m, &x| m.max(x.abs()));
            assert!(b.iter().all(|x| x.is_finite()), "non-finite output");
            buf.extend_from_slice(&b);
        }
        let s = sim.state();
        sim.take_pops(&mut pops);
        println!(
            "after {dur:4.1}s @thr {thr:.2}: {:5.0} rpm  gear {}  {:5.1} km/h  egt {:.2}",
            s.rpm, s.gear, s.speed_kmh, sim.params().egt
        );
    }
    let secs = buf.len() as f64 / 2.0 / sr as f64;
    let el = t0.elapsed().as_secs_f64();
    let rms = (buf.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / buf.len() as f64).sqrt();
    println!(
        "{secs:.1}s of audio in {el:.3}s = {:.0}x realtime; peak {peak:.3}, rms {:.1} dBFS, {} pops",
        secs / el,
        20.0 * rms.log10(),
        pops.len()
    );
    write_wav(&out, sr, &buf).unwrap();
    println!("wrote {out}");
}
