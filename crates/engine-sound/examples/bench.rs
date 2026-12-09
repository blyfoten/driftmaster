//! Realtime factor per engine (single core): cargo run --release --example bench
use engine_sound::{EngineSim, ENGINE_IDS};

fn main() {
    let sr = 48_000.0;
    let secs = 10.0;
    let mut worst = f64::INFINITY;
    for id in ENGINE_IDS {
        for turbo in [false, true] {
            let mut sim = EngineSim::builtin(sr, id, "supercar", turbo).unwrap();
            let mut b = vec![0f32; 256 * 2];
            let n = (secs * sr / 256.0) as usize;
            let t = std::time::Instant::now();
            for i in 0..n {
                // Alternate full throttle and lift every 2 s: shifts, pops, BOV.
                sim.set_throttle(if (i * 256) as f64 / sr % 4.0 < 2.0 { 1.0 } else { 0.0 });
                sim.render(&mut b, 2);
            }
            let rt = secs / t.elapsed().as_secs_f64();
            worst = worst.min(rt);
            println!("{id:9} turbo={turbo:5}  {rt:6.0}x realtime  ({:.2}% of one core)", 100.0 / rt);
        }
    }
    println!("worst case {worst:.0}x realtime");
}
