use engine_sound::dsp::{reverb::Reverb, White, Biquad};
use engine_sound::fx::*;
use engine_sound::exhaust::*;
use engine_sound::combustion::*;
use engine_sound::profiles::EngineProfile;
use std::hint::black_box;
fn t<F: FnMut(f64) -> f64>(name: &str, mut f: F) {
    let n = 4_800_000; let mut w = White::new(3); let mut acc = 0.0;
    let s = std::time::Instant::now();
    for _ in 0..n { acc += f(w.next() * 0.3); }
    black_box(acc);
    let ns = s.elapsed().as_secs_f64() * 1e9 / n as f64;
    println!("{name:14} {ns:6.1} ns/sample  = {:.2}% core @48k", ns * 48000.0 / 1e7);
}
fn main() {
    let sr = 48000.0;
    t("noise only", |x| x);
    let mut b = Biquad::lowpass(sr, 1000.0, 0.7); t("1 biquad", |x| b.process(x));
    let mut d = Dynamics::new(sr, 1.0); t("dynamics", |x| { let (l, r) = d.process(x, -x); l + r });
    let mut r = Reverb::new(sr, 0.32, 0.14); t("reverb", |x| r.process(x));
    let mut st = Stereoizer::new(sr, 0.35); t("stereo", |x| { let (l, r) = st.process(x); l + r });
    let mut tn = ToneStage::new(sr); t("tone", |x| tn.process(x));
    let mut cb = CabinFilter::new(sr); cb.block(); t("cabin", |x| cb.process(x));
    let p = EngineProfile::builtin("v8cross").unwrap();
    let mut ex = ExhaustSystem::new(sr, &p); t("exhaust", |x| ex.process(&[x, x]));
    let mut it = IntakeResonator::new(sr, &p); t("intake", |x| it.process(x));
    let mut c = Combustion::new(CombustionSpec::new(&p), sr);
    c.control(&CombustionControl { f0: 50.0, load: 0.5, amp: 1.0, ..Default::default() }, true);
    let mut o = [0.0; MAX_OUTPUTS]; t("combustion", |_| { c.process(&mut o); o[0] });
    t("safety", |x| safety_clip(x * 3.0));
}
