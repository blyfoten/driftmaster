//! Live playback through the default output device, on the real two-thread
//! split: physics on this thread, synth in the cpal callback.
//!
//! cargo run --release --example play --features cpal -- [engine] [vehicle] [turbo]
//!
//! Type a throttle 0-9 and Enter (0 = lift, 9 = flat out); `+`/`-` shift,
//! `a` toggles auto-shift, `q` quits.

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use engine_sound::{realtime, Drivetrain, DrivetrainOptions, Inputs, SoundConfig, VehicleProfile};
use std::sync::mpsc;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let engine = a.get(1).map(String::as_str).unwrap_or("v8cross").to_string();
    let vehicle = a.get(2).map(String::as_str).unwrap_or("sports").to_string();
    let turbo = a.get(3).map(|s| s == "1").unwrap_or(false);

    let host = cpal::default_host();
    let dev = host.default_output_device().expect("no output device");
    let cfg = dev.default_output_config().expect("no output config");
    let sr = cfg.sample_rate().0 as f64;
    let ch = cfg.channels() as usize;

    let sound = SoundConfig::builtin(&engine).expect("unknown engine").with_turbo(turbo);
    let v = engine_sound::gearbox::gear_vehicle(&sound.engine, &VehicleProfile::builtin(&vehicle).expect("unknown vehicle"));
    let mut phys = Drivetrain::new(sound.engine.clone(), sound.turbo().cloned(), v.clone(), DrivetrainOptions::default());
    let (mut ctl, mut ren) = realtime::channel(sr, sound, v);

    let stream = dev
        .build_output_stream(
            &cfg.into(),
            move |out: &mut [f32], _| ren.render(out, ch),
            |e| eprintln!("stream error: {e}"),
            None,
        )
        .expect("build stream");
    stream.play().unwrap();

    let (tx, rx) = mpsc::channel::<String>();
    std::thread::spawn(move || {
        let mut line = String::new();
        while std::io::stdin().read_line(&mut line).is_ok() {
            let _ = tx.send(line.trim().to_string());
            line.clear();
        }
    });
    println!("{engine} in a {vehicle}. 0-9 + Enter = throttle, +/- shift, a = auto, q = quit");
    let dt = 1.0 / 120.0;
    let mut auto = true;
    let mut t = std::time::Instant::now();
    let mut last_print = 0.0;
    let mut clock = 0.0;
    loop {
        while let Ok(cmd) = rx.try_recv() {
            match cmd.as_str() {
                "q" => return,
                "+" => {
                    phys.shift_up();
                }
                "-" => {
                    phys.shift_down();
                }
                "a" => {
                    auto = !auto;
                    phys.set_auto_shift(auto);
                }
                d => {
                    if let Ok(n) = d.parse::<f64>() {
                        phys.set_throttle(n / 9.0);
                    }
                }
            }
        }
        let p = *phys.step(dt);
        ctl.frame(&p, &Inputs::default());
        ctl.poll();
        clock += dt;
        if clock - last_print > 0.5 {
            let s = phys.state();
            println!("{:5.0} rpm  gear {}  {:5.1} km/h  boost {:.2}", s.rpm, s.gear, s.speed_kmh, s.boost);
            last_print = clock;
        }
        // Pace to wall-clock.
        let el = t.elapsed().as_secs_f64();
        if el < dt {
            std::thread::sleep(std::time::Duration::from_secs_f64(dt - el));
        }
        t = std::time::Instant::now();
    }
}
