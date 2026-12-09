use engine_sound::*;

/// Energy at a frequency (Goertzel), normalised.
fn tone(x: &[f32], f: f64, sr: f64) -> f64 {
    let w = 2.0 * std::f64::consts::PI * f / sr;
    let c = 2.0 * w.cos();
    let (mut s1, mut s2) = (0.0, 0.0);
    for &v in x {
        let s = v as f64 + c * s1 - s2;
        s2 = s1;
        s1 = s;
    }
    (s1 * s1 + s2 * s2 - c * s1 * s2).sqrt() / x.len() as f64
}

#[test]
fn every_engine_renders_finite_and_sane_levels() {
    for id in ENGINE_IDS {
        for turbo in [false, true] {
            let mut sim = EngineSim::builtin(48000.0, id, "sports", turbo).unwrap();
            let mut b = vec![0f32; 4800 * 2];
            let mut peak = 0f32;
            let mut ss = 0.0f64;
            let mut n = 0usize;
            for (i, thr) in [0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.4].iter().enumerate() {
                sim.set_throttle(*thr);
                for _ in 0..10 {
                    sim.render(&mut b, 2);
                    assert!(b.iter().all(|x| x.is_finite()), "{id} turbo={turbo} step {i}: NaN/inf");
                    peak = b.iter().fold(peak, |m, &x| m.max(x.abs()));
                    if i > 0 {
                        ss += b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>();
                        n += b.len();
                    }
                }
            }
            let rms_db = 10.0 * (ss / n as f64).log10();
            assert!(peak <= 0.99, "{id}: peak {peak}");
            assert!(rms_db > -45.0 && rms_db < -6.0, "{id} turbo={turbo}: rms {rms_db:.1} dBFS");
        }
    }
}

/// Crank orders: order k = k × rpm/60 Hz. A four-stroke's firing order is cyl/2.
fn order(x: &[f32], rpm: f64, k: f64) -> f64 {
    tone(x, rpm / 60.0 * k, 48000.0)
}

#[test]
fn cross_plane_v8_has_more_half_order_than_flat_plane() {
    // The burble: a cross-plane bank fires at 0/270/540/630°, uneven, which
    // puts energy at the half orders; the flat-plane's banks fire evenly.
    let ex = Mix { exhaust: 1.0, intake: 0.0, transmission: 0.0, turbo: 0.0, transients: 0.0, sub: 0.0 };
    let ratio = |id: &str| {
        let x = fixed(id, 3000.0, 0.5, ex);
        let half: f64 = [0.5, 1.5, 2.5, 3.5].iter().map(|&k| order(&x, 3000.0, k)).sum();
        half / order(&x, 3000.0, 4.0)
    };
    let (cross, flat) = (ratio("v8cross"), ratio("v8flat"));
    assert!(cross > flat * 4.0, "cross {cross:.3} flat {flat:.3}");
}

#[test]
fn firing_order_dominates_and_tracks_rpm() {
    let ex = Mix { exhaust: 1.0, intake: 0.0, transmission: 0.0, turbo: 0.0, transients: 0.0, sub: 0.0 };
    for (id, firing) in [("i4", 2.0), ("i6", 3.0), ("v8flat", 4.0), ("v12", 6.0)] {
        for rpm in [2000.0, 4500.0] {
            let x = fixed(id, rpm, 0.5, ex);
            let on = order(&x, rpm, firing);
            for k in [0.5, 1.0, 1.5, firing - 0.5, firing + 0.5] {
                let off = order(&x, rpm, k);
                assert!(on > 3.0 * off, "{id} @{rpm}: order {firing} {on:.5} vs {k} {off:.5}");
            }
        }
    }
}

#[test]
fn realtime_channel_round_trip_and_rebuild() {
    let sound = SoundConfig::builtin("v8cross").unwrap();
    let v = VehicleProfile::builtin("sports").unwrap();
    let (mut ctl, mut ren) = realtime::channel(48000.0, sound, v.clone());
    let mut phys = Drivetrain::new(EngineProfile::builtin("v8cross").unwrap(), None, v, DrivetrainOptions::default());
    let audio = std::thread::spawn(move || {
        let mut b = vec![0f32; 512 * 2];
        let mut peak = 0f32;
        for _ in 0..400 {
            ren.render(&mut b, 2);
            assert!(b.iter().all(|x| x.is_finite()));
            peak = b.iter().fold(peak, |m, &x| m.max(x.abs()));
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
        peak
    });
    phys.set_throttle(1.0);
    for i in 0..200 {
        let p = *phys.step(1.0 / 60.0);
        ctl.frame(&p, &Inputs::default());
        if i == 60 {
            ctl.set_sound(SoundConfig::builtin("i6").unwrap().with_turbo(true));
        }
        ctl.poll();
        std::thread::sleep(std::time::Duration::from_micros(500));
    }
    let peak = audio.join().unwrap();
    ctl.poll();
    assert!(peak > 0.01, "silent");
    assert!(ctl.audio_time() > 0.0);
}

#[test]
fn telemetry_drive_from_kinematic_host() {
    // A driftmaster-style host: rpm follows wheel speed, gears change instantly.
    let e = EngineProfile::builtin("i6").unwrap();
    let v = VehicleProfile::builtin("sports").unwrap();
    let mut td = TelemetryDrive::new(TelemetryConfig::from_profiles(&e, &v, None));
    let mut synth = EngineSynth::new(48000.0, &SoundConfig::builtin("i6").unwrap(), &v);
    let mut speed = 0.0;
    let mut gear = 1;
    let mut saw = Events::default();
    let mut buf = vec![0f32; 800 * 2];
    let mut prev_overrun = 0.0f64;
    for frame in 0..(60 * 12) {
        let thr = if frame < 60 * 8 { 1.0 } else { 0.0 };
        speed += if thr > 0.5 { 4.0 } else { -1.5 } / 60.0;
        speed = f64::max(speed, 0.0);
        let ratio = v.gear_ratios[gear as usize - 1] * v.final_drive;
        let mut rpm = (speed / v.wheel_radius * ratio * 60.0 / (2.0 * std::f64::consts::PI)).max(e.idle_rpm);
        if rpm > 6500.0 && gear < 6 {
            gear += 1;
            let r2 = v.gear_ratios[gear as usize - 1] * v.final_drive;
            rpm *= r2 / ratio;
        }
        let p = *td.step(&Telemetry { dt: 1.0 / 60.0, rpm, throttle: thr, gear, speed, ..Default::default() });
        saw.cut = saw.cut.max(p.ev.cut);
        saw.engage = saw.engage.max(p.ev.engage);
        saw.lash = saw.lash.max(p.ev.lash);
        saw.shift_done = saw.shift_done.max(p.ev.shift_done);
        prev_overrun = prev_overrun.max(p.overrun);
        synth.update(&p, &Inputs::default());
        synth.render(&mut buf, 2);
        assert!(buf.iter().all(|x| x.is_finite()));
    }
    assert!(gear >= 3);
    assert!(saw.engage > 0.0 && saw.shift_done > 0.0, "{saw:?}");
    assert!(saw.lash > 0.0, "no lash on lift-off");
    assert!(prev_overrun > 0.5);
}

#[cfg(feature = "serde")]
#[test]
fn preset_json_round_trip() {
    let mut s = SoundConfig::builtin("boxer4").unwrap().with_turbo(true);
    s.mix.sub = 0.5;
    let j = s.to_json();
    assert!(j.contains("\"bankB\"") && j.contains("\"pinOffsets\"") && j.contains("\"peakTorqueRpm\""));
    let back = SoundConfig::from_json(&j).unwrap();
    assert_eq!(back.engine, s.engine);
    assert_eq!(back.mix, s.mix);
    // Partial JSON fills from defaults.
    let partial = SoundConfig::from_json(r#"{"volume":0.5,"engine":{"cylinders":4,"redlineRpm":8000}}"#).unwrap();
    assert_eq!(partial.volume, 0.5);
    assert_eq!(partial.engine.redline_rpm, 8000.0);
}

fn fixed(id: &str, rpm: f64, load: f64, mix: Mix) -> Vec<f32> {
    let sr = 48000.0;
    let mut s = SoundConfig::builtin(id).unwrap();
    s.mix = mix;
    s.fx.reverb_mix = 0.0;
    let v = VehicleProfile::builtin("sports").unwrap();
    let mut syn = EngineSynth::new(sr, &s, &v);
    let e = &s.engine;
    let p = Params {
        dt: 1.0 / 60.0,
        rpm,
        f0: rpm / 120.0,
        rpm_norm: (rpm - e.idle_rpm) / (e.redline_rpm - e.idle_rpm),
        throttle: load,
        load,
        torque_sign: 1.0,
        ..Default::default()
    };
    let mut b = vec![0f32; 800];
    for _ in 0..120 {
        syn.update(&p, &Inputs::default());
        syn.render(&mut b, 1);
    }
    let mut out = Vec::new();
    for _ in 0..120 {
        syn.update(&p, &Inputs::default());
        syn.render(&mut b, 1);
        out.extend_from_slice(&b);
    }
    out
}

#[test]
#[ignore]
fn print_fixed_rpm_orders() {
    let only = |e: f64, i: f64, s: f64| Mix { exhaust: e, intake: i, transmission: 0.0, turbo: 0.0, transients: 0.0, sub: s };
    for id in ["v8cross", "v8flat", "i4"] {
        for (name, m) in [("exhaust", only(1.0, 0.0, 0.0)), ("intake", only(0.0, 0.75, 0.0)), ("sub", only(0.0, 0.0, 0.25)), ("all", Mix::default())] {
            let x = fixed(id, 3000.0, 0.5, m);
            let f0 = 3000.0 / 60.0; // crank order 1
            let rms = (x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt();
            let v: Vec<String> = (1..=16).map(|k| format!("{:.1}:{:.4}", k as f64 / 2.0, tone(&x, f0 * k as f64 / 2.0, 48000.0) * 1000.0)).collect(); // label = crank order
            println!("{id:8} {name:8} rms {:6.1}dB  {}", 20.0 * rms.log10(), v.join(" "));
        }
    }
}

#[test]
fn hot_exhaust_crackles_on_lift_and_reports_pops() {
    let mut sim = EngineSim::builtin(48000.0, "v8cross", "sports", false).unwrap();
    let mut b = vec![0f32; 480 * 2];
    let mut pops = Vec::new();
    for _ in 0..4 {
        sim.set_throttle(1.0);
        for _ in 0..600 {
            sim.render(&mut b, 2);
        }
        sim.set_throttle(0.0);
        for _ in 0..300 {
            sim.render(&mut b, 2);
            sim.take_pops(&mut pops);
        }
    }
    assert!(pops.len() >= 3, "only {} pops after four hard pulls", pops.len());
    assert!(pops.iter().all(|p| p.amp > 0.0 && p.time > 0.0));
}
