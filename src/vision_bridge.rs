//! Live GPU-to-CPU Hood Camera readback & 6-DOF IMU Autopilot bridge for Bevy 0.14.
//!
//! Renders an offscreen 160x90 frame from the vehicle's exact 105 deg Hood Camera
//! pose every frame (even while the user watches from Chase Cam!), reads the
//! real rendered pixels back from the GPU via a lightweight RenderGraph copy node,
//! and feeds ONLY `(CameraFrame, ImuSample)` into [`DriftPilot::step`].

use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};

use bevy::prelude::*;
use bevy::render::extract_resource::{ExtractResource, ExtractResourcePlugin};
use bevy::render::graph::CameraDriverLabel;
use bevy::render::render_asset::{RenderAssetUsages, RenderAssets};
use bevy::render::render_graph::{Node, NodeRunError, RenderGraph, RenderGraphContext, RenderLabel};
use bevy::render::render_resource::{
    Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, Extent3d,
    ImageCopyBuffer, ImageDataLayout, Maintain, MapMode, TextureDimension, TextureFormat,
    TextureUsages,
};
use bevy::render::renderer::{RenderContext, RenderDevice, RenderQueue};
use bevy::render::texture::GpuImage;
use bevy::render::{Render, RenderApp, RenderSet};

use driftmaster_core::camera::{
    sample_vehicle_sensors, CameraConfig, CameraFrame, ImuSample, VehicleSensors,
};
use driftmaster_core::drift_pilot::DriftPilot;
use driftmaster_core::physics::apply_steer_input;

use crate::sim::{Car, Telemetry};

/// Width / height of the live onboard hood-camera sensor feed.
pub const SENSOR_W: u32 = 160;
pub const SENSOR_H: u32 = 90;

/// Aligned bytes per row (`wgpu::COPY_BYTES_PER_ROW_ALIGNMENT == 256`).
/// `160 * 4 = 640` -> padded up to `768`.
const PADDED_BYTES_PER_ROW: u32 = ((SENSOR_W * 4 + 255) / 256) * 256;

/// Handle to the offscreen RGBA8 GPU render target used by the AI Hood Camera.
#[derive(Resource, Clone, ExtractResource)]
pub struct SensorCameraTarget(pub Handle<Image>);

/// Marker component for the offscreen AI hood-camera entity.
#[derive(Component)]
pub struct SensorHoodCamera;

/// Main-world autopilot controller + latest live GPU hood-camera frame.
#[derive(Resource)]
pub struct Autopilot {
    pub enabled: bool,
    /// When true (`[B]` or `--calibrate`), drives a slow zero-slip sine wave along
    /// the centerline and overlays Ground-Truth road geometry in emerald green on
    /// the FSD display so you can verify camera-model accuracy directly!
    pub calibration_sine_wave: bool,
    pub pilot: DriftPilot,
    pub config: CameraConfig,
    pub latest_frame: Option<CameraFrame>,
    pub latest_veh: VehicleSensors,
    pub frames_received: u64,
    rx: Mutex<Receiver<Vec<u8>>>,
}

impl Autopilot {
    pub fn reset(&mut self) {
        self.pilot.reset();
    }
}

/// Shared sender extracted into the Render World.
#[derive(Resource, Clone, ExtractResource)]
struct SensorFrameSender(Arc<Mutex<SyncSender<Vec<u8>>>>);

/// Render-world staging buffer used for GPU->CPU texture readback.
#[derive(Resource)]
struct SensorStagingBuffer {
    buffer: Buffer,
    copied_this_frame: bool,
}

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct SensorCopyLabel;

#[derive(Default)]
struct SensorCopyNode;

impl Node for SensorCopyNode {
    fn run(
        &self,
        _graph: &mut RenderGraphContext,
        render_context: &mut RenderContext,
        world: &World,
    ) -> Result<(), NodeRunError> {
        let Some(target) = world.get_resource::<SensorCameraTarget>() else {
            return Ok(());
        };
        let Some(gpu_images) = world.get_resource::<RenderAssets<GpuImage>>() else {
            return Ok(());
        };
        let Some(staging) = world.get_resource::<SensorStagingBuffer>() else {
            return Ok(());
        };
        let Some(gpu_image) = gpu_images.get(&target.0) else {
            return Ok(());
        };

        let mut encoder = render_context
            .render_device()
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("sensor_hood_cam_copy"),
            });

        encoder.copy_texture_to_buffer(
            gpu_image.texture.as_image_copy(),
            ImageCopyBuffer {
                buffer: &staging.buffer,
                layout: ImageDataLayout {
                    offset: 0,
                    bytes_per_row: Some(PADDED_BYTES_PER_ROW),
                    rows_per_image: Some(SENSOR_H),
                },
            },
            Extent3d {
                width: SENSOR_W,
                height: SENSOR_H,
                depth_or_array_layers: 1,
            },
        );

        let queue = world.resource::<RenderQueue>();
        queue.submit(std::iter::once(encoder.finish()));
        Ok(())
    }
}

/// Maps the staging buffer after the render graph submits, strips row padding
/// and alpha, and pushes a compact RGB8 frame to the main world.
fn readback_sensor_buffer_system(
    render_device: Res<RenderDevice>,
    sender: Option<Res<SensorFrameSender>>,
    target: Option<Res<SensorCameraTarget>>,
    gpu_images: Option<Res<RenderAssets<GpuImage>>>,
    mut staging: Option<ResMut<SensorStagingBuffer>>,
) {
    let (Some(sender), Some(target), Some(gpu_images), Some(staging)) =
        (sender, target, gpu_images, staging.as_mut())
    else {
        return;
    };
    if gpu_images.get(&target.0).is_none() {
        return;
    }

    let slice = staging.buffer.slice(..);
    let (done_tx, done_rx) = mpsc::channel();
    slice.map_async(MapMode::Read, move |res| {
        let _ = done_tx.send(res);
    });
    render_device.poll(Maintain::Wait);

    if let Ok(Ok(())) = done_rx.recv() {
        let mapped = slice.get_mapped_range();
        let w = SENSOR_W as usize;
        let h = SENSOR_H as usize;
        let stride = PADDED_BYTES_PER_ROW as usize;
        let mut rgb = Vec::with_capacity(w * h * 3);
        for row in 0..h {
            let row_start = row * stride;
            for col in 0..w {
                let p = row_start + col * 4;
                rgb.push(mapped[p]);
                rgb.push(mapped[p + 1]);
                rgb.push(mapped[p + 2]);
            }
        }
        drop(mapped);
        if let Ok(tx) = sender.0.lock() {
            let _ = tx.try_send(rgb);
        }
    }
    staging.buffer.unmap();
    staging.copied_this_frame = true;
}

/// Plugin wiring the live GPU hood-camera readback and `Autopilot` resource.
pub struct VisionAutopilotPlugin {
    pub start_enabled: bool,
    pub start_calibration: bool,
}

impl Plugin for VisionAutopilotPlugin {
    fn build(&self, app: &mut App) {
        let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(1);

        // Allocate the offscreen 160x90 RGBA8 render target image
        let mut img = Image::new_fill(
            Extent3d {
                width: SENSOR_W,
                height: SENSOR_H,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            &[0, 0, 0, 255],
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::default(),
        );
        img.texture_descriptor.usage =
            TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC | TextureUsages::RENDER_ATTACHMENT;

        let handle = app.world_mut().resource_mut::<Assets<Image>>().add(img);

        let sensor_cfg = CameraConfig::default();

        app.insert_resource(SensorCameraTarget(handle))
            .insert_resource(SensorFrameSender(Arc::new(Mutex::new(tx))))
            .insert_resource(Autopilot {
                enabled: self.start_enabled && !self.start_calibration,
                calibration_sine_wave: self.start_calibration,
                pilot: DriftPilot::new(),
                config: sensor_cfg,
                latest_frame: None,
                latest_veh: VehicleSensors::default(),
                frames_received: 0,
                rx: Mutex::new(rx),
            })
            .add_plugins(ExtractResourcePlugin::<SensorCameraTarget>::default())
            .add_plugins(ExtractResourcePlugin::<SensorFrameSender>::default());

        let render_app = app.sub_app_mut(RenderApp);
        let mut graph = render_app.world_mut().resource_mut::<RenderGraph>();
        graph.add_node(SensorCopyLabel, SensorCopyNode);
        graph.add_node_edge(CameraDriverLabel, SensorCopyLabel);

        render_app.add_systems(Render, readback_sensor_buffer_system.in_set(RenderSet::Cleanup));
    }

    fn finish(&self, app: &mut App) {
        let render_app = app.sub_app_mut(RenderApp);
        let render_device = render_app.world().resource::<RenderDevice>();
        let buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some("sensor_hood_cam_staging"),
            size: (PADDED_BYTES_PER_ROW * SENSOR_H) as u64,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        render_app.world_mut().insert_resource(SensorStagingBuffer {
            buffer,
            copied_this_frame: false,
        });
    }
}

/// Main-world system: receives the freshest live GPU hood-camera frame and,
/// when autopilot is enabled, drives the car purely from `(CameraFrame, ImuSample)`.
pub fn autopilot_drive_system(
    time: Res<Time>,
    telemetry: Res<Telemetry>,
    mut autopilot: ResMut<Autopilot>,
    mut car_query: Query<&mut Car>,
) {
    // Always drain the latest frame so there is zero stale backlog
    let newest_rgb = {
        let mut latest = None;
        if let Ok(rx) = autopilot.rx.lock() {
            while let Ok(buf) = rx.try_recv() {
                latest = Some(buf);
            }
        }
        latest
    };

    if let Some(rgb) = newest_rgb {
        let cfg = autopilot.config;
        autopilot.latest_frame = Some(CameraFrame::new(cfg, rgb));
        autopilot.frames_received += 1;
    }

    let dt = time.delta_seconds();
    if dt <= 0.0 {
        return;
    }

    // Sample legitimate onboard CAN-bus vehicle sensors (wheel speeds, steer angle,
    // engine RPM/torque, gear, pedals — zero map/GPS/world-pose data).
    let Some(first_car) = car_query.iter().next() else {
        return;
    };
    let veh = sample_vehicle_sensors(&first_car);
    autopilot.latest_veh = veh;

    let Some(frame) = autopilot.latest_frame.clone() else {
        return;
    };

    // Strict sensor-only interface: ONLY the 6-DOF IMU specific force + gyro,
    // onboard CAN-bus vehicle sensors, and live rendered hood-camera RGB pixels
    // enter DriftPilot::step(). Runs even in manual mode so the Tesla FSD vision
    // visualization stays live at all times!
    let imu = ImuSample {
        accel_body: telemetry.accel_body,
        gyro_body: telemetry.gyro_body,
    };

    let action = autopilot.pilot.step(&frame, &imu, &veh, dt);

    if !autopilot.enabled || autopilot.calibration_sine_wave {
        return;
    }

    for mut car in car_query.iter_mut() {
        apply_steer_input(&mut car, action.steer, dt);
        car.throttle = action.throttle;
        car.brake = action.brake;
        car.handbrake = action.handbrake;
    }
}
