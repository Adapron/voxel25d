//! GPU-first 2.5D voxel renderer prototype.
//!
//! Controls: WASD / arrows move, mouse wheel zooms, P toggles pixel snapping,
//! N toggles the normal overlay, `[` / `]` rotate the sun, Esc quits.

mod gpu;

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use glam::{Vec2, Vec3};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use gpu::{DEFAULT_SHADOW_COLUMNS_PER_FRAME, Renderer};
use voxel25d::camera::Camera;
use voxel25d::curves::{Curve, CurvePoint, CurveWorld};
use voxel25d::object_defs;
use voxel25d::objects::{Object, ObjectType, ObjectWorld};
use voxel25d::projection::Projection;
use voxel25d::sun::{ROTATE_STEP, Sun};
use voxel25d::world::{self, Material};

/// Camera speed in voxels per second at zoom 1.
const MOVE_SPEED: f32 = 30.0;
/// Zoom multiplier per mouse-wheel notch.
const ZOOM_STEP: f32 = 1.1;
const ZOOM_MIN: f32 = 0.4;
const ZOOM_MAX: f32 = 4.0;
/// Approximate pixels per scroll notch on touchpads.
const PIXELS_PER_NOTCH: f32 = 40.0;
/// Base layer of the demo sphere. Above `MAX_TERRAIN_HEIGHT`, so it starts
/// floating and `Q` can lower it into the terrain to show depth occlusion.
const DEMO_SPHERE_BASE_LAYER: u32 = 64;

/// Builds the demo curves and returns the world plus the index of the curve whose
/// middle control point `Z`/`X` move at runtime.
fn demo_curves(centre: Vec2) -> (CurveWorld, usize) {
    // A rising helix whose control points alternate materials and widths, so
    // each voxel takes the nearest control point's material and the width lerps
    // along the curve.
    let materials = [Material::Orb, Material::Stone, Material::Grass];
    let mut helix = Vec::with_capacity(14);
    for i in 0..14 {
        let t = i as f32 / 13.0;
        let angle = t * std::f32::consts::TAU * 2.0;
        let radius = 11.0 + 3.0 * (t * std::f32::consts::TAU).sin();
        let width = 0.5 + 3.0 * (0.5 + 0.5 * (t * std::f32::consts::TAU).sin());
        helix.push(
            CurvePoint::new(
                Vec3::new(
                    centre.x + radius * angle.cos(),
                    centre.y + radius * angle.sin(),
                    46.0 + t * 46.0,
                ),
                materials[i % materials.len()],
            )
            .with_width(width),
        );
    }

    // A sweeping arc off to one side that tapers from thin to thick.
    let arc = (0..7)
        .map(|i| {
            let t = i as f32 / 6.0;
            let angle = std::f32::consts::PI * (0.15 + 0.7 * t);
            CurvePoint::new(
                Vec3::new(
                    centre.x + 16.0 + 14.0 * angle.cos(),
                    centre.y + 16.0 + 14.0 * angle.sin(),
                    34.0 + 8.0 * (t * std::f32::consts::TAU).sin(),
                ),
                Material::Grass,
            )
            .with_width(0.5 + 3.5 * t)
        })
        .collect();

    let mut curves = CurveWorld::new();
    let demo = curves.add(Curve::new(helix));
    curves.add(Curve::new(arc));
    (curves, demo)
}

struct FrameProfiler {
    seconds: f32,
    started: Instant,
    frames: u32,
    total_secs: f32,
}

impl FrameProfiler {
    fn new(seconds: f32) -> Self {
        Self {
            seconds,
            started: Instant::now(),
            frames: 0,
            total_secs: 0.0,
        }
    }

    fn sample(&mut self, dt: f32) -> Option<f32> {
        self.frames = self.frames.saturating_add(1);
        self.total_secs += dt;
        let elapsed = self.started.elapsed().as_secs_f32();
        (elapsed >= self.seconds).then_some(self.frames as f32 / elapsed)
    }
}

struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    camera: Camera,
    projection: Projection,
    objects: ObjectWorld,
    demo_object: usize,
    curves: CurveWorld,
    demo_curve: usize,
    demo_curve_point: usize,
    snap: bool,
    show_normals: bool,
    sun: Sun,
    keys: HashSet<KeyCode>,
    last_frame: Instant,
    fps: f32,
    profiler: Option<FrameProfiler>,
    window_size: (u32, u32),
    /// Columns of incremental shadow work allowed per frame (`0` = unlimited).
    shadow_budget: u32,
    /// Continuously rotates the sun, keeping shadow rebuilds in flight. Used to
    /// profile the incremental update path under a steady workload.
    spin_sun: bool,
    /// Drain the queue around each shadow batch to measure its GPU duration.
    shadow_sync: bool,
}

impl App {
    fn new(
        profile_seconds: Option<f32>,
        window_size: (u32, u32),
        show_normals: bool,
        shadow_budget: u32,
        spin_sun: bool,
        shadow_sync: bool,
    ) -> Self {
        // The world is infinite, so start at the centre of chunk (0, 0).
        let centre = Vec2::new(world::CHUNK_SIZE as f32, world::CHUNK_SIZE as f32) * 0.5;
        let sphere = ObjectType::from_name(object_defs::SPHERE).expect("sphere must be registered");
        let [sphere_w, sphere_h, _] = sphere.dimensions();
        let mut objects = ObjectWorld::new();
        objects.add(Object::new(
            sphere,
            Vec3::new(
                centre.x - (sphere_w / 2) as f32,
                centre.y - (sphere_h / 2) as f32,
                DEMO_SPHERE_BASE_LAYER as f32,
            ),
        ));
        objects.add(Object::new(
            ObjectType::from_name("cube").expect("cube must be registered"),
            Vec3::new(0.0, 20.0, 64.0),
        ));
        let demo_object = objects.add(Object::new(
            ObjectType::from_name("cylinder").expect("cylinder must be registered"),
            Vec3::new(20.0, 0.0, 64.0),
        ));
        let (curves, demo_curve) = demo_curves(centre);
        let demo_curve_point = curves
            .curves()
            .get(demo_curve)
            .map(|curve| curve.len() / 2)
            .unwrap_or(0);
        Self {
            window: None,
            renderer: None,
            camera: Camera::new(centre, 1.0, ZOOM_MIN, ZOOM_MAX),
            projection: Projection::default(),
            objects,
            demo_object,
            curves,
            demo_curve,
            demo_curve_point,
            snap: true,
            show_normals,
            sun: Sun::default(),
            keys: HashSet::new(),
            last_frame: Instant::now(),
            fps: 60.0,
            profiler: profile_seconds.map(FrameProfiler::new),
            window_size,
            shadow_budget,
            spin_sun,
            shadow_sync,
        }
    }

    fn held(&self, codes: &[KeyCode]) -> bool {
        codes.iter().any(|c| self.keys.contains(c))
    }

    fn update(&mut self, dt: f32) {
        if self.spin_sun {
            self.sun.rotate(dt);
        }
        let mut dir = Vec2::ZERO;
        if self.held(&[KeyCode::KeyW, KeyCode::ArrowUp]) {
            dir.y -= 1.0; // world +y is screen down
        }
        if self.held(&[KeyCode::KeyS, KeyCode::ArrowDown]) {
            dir.y += 1.0;
        }
        if self.held(&[KeyCode::KeyA, KeyCode::ArrowLeft]) {
            dir.x -= 1.0;
        }
        if self.held(&[KeyCode::KeyD, KeyCode::ArrowRight]) {
            dir.x += 1.0;
        }
        if dir != Vec2::ZERO {
            // Constant on-screen speed regardless of zoom.
            self.camera
                .translate(dir.normalize() * MOVE_SPEED * dt / self.camera.zoom());
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title("GPU 2.5D voxel renderer")
            .with_inner_size(LogicalSize::new(
                self.window_size.0 as f64,
                self.window_size.1 as f64,
            ));
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                eprintln!("failed to create window: {e}");
                event_loop.exit();
                return;
            }
        };
        match pollster::block_on(Renderer::new(
            window.clone(),
            self.shadow_budget,
            self.shadow_sync,
        )) {
            Ok(r) => self.renderer = Some(r),
            Err(e) => {
                eprintln!("failed to initialise GPU: {e}");
                event_loop.exit();
                return;
            }
        }
        self.window = Some(window);
        self.last_frame = Instant::now();
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(r) = &mut self.renderer {
                    r.resize(size.width, size.height);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match event.state {
                        ElementState::Pressed => {
                            if code == KeyCode::Escape {
                                event_loop.exit();
                            }
                            if code == KeyCode::KeyP && !event.repeat {
                                self.snap = !self.snap;
                                if let Some(w) = &self.window {
                                    let mode = if self.snap { "on" } else { "off" };
                                    w.set_title(&format!(
                                        "GPU 2.5D voxel renderer - pixel snapping {mode}"
                                    ));
                                }
                            }
                            if code == KeyCode::KeyN && !event.repeat {
                                self.show_normals = !self.show_normals;
                                if let Some(w) = &self.window {
                                    let mode = if self.show_normals { "on" } else { "off" };
                                    w.set_title(&format!(
                                        "GPU 2.5D voxel renderer - normal overlay {mode}"
                                    ));
                                }
                            }
                            // Holding either key sweeps the sun around +z.
                            if code == KeyCode::BracketLeft {
                                self.sun.rotate(ROTATE_STEP);
                            }
                            if code == KeyCode::BracketRight {
                                self.sun.rotate(-ROTATE_STEP);
                            }
                            if code == KeyCode::KeyE || code == KeyCode::KeyQ {
                                let delta = if code == KeyCode::KeyE { 1 } else { -1 };
                                self.objects.nudge_layer(self.demo_object, delta);
                            }
                            // Mutate a demo curve control point at runtime; the
                            // renderer re-rasterises it on the next frame.
                            if code == KeyCode::KeyZ || code == KeyCode::KeyX {
                                let delta = if code == KeyCode::KeyZ { 1.0 } else { -1.0 };
                                self.curves.translate_point(
                                    self.demo_curve,
                                    self.demo_curve_point,
                                    Vec3::new(0.0, 0.0, delta * 2.0),
                                );
                            }
                            self.keys.insert(code);
                        }
                        ElementState::Released => {
                            self.keys.remove(&code);
                        }
                    }
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let notches = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / PIXELS_PER_NOTCH,
                };
                self.camera.zoom_by(ZOOM_STEP.powf(notches));
            }
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = (now - self.last_frame).as_secs_f32().min(0.1);
                self.last_frame = now;
                let instant_fps = if dt > 0.0 { 1.0 / dt } else { self.fps };
                self.fps = (self.fps * 0.9 + instant_fps.clamp(0.0, 999.0) * 0.1).min(999.0);
                self.update(dt);
                if let Some(r) = &mut self.renderer {
                    r.render(
                        &self.camera,
                        &self.projection,
                        self.snap,
                        self.fps.round() as u32,
                        self.show_normals,
                        self.sun.direction(),
                        &self.objects,
                        &mut self.curves,
                    );
                    if let Some(profiler) = &mut self.profiler
                        && let Some(average_fps) = profiler.sample(dt)
                    {
                        let viewport = r.viewport();
                        let (loaded, visible, profile) = r.profile_stats();
                        println!(
                            "PROFILE {}x{} | {:.1} fps | mode={} latency={} | render={}us sync={}us upload={}us surface={}us encode={}us submit={}us present={}us | chunks={} loaded/{} visible | draws={} opaque/{} transparent/{} curve | instances={} opaque/{} transparent/{} curve voxels | shadow cpu={}us gpu={}us gpu_total={}us batches={} cols={} left={} stage={} jobs={}",
                            viewport.x as u32,
                            viewport.y as u32,
                            average_fps,
                            profile.present_mode,
                            profile.frame_latency,
                            profile.render_us,
                            profile.sync_us,
                            profile.upload_us,
                            profile.surface_us,
                            profile.encoding_us,
                            profile.submit_us,
                            profile.present_us,
                            loaded,
                            visible,
                            profile.opaque_draw_calls,
                            profile.transparent_draw_calls,
                            profile.curve_draw_calls,
                            profile.opaque_instances,
                            profile.transparent_instances,
                            profile.curve_instances,
                            profile.shadow_batch_us,
                            profile.shadow_gpu_us,
                            profile.shadow_gpu_total_us,
                            profile.shadow_batches,
                            profile.shadow_columns,
                            profile.shadow_remaining_columns,
                            profile.shadow_stage,
                            profile.shadow_completed_jobs,
                        );
                        event_loop.exit();
                    }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }
}

fn main() {
    let mut profile_seconds = None;
    let mut width = 1280u32;
    let mut height = 720u32;
    let mut show_normals = false;
    let mut shadow_budget = DEFAULT_SHADOW_COLUMNS_PER_FRAME;
    let mut spin_sun = false;
    let mut shadow_sync = false;
    let args = std::env::args().skip(1);
    for arg in args {
        if let Some(value) = arg.strip_prefix("--profile=") {
            match value.parse::<f32>() {
                Ok(seconds) if seconds > 0.0 => profile_seconds = Some(seconds),
                _ => {
                    eprintln!("invalid --profile duration: {value}");
                    std::process::exit(2);
                }
            }
        } else if arg == "--normals" {
            show_normals = true;
        } else if let Some(value) = arg.strip_prefix("--width=") {
            match value.parse::<u32>() {
                Ok(value) if value > 0 => width = value,
                _ => {
                    eprintln!("invalid --width: {value}");
                    std::process::exit(2);
                }
            }
        } else if let Some(value) = arg.strip_prefix("--height=") {
            match value.parse::<u32>() {
                Ok(value) if value > 0 => height = value,
                _ => {
                    eprintln!("invalid --height: {value}");
                    std::process::exit(2);
                }
            }
        } else if arg == "--spin-sun" {
            spin_sun = true;
        } else if arg == "--shadow-sync" {
            shadow_sync = true;
        } else if let Some(value) = arg.strip_prefix("--shadow-budget=") {
            match value.parse::<u32>() {
                Ok(value) => shadow_budget = value,
                _ => {
                    eprintln!("invalid --shadow-budget: {value}");
                    std::process::exit(2);
                }
            }
        } else {
            eprintln!("unknown argument: {arg}");
            std::process::exit(2);
        }
    }

    let event_loop = match EventLoop::new() {
        Ok(l) => l,
        Err(e) => {
            eprintln!("failed to create event loop: {e}");
            std::process::exit(1);
        }
    };
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new(
        profile_seconds,
        (width, height),
        show_normals,
        shadow_budget,
        spin_sun,
        shadow_sync,
    );
    if let Err(e) = event_loop.run_app(&mut app) {
        eprintln!("event loop error: {e}");
        std::process::exit(1);
    }
}
