//! GPU-first 2.5D voxel renderer prototype.
//!
//! Controls: WASD / arrows move, mouse wheel zooms, P toggles pixel snapping,
//! N toggles the normal overlay, F3 toggles the frame graph, F4 toggles the
//! debug panel, `,` / `.` move its focus layer, `[` / `]` rotate the sun, R
//! toggles shadow reception on the tumbling cube, `Z` / `X` sway the trunk of
//! the procedural demo tree (its limbs follow), Esc quits.

mod gpu;

use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use glam::{EulerRot, Quat, Vec2, Vec3};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

use gpu::{DEFAULT_SHADOW_COLUMNS_PER_FRAME, Renderer};
use voxel25d::camera::Camera;
use voxel25d::curves::{CurveNodeId, CurveTree};
use voxel25d::grass::GrassConfig;
use voxel25d::object_defs;
use voxel25d::objects::{Object, ObjectType, ObjectWorld};
use voxel25d::profile::{CSV_HEADER, FrameHistory, FrameSample, FrameStats, slowest};
use voxel25d::projection::Projection;
use voxel25d::sun::{ROTATE_STEP, Sun};
use voxel25d::trees::{self, OakConfig};
use voxel25d::world;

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

/// Builds the procedural demo oak at the chunk centre and returns the tree plus
/// the trunk node and control point that `Z`/`X` sway at runtime.
fn demo_tree(centre: Vec2, scale: f32) -> (CurveTree, CurveNodeId, usize) {
    let base = Vec3::new(
        centre.x,
        centre.y,
        (world::MAX_TERRAIN_HEIGHT as f32) * 0.25,
    );
    let config = OakConfig {
        scale,
        ..OakConfig::default()
    };
    let tree = trees::oak(base, &config);
    let trunk = *tree.roots().first().expect("the oak always has a trunk");
    let demo_point = tree.curve(trunk).map(|curve| curve.len()).unwrap_or(0) / 2;
    (tree, trunk, demo_point)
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

/// Where `--frame-log` writes its CSV rows.
enum FrameLogTarget {
    Stdout,
    File(PathBuf),
}

/// Streams one CSV row per rendered frame and prints a run summary on exit.
///
/// Rows are flushed immediately so an agent run still yields usable data if the
/// process is killed. When the CSV itself is on stdout, the summary moves to
/// stderr so stdout stays machine-parseable.
struct FrameLogger {
    writer: Box<dyn Write>,
    to_stdout: bool,
    samples: Vec<FrameSample>,
    top: usize,
    finished: bool,
}

impl FrameLogger {
    fn new(target: FrameLogTarget, top: usize) -> io::Result<Self> {
        let (writer, to_stdout): (Box<dyn Write>, bool) = match target {
            FrameLogTarget::Stdout => (Box::new(io::stdout()), true),
            FrameLogTarget::File(path) => (Box::new(BufWriter::new(File::create(path)?)), false),
        };
        let mut logger = Self {
            writer,
            to_stdout,
            samples: Vec::new(),
            top: top.max(1),
            finished: false,
        };
        writeln!(logger.writer, "{CSV_HEADER}")?;
        logger.writer.flush()?;
        Ok(logger)
    }

    fn to_stdout(&self) -> bool {
        self.to_stdout
    }

    fn record(&mut self, sample: FrameSample) {
        if self.finished {
            return;
        }
        let index = self.samples.len() as u64;
        self.samples.push(sample);
        if writeln!(self.writer, "{}", sample.csv_row(index)).is_ok() {
            let _ = self.writer.flush();
        }
    }

    fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        let _ = self.writer.flush();

        let stats = FrameStats::from_samples(&self.samples);
        let ranked = slowest(&self.samples, self.top);
        let mut out: Box<dyn Write> = if self.to_stdout {
            Box::new(io::stderr())
        } else {
            Box::new(io::stdout())
        };
        let _ = writeln!(
            out,
            "FRAME-LOG frames={} | dt avg={}us p50={}us p95={}us p99={}us max={}us | render avg={}us p50={}us p95={}us p99={}us max={}us | over16.67ms={} over33.33ms={}",
            stats.frames,
            stats.dt_us.avg,
            stats.dt_us.p50,
            stats.dt_us.p95,
            stats.dt_us.p99,
            stats.dt_us.max,
            stats.render_us.avg,
            stats.render_us.p50,
            stats.render_us.p95,
            stats.render_us.p99,
            stats.render_us.max,
            stats.over_16_67,
            stats.over_33_33,
        );
        for (index, sample) in ranked {
            let shadow_gpu = match sample.shadow_gpu_us {
                Some(us) => format!("{us}us"),
                None => "na".to_string(),
            };
            let _ = writeln!(
                out,
                "SLOW frame={index} dt={}us render={}us sync={}us upload={}us surface={}us encode={}us submit={}us present={}us shadow_cpu={}us shadow_gpu={shadow_gpu} other={}us outside={}us | draws={} opaque/{} transparent/{} curve | instances={} opaque/{} transparent/{} curve | chunks={} loaded/{} visible",
                sample.dt_us,
                sample.render_us,
                sample.sync_us,
                sample.upload_us,
                sample.surface_us,
                sample.encode_us,
                sample.submit_us,
                sample.present_us,
                sample.shadow_cpu_us,
                sample.other_render_us(),
                sample.outside_render_us(),
                sample.opaque_draw_calls,
                sample.transparent_draw_calls,
                sample.curve_draw_calls,
                sample.opaque_instances,
                sample.transparent_instances,
                sample.curve_instances,
                sample.chunks_loaded,
                sample.chunks_visible,
            );
        }
        let _ = out.flush();
    }
}

struct App {
    window: Option<Arc<Window>>,
    renderer: Option<Renderer>,
    camera: Camera,
    projection: Projection,
    objects: ObjectWorld,
    demo_object: usize,
    /// Index of the cuboid demo object that tumbles on all axes.
    spinning_object: usize,
    /// Accumulated seconds driving the tumbling rotation.
    rotation_time: f32,
    curves: CurveTree,
    /// Trunk node swayed by `Z`/`X` at runtime, and the control point to move.
    demo_branch: CurveNodeId,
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
    /// Present with `Fifo` (vsync on) instead of Mailbox/Immediate.
    vsync: bool,
    /// Grass density and patch size.
    grass_config: GrassConfig,
    /// Whether the in-app debug panel is shown.
    show_debug: bool,
    /// Whether the in-app frame-time graph is shown.
    show_graph: bool,
    /// Debug focus layer reported in the panel and adjustable with `,` / `.`.
    layer: u32,
    /// Last `FRAME_HISTORY` samples, drawn by the graph pass.
    frame_history: FrameHistory,
    /// `--frame-log` CSV writer and run accumulator.
    frame_logger: Option<FrameLogger>,
}

impl App {
    #[allow(clippy::too_many_arguments)]
    fn new(
        profile_seconds: Option<f32>,
        window_size: (u32, u32),
        show_normals: bool,
        shadow_budget: u32,
        spin_sun: bool,
        shadow_sync: bool,
        vsync: bool,
        show_graph: bool,
        frame_logger: Option<FrameLogger>,
        tree_scale: f32,
        grass_config: GrassConfig,
    ) -> Self {
        // The world is infinite, so start at the centre of chunk (0, 0).
        let centre = Vec2::new(world::CHUNK_SIZE as f32, world::CHUNK_SIZE as f32) * 0.5;
        let sphere = ObjectType::from_name(object_defs::SPHERE).expect("sphere must be registered");
        let [sphere_w, sphere_h, _] = sphere.dimensions();
        let mut objects = ObjectWorld::new();
        // Keep the sphere clear of the demo tree, which stands at the centre.
        objects.add(Object::new(
            sphere,
            Vec3::new(
                centre.x - 26.0 - (sphere_w / 2) as f32,
                centre.y - (sphere_h / 2) as f32,
                DEMO_SPHERE_BASE_LAYER as f32,
            ),
        ));
        let spinning_object = objects.add(Object::new(
            ObjectType::from_name("cube").expect("cube must be registered"),
            Vec3::new(0.0, 20.0, 64.0),
        ));
        let demo_object = objects.add(Object::new(
            ObjectType::from_name("cylinder").expect("cylinder must be registered"),
            Vec3::new(20.0, 0.0, 64.0),
        ));
        let (curves, demo_branch, demo_curve_point) = demo_tree(centre, tree_scale);
        Self {
            window: None,
            renderer: None,
            camera: Camera::new(centre, 1.0, ZOOM_MIN, ZOOM_MAX),
            projection: Projection::default(),
            objects,
            demo_object,
            spinning_object,
            rotation_time: 0.0,
            curves,
            demo_branch,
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
            vsync,
            grass_config,
            show_debug: true,
            show_graph,
            layer: world::MAX_TERRAIN_HEIGHT,
            frame_history: FrameHistory::new(),
            frame_logger,
        }
    }

    /// Prints the `--frame-log` summary once, on any exit path.
    fn finish_logging(&mut self) {
        if let Some(logger) = &mut self.frame_logger {
            logger.finish();
        }
    }

    fn held(&self, codes: &[KeyCode]) -> bool {
        codes.iter().any(|c| self.keys.contains(c))
    }

    fn update(&mut self, dt: f32) {
        if self.spin_sun {
            self.sun.rotate(dt);
        }
        // Tumble the demo cube around all three axes at different rates, so it
        // visibly travels through pitch, yaw and roll rather than spinning
        // around a single axis.
        self.rotation_time += dt;
        let t = self.rotation_time;
        let rotation = Quat::from_euler(EulerRot::XYZ, t * 0.63, t * 1.07, t * 0.41);
        self.objects.set_rotation(self.spinning_object, rotation);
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
            self.vsync,
            self.grass_config,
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
                            if code == KeyCode::F3 && !event.repeat {
                                self.show_graph = !self.show_graph;
                                if let Some(w) = &self.window {
                                    let mode = if self.show_graph { "on" } else { "off" };
                                    w.set_title(&format!(
                                        "GPU 2.5D voxel renderer - frame graph {mode}"
                                    ));
                                }
                            }
                            if code == KeyCode::F4 && !event.repeat {
                                self.show_debug = !self.show_debug;
                                if let Some(w) = &self.window {
                                    let mode = if self.show_debug { "on" } else { "off" };
                                    w.set_title(&format!(
                                        "GPU 2.5D voxel renderer - debug panel {mode}"
                                    ));
                                }
                            }
                            // Move the debug focus layer reported in the panel.
                            if code == KeyCode::Comma || code == KeyCode::Period {
                                let delta = if code == KeyCode::Period { 1 } else { -1 };
                                self.layer = (self.layer as i32 + delta)
                                    .clamp(0, world::WORLD_LAYERS as i32 - 1)
                                    as u32;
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
                            // Debug toggle: make the tumbling cube ignore
                            // shadows (it still casts them) to compare shading.
                            if code == KeyCode::KeyR
                                && !event.repeat
                                && let Some(receives) =
                                    self.objects.toggle_receives_shadows(self.spinning_object)
                                && let Some(w) = &self.window
                            {
                                let mode = if receives { "on" } else { "off" };
                                w.set_title(&format!(
                                    "GPU 2.5D voxel renderer - cube receives shadows {mode}"
                                ));
                            }
                            // Sway the demo tree's trunk at runtime; every limb
                            // follows because it is attached to the trunk spline.
                            if code == KeyCode::KeyZ || code == KeyCode::KeyX {
                                let delta = if code == KeyCode::KeyZ { 1.0 } else { -1.0 };
                                self.curves.translate_point(
                                    self.demo_branch,
                                    self.demo_curve_point,
                                    Vec3::new(delta * 1.5, 0.0, 0.0),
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
                let dt_us = (dt as f64 * 1_000_000.0).round() as u64;
                self.update(dt);

                let mut frame = None;
                if let Some(r) = &mut self.renderer {
                    let submitted = r.render(
                        &self.camera,
                        &self.projection,
                        self.snap,
                        self.fps.round() as u32,
                        self.show_normals,
                        self.sun.direction(),
                        &self.objects,
                        &mut self.curves,
                        &self.frame_history,
                        self.show_debug,
                        self.show_graph,
                        self.layer,
                    );
                    let (loaded, visible, profile) = r.profile_stats();
                    frame = Some((submitted, r.viewport(), loaded, visible, profile));
                }

                if let Some((submitted, viewport, loaded, visible, profile)) = frame {
                    // A surface failure returns before presenting; it is not a
                    // rendered frame, so it must not produce a CSV row.
                    if submitted {
                        let sample = profile.frame_sample(dt_us, loaded, visible);
                        self.frame_history.push(sample);
                        if let Some(logger) = &mut self.frame_logger {
                            logger.record(sample);
                        }
                    }

                    if let Some(profiler) = &mut self.profiler
                        && let Some(average_fps) = profiler.sample(dt)
                    {
                        let line = format!(
                            "PROFILE {}x{} | {:.1} fps | mode={} latency={} | render={}us sync={}us upload={}us surface={}us encode={}us submit={}us present={}us graph={}us | chunks={} loaded/{} visible | draws={} opaque/{} transparent/{} curve | instances={} opaque/{} transparent/{} curve budget | shadow cpu={}us gpu={}us gpu_total={}us batches={} cols={} left={} stage={} jobs={}",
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
                            profile.graph_us,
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
                        // Keep stdout parseable when the CSV itself is on stdout.
                        if self
                            .frame_logger
                            .as_ref()
                            .is_some_and(FrameLogger::to_stdout)
                        {
                            eprintln!("{line}");
                        } else {
                            println!("{line}");
                        }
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
    let mut vsync = false;
    let mut show_graph = false;
    let mut frame_log: Option<FrameLogTarget> = None;
    let mut frame_top = 5usize;
    let mut tree_scale = 3.0f32;
    let mut grass_config = GrassConfig::default();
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
        } else if arg == "--vsync" {
            vsync = true;
        } else if arg == "--frame-graph" {
            show_graph = true;
        } else if arg == "--frame-log" {
            frame_log = Some(FrameLogTarget::Stdout);
        } else if let Some(value) = arg.strip_prefix("--frame-log=") {
            if value.is_empty() {
                eprintln!("--frame-log needs a file path");
                std::process::exit(2);
            }
            frame_log = Some(FrameLogTarget::File(PathBuf::from(value)));
        } else if let Some(value) = arg.strip_prefix("--frame-top=") {
            match value.parse::<usize>() {
                Ok(value) if value > 0 => frame_top = value,
                _ => {
                    eprintln!("invalid --frame-top: {value}");
                    std::process::exit(2);
                }
            }
        } else if let Some(value) = arg.strip_prefix("--shadow-budget=") {
            match value.parse::<u32>() {
                Ok(value) => shadow_budget = value,
                _ => {
                    eprintln!("invalid --shadow-budget: {value}");
                    std::process::exit(2);
                }
            }
        } else if let Some(value) = arg.strip_prefix("--tree-scale=") {
            match value.parse::<f32>() {
                Ok(value) if value.is_finite() && value > 0.0 => tree_scale = value,
                _ => {
                    eprintln!("invalid --tree-scale: {value}");
                    std::process::exit(2);
                }
            }
        } else if let Some(value) = arg.strip_prefix("--grass-density=") {
            match value.parse::<f32>() {
                Ok(value) if value.is_finite() && (0.0..=1.0).contains(&value) => {
                    grass_config.density = value;
                }
                _ => {
                    eprintln!("invalid --grass-density: {value}");
                    std::process::exit(2);
                }
            }
        } else if let Some(value) = arg.strip_prefix("--grass-patch=") {
            match value.parse::<u32>() {
                Ok(value) if value > 0 => grass_config.patch_size = value,
                _ => {
                    eprintln!("invalid --grass-patch: {value}");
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
    let frame_logger = match frame_log {
        Some(target) => match FrameLogger::new(target, frame_top) {
            Ok(logger) => Some(logger),
            Err(e) => {
                eprintln!("failed to open --frame-log output: {e}");
                std::process::exit(2);
            }
        },
        None => None,
    };
    let mut app = App::new(
        profile_seconds,
        (width, height),
        show_normals,
        shadow_budget,
        spin_sun,
        shadow_sync,
        vsync,
        show_graph,
        frame_logger,
        tree_scale,
        grass_config,
    );
    let run_result = event_loop.run_app(&mut app);
    // Print the frame-log summary on every exit path, including Esc/close.
    app.finish_logging();
    if let Err(e) = run_result {
        eprintln!("event loop error: {e}");
        std::process::exit(1);
    }
}
