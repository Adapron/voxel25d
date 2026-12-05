//! Reusable monospace text renderer.
//!
//! The bundled `DejaVuSansMono` face is baked once into a single-channel glyph
//! atlas. Each frame the caller supplies a retained list of [`TextLine`]s and an
//! optional [`TextPanel`]; the CPU lays them out into one quad per glyph and
//! uploads a small instance buffer. `text.wgsl` draws the panel first and the
//! glyphs over it in one render pass.
//!
//! Layout is pure arithmetic in [`layout_lines`], so it is unit-tested without a
//! GPU. Placement and clipping use the real viewport; nothing assumes 1280x720.
//! The upload is skipped when neither the content nor the viewport changed.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use ab_glyph::{Font, FontRef, PxScale, ScaleFont};
use glam::Vec2;

use super::pipelines::Pipelines;
use super::types::{GlyphInstance, TextParams};

/// Font size in pixels at `scale == 1.0`.
const BASE_FONT_PX: f32 = 28.0;
/// Padding around each glyph inside its atlas cell.
const CELL_PADDING: u32 = 2;
/// Number of glyph columns in the atlas.
const ATLAS_COLUMNS: u32 = 12;
const FIRST_CHAR: u32 = 32;
const LAST_CHAR: u32 = 126;
const GLYPH_COUNT: usize = (LAST_CHAR - FIRST_CHAR + 1) as usize;
const FALLBACK_CHAR: char = '?';

/// One retained line of text. `position` is the top-left of the line box in
/// screen pixels; `scale` multiplies `BASE_FONT_PX`; `clip` is
/// `(x0, y0, x1, y1)` and discards fragments outside the owning panel.
#[derive(Clone, Debug, PartialEq)]
pub struct TextLine {
    pub position: Vec2,
    pub scale: f32,
    pub color: [f32; 4],
    pub clip: [f32; 4],
    pub text: String,
}

impl TextLine {
    pub fn new(position: Vec2, scale: f32, color: [f32; 4], text: impl Into<String>) -> Self {
        Self {
            position,
            scale,
            color,
            clip: [0.0, 0.0, f32::INFINITY, f32::INFINITY],
            text: text.into(),
        }
    }

    pub fn with_clip(mut self, clip: [f32; 4]) -> Self {
        self.clip = clip;
        self
    }
}

/// A translucent panel drawn behind a group of lines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TextPanel {
    pub origin: [f32; 2],
    pub size: [f32; 2],
    pub color: [f32; 4],
}

impl TextPanel {
    pub fn clip(&self) -> [f32; 4] {
        [
            self.origin[0],
            self.origin[1],
            self.origin[0] + self.size[0],
            self.origin[1] + self.size[1],
        ]
    }
}

/// Which parts of the shared text pass to draw this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextFrameInfo {
    pub visible: bool,
    pub has_panel: bool,
    pub instances: u32,
}

#[derive(Clone, Copy, Debug)]
struct GlyphMetrics {
    uv_min: [f32; 2],
    uv_max: [f32; 2],
    /// Bitmap size at the base font size.
    size: [f32; 2],
    /// Bitmap top-left relative to the pen baseline, at the base font size.
    offset: [f32; 2],
    advance: f32,
}

#[derive(Clone, Debug)]
struct FontMetrics {
    glyphs: Vec<GlyphMetrics>,
    fallback: usize,
    ascent: f32,
    descent: f32,
    line_gap: f32,
}

impl FontMetrics {
    fn glyph(&self, ch: char) -> &GlyphMetrics {
        let code = ch as u32;
        let index = if (FIRST_CHAR..=LAST_CHAR).contains(&code) {
            (code - FIRST_CHAR) as usize
        } else {
            self.fallback
        };
        &self.glyphs[index]
    }

    fn line_height(&self, scale: f32) -> f32 {
        (self.ascent - self.descent + self.line_gap) * scale
    }

    /// Advance width of one character. The face is monospace, so any glyph works.
    fn advance(&self, scale: f32) -> f32 {
        self.glyph('M').advance * scale
    }
}

/// Lays out retained lines into one quad per visible glyph. Pure, so it can be
/// tested without a GPU.
fn layout_lines(lines: &[TextLine], metrics: &FontMetrics) -> Vec<GlyphInstance> {
    let mut out = Vec::new();
    for line in lines {
        let scale = line.scale;
        if !scale.is_finite() || scale <= 0.0 {
            continue;
        }
        let baseline = line.position.y + metrics.ascent * scale;
        let mut pen = line.position.x;
        for ch in line.text.chars() {
            let glyph = metrics.glyph(ch);
            if glyph.size[0] > 0.0 && glyph.size[1] > 0.0 {
                out.push(GlyphInstance {
                    pos: [
                        pen + glyph.offset[0] * scale,
                        baseline + glyph.offset[1] * scale,
                    ],
                    size: [glyph.size[0] * scale, glyph.size[1] * scale],
                    uv_min: glyph.uv_min,
                    uv_max: glyph.uv_max,
                    color: line.color,
                    clip: line.clip,
                });
            }
            pen += glyph.advance * scale;
        }
    }
    out
}

/// Bakes the bundled face into a single-channel atlas and returns the metrics
/// needed to lay text out.
fn bake_atlas(device: &wgpu::Device, queue: &wgpu::Queue) -> (wgpu::Texture, FontMetrics) {
    let font = FontRef::try_from_slice(include_bytes!("../../assets/DejaVuSansMono.ttf"))
        .expect("bundled font should be valid");
    let scale = PxScale::from(BASE_FONT_PX);
    let scaled = font.as_scaled(scale);

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for code in FIRST_CHAR..=LAST_CHAR {
        let ch = char::from_u32(code).expect("ASCII range");
        if let Some(outlined) = font.outline_glyph(font.glyph_id(ch).with_scale(scale)) {
            let bounds = outlined.px_bounds();
            min_x = min_x.min(bounds.min.x);
            min_y = min_y.min(bounds.min.y);
            max_x = max_x.max(bounds.max.x);
            max_y = max_y.max(bounds.max.y);
        }
    }
    if !min_x.is_finite() {
        min_x = 0.0;
        min_y = 0.0;
        max_x = 1.0;
        max_y = 1.0;
    }

    let content = (max_x - min_x).max(max_y - min_y);
    let cell = (content.ceil() as u32)
        .saturating_add(CELL_PADDING * 2)
        .max(1);
    let rows = GLYPH_COUNT.div_ceil(ATLAS_COLUMNS as usize) as u32;
    let width = ATLAS_COLUMNS * cell;
    let height = rows * cell;

    let mut pixels = vec![0u8; (width * height) as usize];
    let mut glyphs = Vec::with_capacity(GLYPH_COUNT);
    for index in 0..GLYPH_COUNT {
        let code = FIRST_CHAR + index as u32;
        let ch = char::from_u32(code).expect("ASCII range");
        let id = font.glyph_id(ch);
        let advance = scaled.h_advance(id);
        let cell_x = (index as u32 % ATLAS_COLUMNS) * cell;
        let cell_y = (index as u32 / ATLAS_COLUMNS) * cell;
        let Some(outlined) = font.outline_glyph(id.with_scale(scale)) else {
            glyphs.push(GlyphMetrics {
                uv_min: [0.0, 0.0],
                uv_max: [0.0, 0.0],
                size: [0.0, 0.0],
                offset: [0.0, 0.0],
                advance,
            });
            continue;
        };
        let bounds = outlined.px_bounds();
        let bitmap_w = bounds.width().ceil().max(0.0) as u32;
        let bitmap_h = bounds.height().ceil().max(0.0) as u32;
        let dest_x = cell_x as i32 + (bounds.min.x - min_x).round() as i32 + CELL_PADDING as i32;
        let dest_y = cell_y as i32 + (bounds.min.y - min_y).round() as i32 + CELL_PADDING as i32;
        outlined.draw(|x, y, coverage| {
            let px = dest_x + x as i32;
            let py = dest_y + y as i32;
            if px >= 0 && py >= 0 && px < width as i32 && py < height as i32 {
                let index = (py as u32 * width + px as u32) as usize;
                pixels[index] = pixels[index].max((coverage * 255.0).round() as u8);
            }
        });
        glyphs.push(GlyphMetrics {
            uv_min: [dest_x as f32 / width as f32, dest_y as f32 / height as f32],
            uv_max: [
                (dest_x + bitmap_w as i32) as f32 / width as f32,
                (dest_y + bitmap_h as i32) as f32 / height as f32,
            ],
            size: [bitmap_w as f32, bitmap_h as f32],
            offset: [bounds.min.x, bounds.min.y],
            advance,
        });
    }

    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("text glyph atlas"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );

    let fallback = (FALLBACK_CHAR as u32 - FIRST_CHAR) as usize;
    let metrics = FontMetrics {
        glyphs,
        fallback,
        ascent: scaled.ascent(),
        descent: scaled.descent(),
        line_gap: scaled.line_gap(),
    };
    (texture, metrics)
}

/// The shared atlas, bind group, instance buffer and both pipelines.
pub(super) struct TextRenderer {
    pub pipeline: wgpu::RenderPipeline,
    pub panel_pipeline: wgpu::RenderPipeline,
    pub bind_group: wgpu::BindGroup,
    layout: wgpu::BindGroupLayout,
    texture_view: wgpu::TextureView,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    instances: wgpu::Buffer,
    instance_capacity: usize,
    instance_count: u32,
    metrics: FontMetrics,
    last_hash: Option<u64>,
}

impl TextRenderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, pipelines: &Pipelines) -> Self {
        let (texture, metrics) = bake_atlas(device, queue);
        let texture_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("text sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("text params"),
            size: std::mem::size_of::<TextParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let instance_capacity = 1024;
        let instances = Self::instance_buffer(device, instance_capacity);
        let bind_group = Self::bind_group(
            device,
            &pipelines.text_layout,
            &uniform,
            &texture_view,
            &sampler,
            &instances,
        );
        Self {
            pipeline: pipelines.text.clone(),
            panel_pipeline: pipelines.panel.clone(),
            bind_group,
            layout: pipelines.text_layout.clone(),
            texture_view,
            sampler,
            uniform,
            instances,
            instance_capacity,
            instance_count: 0,
            metrics,
            last_hash: None,
        }
    }

    fn instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("text glyph instances"),
            size: (capacity * std::mem::size_of::<GlyphInstance>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        uniform: &wgpu::Buffer,
        texture_view: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        instances: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("text bind group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(texture_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: instances.as_entire_binding(),
                },
            ],
        })
    }

    /// Line height in pixels for a [`TextLine::scale`].
    pub fn line_height(&self, scale: f32) -> f32 {
        self.metrics.line_height(scale)
    }

    /// Monospace advance width in pixels for a [`TextLine::scale`].
    pub fn advance(&self, scale: f32) -> f32 {
        self.metrics.advance(scale)
    }

    fn ensure_capacity(&mut self, device: &wgpu::Device, needed: usize) {
        if needed <= self.instance_capacity {
            return;
        }
        let capacity = needed.next_power_of_two().max(64);
        self.instances = Self::instance_buffer(device, capacity);
        self.instance_capacity = capacity;
        self.bind_group = Self::bind_group(
            device,
            &self.layout,
            &self.uniform,
            &self.texture_view,
            &self.sampler,
            &self.instances,
        );
    }

    /// Lays out and uploads the panel and lines. Returns what the text pass
    /// should draw. A repeat of the same content and viewport uploads nothing.
    pub fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        viewport: Vec2,
        panel: Option<TextPanel>,
        lines: &[TextLine],
    ) -> TextFrameInfo {
        let visible = panel.is_some() || !lines.is_empty();
        if !visible {
            self.last_hash = None;
            self.instance_count = 0;
            return TextFrameInfo::default();
        }

        let hash = hash_state(viewport, panel, lines);
        if self.last_hash == Some(hash) {
            return TextFrameInfo {
                visible,
                has_panel: panel.is_some(),
                instances: self.instance_count,
            };
        }

        let instances = layout_lines(lines, &self.metrics);
        self.ensure_capacity(device, instances.len());
        if !instances.is_empty() {
            queue.write_buffer(&self.instances, 0, bytemuck::cast_slice(&instances));
        }
        let params = match panel {
            Some(panel) => TextParams {
                viewport: viewport.to_array(),
                panel_origin: panel.origin,
                panel_size: panel.size,
                _pad0: [0.0; 2],
                panel_color: panel.color,
            },
            None => TextParams {
                viewport: viewport.to_array(),
                _pad0: [0.0; 2],
                ..TextParams::default()
            },
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&params));

        self.instance_count = instances.len() as u32;
        self.last_hash = Some(hash);
        TextFrameInfo {
            visible,
            has_panel: panel.is_some(),
            instances: self.instance_count,
        }
    }
}

fn hash_state(viewport: Vec2, panel: Option<TextPanel>, lines: &[TextLine]) -> u64 {
    let mut hasher = DefaultHasher::new();
    viewport.x.to_bits().hash(&mut hasher);
    viewport.y.to_bits().hash(&mut hasher);
    match panel {
        Some(panel) => {
            1u8.hash(&mut hasher);
            for value in panel
                .origin
                .into_iter()
                .chain(panel.size)
                .chain(panel.color)
            {
                value.to_bits().hash(&mut hasher);
            }
        }
        None => 0u8.hash(&mut hasher),
    }
    lines.len().hash(&mut hasher);
    for line in lines {
        line.position.x.to_bits().hash(&mut hasher);
        line.position.y.to_bits().hash(&mut hasher);
        line.scale.to_bits().hash(&mut hasher);
        for value in line.color.into_iter().chain(line.clip) {
            value.to_bits().hash(&mut hasher);
        }
        line.text.hash(&mut hasher);
    }
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metrics() -> FontMetrics {
        // A synthetic 6x8 box glyph with a 10 px advance; space is blank.
        let visible = GlyphMetrics {
            uv_min: [0.0, 0.0],
            uv_max: [0.25, 0.25],
            size: [6.0, 8.0],
            offset: [1.0, -8.0],
            advance: 10.0,
        };
        let blank = GlyphMetrics {
            uv_min: [0.0, 0.0],
            uv_max: [0.0, 0.0],
            size: [0.0, 0.0],
            offset: [0.0, 0.0],
            advance: 10.0,
        };
        let mut glyphs = vec![visible; GLYPH_COUNT];
        glyphs[(' ' as u32 - FIRST_CHAR) as usize] = blank;
        FontMetrics {
            glyphs,
            fallback: ('?' as u32 - FIRST_CHAR) as usize,
            ascent: 20.0,
            descent: -6.0,
            line_gap: 0.0,
        }
    }

    #[test]
    fn layout_advances_monospace_and_uses_the_baseline() {
        let m = metrics();
        let line = TextLine::new(Vec2::new(100.0, 50.0), 1.0, [1.0; 4], "AB");
        let quads = layout_lines(&[line], &m);
        assert_eq!(quads.len(), 2);
        assert_eq!(quads[0].pos, [101.0, 62.0]); // ascent 20, offset -8
        assert_eq!(quads[1].pos, [111.0, 62.0]);
        assert_eq!(quads[0].size, [6.0, 8.0]);
    }

    #[test]
    fn layout_scales_positions_and_sizes() {
        let m = metrics();
        let line = TextLine::new(Vec2::new(0.0, 0.0), 0.5, [1.0; 4], "AA");
        let quads = layout_lines(&[line], &m);
        assert_eq!(quads[0].pos, [0.5, 6.0]); // ascent 20*0.5 - 8*0.5
        assert_eq!(quads[0].size, [3.0, 4.0]);
        assert_eq!(quads[1].pos, [5.5, 6.0]);
    }

    #[test]
    fn layout_skips_blank_glyphs_but_advances_the_pen() {
        let m = metrics();
        let line = TextLine::new(Vec2::ZERO, 1.0, [1.0; 4], "A B");
        let quads = layout_lines(&[line], &m);
        assert_eq!(quads.len(), 2);
        assert_eq!(quads[1].pos[0], 21.0);
    }

    #[test]
    fn layout_applies_the_line_clip_to_every_glyph() {
        let m = metrics();
        let clip = [1.0, 2.0, 300.0, 400.0];
        let line = TextLine::new(Vec2::ZERO, 1.0, [1.0; 4], "A").with_clip(clip);
        assert_eq!(layout_lines(&[line], &m)[0].clip, clip);
    }

    #[test]
    fn layout_ignores_non_positive_scale() {
        let m = metrics();
        let lines = [
            TextLine::new(Vec2::ZERO, 0.0, [1.0; 4], "A"),
            TextLine::new(Vec2::ZERO, f32::NAN, [1.0; 4], "A"),
        ];
        assert!(layout_lines(&lines, &m).is_empty());
    }

    #[test]
    fn line_height_and_advance_follow_the_scale() {
        let m = metrics();
        assert_eq!(m.line_height(1.0), 26.0);
        assert_eq!(m.line_height(0.5), 13.0);
        assert_eq!(m.advance(2.0), 20.0);
    }

    #[test]
    fn panel_clip_covers_the_panel_rectangle() {
        let panel = TextPanel {
            origin: [6.0, 8.0],
            size: [200.0, 40.0],
            color: [0.0; 4],
        };
        assert_eq!(panel.clip(), [6.0, 8.0, 206.0, 48.0]);
    }
}
