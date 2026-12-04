use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};

pub fn create_texture(device: &wgpu::Device) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("text atlas"),
        size: wgpu::Extent3d {
            width: 192,
            height: 32,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

pub fn update(queue: &wgpu::Queue, texture: &wgpu::Texture, fps: u32) {
    const WIDTH: u32 = 192;
    const HEIGHT: u32 = 32;
    let mut pixels = vec![0u8; (WIDTH * HEIGHT) as usize];
    let font = FontRef::try_from_slice(include_bytes!("../../assets/DejaVuSansMono.ttf"))
        .expect("bundled font should be valid");
    let scale = PxScale::from(26.0);
    let scaled = font.as_scaled(scale);
    let text = format!("FPS {}", fps.min(999));
    let mut caret = 8.0;
    for ch in text.chars() {
        let id = font.glyph_id(ch);
        let glyph = id.with_scale_and_position(scale, point(caret, 28.0));
        if let Some(outlined) = font.outline_glyph(glyph) {
            let bounds = outlined.px_bounds();
            outlined.draw(|x, y, coverage| {
                let px = bounds.min.x as i32 + x as i32;
                let py = bounds.min.y as i32 + y as i32;
                if px >= 0 && py >= 0 && px < WIDTH as i32 && py < HEIGHT as i32 {
                    let index = (py as u32 * WIDTH + px as u32) as usize;
                    pixels[index] = pixels[index].max((coverage * 255.0) as u8);
                }
            });
        }
        caret += scaled.h_advance(id);
    }
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(WIDTH),
            rows_per_image: Some(HEIGHT),
        },
        wgpu::Extent3d {
            width: WIDTH,
            height: HEIGHT,
            depth_or_array_layers: 1,
        },
    );
}

/// The FPS overlay's atlas, bind group and pipeline.
pub(super) struct TextOverlay {
    pub pipeline: wgpu::RenderPipeline,
    pub bind_group: wgpu::BindGroup,
    texture: wgpu::Texture,
    last_fps: Option<u32>,
}

impl TextOverlay {
    pub fn new(device: &wgpu::Device, pipelines: &super::pipelines::Pipelines) -> Self {
        let texture = create_texture(device);
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("text sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("text bind group"),
            layout: &pipelines.text_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        Self {
            pipeline: pipelines.text.clone(),
            bind_group,
            texture,
            last_fps: None,
        }
    }

    pub fn sync(&mut self, queue: &wgpu::Queue, fps: u32) {
        if self.last_fps != Some(fps) {
            update(queue, &self.texture, fps);
            self.last_fps = Some(fps);
        }
    }
}
