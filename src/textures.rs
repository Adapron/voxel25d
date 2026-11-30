//! Per-material repeating 3D albedo textures.
//!
//! Each material samples its own `SIZE x SIZE x SIZE` block from a GPU
//! `texture_3d`. The blocks are stacked along the texture depth, so a lookup is
//! `(x mod SIZE, y mod SIZE, material * SIZE + z mod SIZE)`. Assets live in
//! `assets/textures/<material>.vtex`; see `tools/generate_textures.py` for the
//! generator and the container layout.

use std::fs;
use std::path::Path;

use crate::world::{MATERIAL_SLOTS, Material};

/// Edge length of every material's cubic texture, in texels. Mirrored by
/// `TEXTURE_SIZE` in the WGSL passes.
pub const MATERIAL_TEXTURE_SIZE: u32 = 16;

const MAGIC: [u8; 4] = *b"VTEX";
const VERSION: u32 = 1;
const HEADER_LEN: usize = 16;
const FORMAT_RGBA8: u8 = 0;

/// Decoded contents of one `.vtex` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Texture3d {
    /// Cubic edge length in texels.
    pub size: u32,
    /// RGBA8 texels, x fastest, then y, then z.
    pub rgba: Vec<u8>,
}

/// All material blocks packed for upload as one GPU `texture_3d`.
pub struct TextureSet {
    pub size: u32,
    /// Number of material slots stacked along the depth axis.
    pub slots: u32,
    /// RGBA8 texels, slot fastest (depth), then z, y, x.
    pub rgba: Vec<u8>,
}

impl TextureSet {
    /// Total depth of the packed 3D texture: one block per material slot.
    pub fn depth(&self) -> u32 {
        self.size * self.slots
    }

    /// Bytes per depth slice, used as the upload row stride.
    pub fn bytes_per_slice(&self) -> u32 {
        self.size * 4
    }
}

/// Parses one `.vtex` file.
pub fn parse(bytes: &[u8]) -> Result<Texture3d, String> {
    if bytes.len() < HEADER_LEN {
        return Err(format!("texture header truncated: {} bytes", bytes.len()));
    }
    if bytes[0..4] != MAGIC {
        return Err("texture magic is not VTEX".to_string());
    }
    let version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if version != VERSION {
        return Err(format!("unsupported texture version {version}"));
    }
    let width = u16::from_le_bytes([bytes[8], bytes[9]]) as u32;
    let height = u16::from_le_bytes([bytes[10], bytes[11]]) as u32;
    let depth = u16::from_le_bytes([bytes[12], bytes[13]]) as u32;
    let format = bytes[14];
    if format != FORMAT_RGBA8 {
        return Err(format!("unsupported texture format {format}"));
    }
    if width != height || width != depth {
        return Err(format!("texture is not cubic: {width}x{height}x{depth}"));
    }
    if width == 0 {
        return Err("texture is empty".to_string());
    }
    let expected = width as usize * height as usize * depth as usize * 4;
    let actual = bytes.len() - HEADER_LEN;
    if actual != expected {
        return Err(format!(
            "texture payload is {actual} bytes, expected {expected}"
        ));
    }
    Ok(Texture3d {
        size: width,
        rgba: bytes[HEADER_LEN..].to_vec(),
    })
}

/// Reads and packs every material's texture from `dir`.
///
/// Materials map to `<texture_name>.vtex`. All files must exist and share the
/// same cubic size; unused material slots stay zeroed.
pub fn load(dir: &Path) -> Result<TextureSet, String> {
    pack(|material| {
        let path = dir.join(format!("{}.vtex", material.texture_name()));
        let bytes = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        parse(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    })
}

/// Packs the material textures compiled into the binary from `assets/textures`.
pub fn load_bundled() -> Result<TextureSet, String> {
    pack(|material| {
        parse(bundled_bytes(material)).map_err(|e| format!("{}: {e}", material.texture_name()))
    })
}

/// Source-of-truth bytes live in `assets/textures` and are embedded so the
/// binary does not depend on the working directory at runtime.
fn bundled_bytes(material: Material) -> &'static [u8] {
    match material {
        Material::Air => include_bytes!("../assets/textures/air.vtex"),
        Material::Grass => include_bytes!("../assets/textures/grass.vtex"),
        Material::Dirt => include_bytes!("../assets/textures/dirt.vtex"),
        Material::Stone => include_bytes!("../assets/textures/stone.vtex"),
        Material::Water => include_bytes!("../assets/textures/water.vtex"),
        Material::Orb => include_bytes!("../assets/textures/orb.vtex"),
    }
}

fn pack(
    mut load_one: impl FnMut(Material) -> Result<Texture3d, String>,
) -> Result<TextureSet, String> {
    let mut size = None;
    let mut packed: Option<Vec<u8>> = None;

    for material in Material::ALL {
        let texture = load_one(material)?;

        match size {
            None => {
                size = Some(texture.size);
                packed = Some(vec![
                    0u8;
                    texture.size as usize
                        * texture.size as usize
                        * texture.size as usize
                        * 4
                        * MATERIAL_SLOTS
                ]);
            }
            Some(expected) if expected != texture.size => {
                return Err(format!(
                    "{}: size {} does not match {}",
                    material.texture_name(),
                    texture.size,
                    expected
                ));
            }
            Some(_) => {}
        }

        let block_len = texture.rgba.len();
        let slot = material.id() as usize;
        packed.as_mut().expect("packed buffer exists")[slot * block_len..(slot + 1) * block_len]
            .copy_from_slice(&texture.rgba);
    }

    Ok(TextureSet {
        size: size.ok_or("no material textures loaded")?,
        slots: MATERIAL_SLOTS as u32,
        rgba: packed.expect("packed buffer exists"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(size: u16) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&MAGIC);
        bytes.extend_from_slice(&VERSION.to_le_bytes());
        bytes.extend_from_slice(&size.to_le_bytes());
        bytes.extend_from_slice(&size.to_le_bytes());
        bytes.extend_from_slice(&size.to_le_bytes());
        bytes.push(FORMAT_RGBA8);
        bytes.push(0);
        bytes
    }

    #[test]
    fn parses_a_cubic_texture() {
        let mut bytes = header(2);
        bytes.extend(std::iter::repeat_n(7u8, 2 * 2 * 2 * 4));
        let texture = parse(&bytes).expect("valid texture");
        assert_eq!(texture.size, 2);
        assert_eq!(texture.rgba.len(), 32);
        assert!(texture.rgba.iter().all(|&b| b == 7));
    }

    #[test]
    fn rejects_invalid_containers() {
        assert!(parse(b"short").is_err());
        assert!(parse(&header(2)).is_err(), "missing payload");

        let mut wrong_magic = header(2);
        wrong_magic[0] = b'X';
        assert!(parse(&wrong_magic).is_err());

        let mut wrong_size = header(2);
        wrong_size.extend(std::iter::repeat_n(0u8, 4 * 4 * 4 * 4));
        assert!(parse(&wrong_size).is_err());

        let mut zero = header(0);
        zero.extend(std::iter::repeat_n(0u8, 4));
        assert!(parse(&zero).is_err());
    }

    #[test]
    fn bundled_assets_load_and_match_the_gpu_layout() {
        let set = load_bundled().expect("bundled material textures");
        assert_eq!(set.size, MATERIAL_TEXTURE_SIZE);
        assert_eq!(set.slots as usize, MATERIAL_SLOTS);
        assert_eq!(set.depth(), MATERIAL_TEXTURE_SIZE * MATERIAL_SLOTS as u32);
        assert_eq!(
            set.rgba.len(),
            (MATERIAL_TEXTURE_SIZE * MATERIAL_TEXTURE_SIZE * set.depth() * 4) as usize
        );

        // Every real material except Air has visible albedo somewhere.
        let block = (MATERIAL_TEXTURE_SIZE.pow(3) * 4) as usize;
        for material in Material::ALL {
            if material == Material::Air {
                continue;
            }
            let start = material.id() as usize * block;
            let end = start + block;
            assert!(
                set.rgba[start..end].iter().any(|&b| b != 0),
                "{} texture is blank",
                material.texture_name()
            );
        }
    }

    #[test]
    fn committed_assets_match_the_embedded_assets() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/textures");
        let disk = load(&dir).expect("assets on disk");
        let bundled = load_bundled().expect("bundled material textures");
        assert_eq!(disk.size, bundled.size);
        assert_eq!(disk.rgba, bundled.rgba);
    }
}
