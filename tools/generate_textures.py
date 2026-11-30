#!/usr/bin/env python3
"""Generate the dummy per-material 3D textures in assets/textures.

The format is the small raw container read by src/textures.rs:

    magic   4 bytes  b"VTEX"
    version u32 LE
    width   u16 LE
    height  u16 LE
    depth   u16 LE
    format  u8       (0 = RGBA8)
    pad     u8
    pixels  width * height * depth * 4 bytes, x fastest, then y, then z

Run from the repository root: python3 tools/generate_textures.py
"""

import math
import struct
from pathlib import Path

SIZE = 16
OUT_DIR = Path(__file__).resolve().parent.parent / "assets" / "textures"


def hash01(x: int, y: int, z: int) -> float:
    n = (x * 374761393 + y * 668265263 + z * 2147483647) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n ^= n >> 16
    return n / 0xFFFFFFFF


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def dirt(x: int, y: int, z: int) -> tuple[float, float, float]:
    noise = hash01(x, y, z)
    strata = 0.06 * math.sin(z * math.tau / SIZE * 2.0)
    pebble = 0.18 if hash01(x // 2, y // 2, z // 2) > 0.82 else 0.0
    shade = 0.82 + 0.28 * noise + strata - pebble
    return clamp01(0.50 * shade), clamp01(0.33 * shade), clamp01(0.18 * shade)


def grass(x: int, y: int, z: int) -> tuple[float, float, float]:
    noise = hash01(x, y, z)
    blades = 0.10 * math.sin((x * 3 + y * 5 + z * 2) * math.tau / SIZE)
    healthy = 0.85 + 0.25 * noise + blades
    return clamp01(0.30 * healthy), clamp01(0.65 * healthy), clamp01(0.22 * healthy)


def stone(x: int, y: int, z: int) -> tuple[float, float, float]:
    noise = hash01(x, y, z)
    veins = abs(math.sin(x * 0.9 + y * 0.5 + z * 0.7))
    crack = 0.22 if veins < 0.12 else 0.0
    shade = 0.86 + 0.20 * noise - crack
    return clamp01(0.55 * shade), clamp01(0.56 * shade), clamp01(0.60 * shade)


def water(x: int, y: int, z: int) -> tuple[float, float, float]:
    wave = 0.5 + 0.5 * math.sin((x + z) * math.tau / SIZE * 2.0)
    ripple = 0.12 * math.sin((y - z) * math.tau / SIZE * 3.0)
    shade = 0.80 + 0.20 * wave + ripple
    return clamp01(0.10 * shade), clamp01(0.30 * shade), clamp01(0.85 * shade)


def orb(x: int, y: int, z: int) -> tuple[float, float, float]:
    c = (SIZE - 1) / 2.0
    radius = math.sqrt((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2) / c
    glow = 0.65 + 0.35 * math.sin(radius * math.pi)
    glint = 0.12 if hash01(x, y, z) > 0.9 else 0.0
    shade = glow + glint
    return clamp01(0.96 * shade), clamp01(0.76 * shade), clamp01(0.28 * shade)


def air(_x: int, _y: int, _z: int) -> tuple[float, float, float]:
    return 0.0, 0.0, 0.0


PATTERNS = {
    "air": air,
    "grass": grass,
    "dirt": dirt,
    "stone": stone,
    "water": water,
    "orb": orb,
}


def write_texture(path: Path, fn) -> None:
    header = struct.pack("<4sIHHHBB", b"VTEX", 1, SIZE, SIZE, SIZE, 0, 0)
    pixels = bytearray()
    for z in range(SIZE):
        for y in range(SIZE):
            for x in range(SIZE):
                r, g, b = fn(x, y, z)
                pixels += bytes((round(r * 255), round(g * 255), round(b * 255), 255))
    path.write_bytes(header + pixels)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in PATTERNS.items():
        write_texture(OUT_DIR / f"{name}.vtex", fn)
        print(f"wrote {OUT_DIR / (name + '.vtex')}")


if __name__ == "__main__":
    main()
