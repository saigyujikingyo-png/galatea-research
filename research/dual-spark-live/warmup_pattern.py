"""Generate the public startup calibration frame entirely from integer coordinates."""


def startup_image():
    """Return a deterministic RGB PPM. This has no camera input or image metadata."""
    width, height = 640, 360
    rows = bytearray()
    for y in range(height):
        for x in range(width):
            tile = (x // 32 + y // 24) % 2
            rows.extend((x * 255 // (width - 1), y * 255 // (height - 1), 64 + 128 * tile))
    return f"P6\n{width} {height}\n255\n".encode("ascii") + bytes(rows)
