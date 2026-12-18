"""Bound image work before allocating decoded pixel buffers."""
from PIL import Image, UnidentifiedImageError

MAX_SIDE = 4096
MAX_PIXELS = 4_000_000
FORMATS = ("JPEG", "PNG", "WEBP", "BMP")


class ImageTooLarge(ValueError):
    pass


def decode_rgb(stream):
    try:
        with Image.open(stream, formats=FORMATS) as image:
            if max(image.size) > MAX_SIDE or image.width * image.height > MAX_PIXELS:
                raise ImageTooLarge("Image exceeds 4096 pixels per side or 4 megapixels")
            if getattr(image, "is_animated", False):
                raise ValueError("Animated images are not supported")
            if image.format == "PNG":
                image.verify()
                stream.seek(0)
                with Image.open(stream, formats=("PNG",)) as verified:
                    return _loaded_rgb(verified)
            return _loaded_rgb(image)
    except Image.DecompressionBombError as exc:
        raise ImageTooLarge("Image dimensions too large") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, EOFError) as exc:
        raise ValueError("Invalid or truncated image. Use JPEG, PNG, WebP or BMP.") from exc


def _loaded_rgb(image):
    # Pillow's context manager closes the file, leaving loaded pixels usable.
    if image.mode == "RGB":
        image.load()
        return image
    return image.convert("RGB")
