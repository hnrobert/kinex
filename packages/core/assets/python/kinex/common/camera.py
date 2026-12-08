"""Camera projection from profile intrinsics, ROS image conversion and frame reads."""

import asyncio
import math
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ENCODINGS = {"rgb8": (np.uint8, 3), "bgr8": (np.uint8, 3), "mono8": (np.uint8, 1), "16UC1": (np.uint16, 1)}
_SHEET_BACKGROUND, _SHEET_BANNER, _SHEET_TEXT, _SHEET_GAP = (16, 18, 22), (34, 37, 44), (235, 237, 242), 4


def _pinhole(stream):
    if not isinstance(stream.get("distortion"), dict) or stream["distortion"].get("model") != "none" or not isinstance(stream.get("projection"), dict):
        raise ValueError("camera geometry requires node project/unproject services or explicit undistorted pinhole intrinsics")
    return stream["projection"]


def rays(stream, u, v):
    p = _pinhole(stream)
    y = (np.asarray(v, dtype=float) - p["cy"]) / p["fy"]
    x = (np.asarray(u, dtype=float) - p["cx"] - p["skew"] * y) / p["fx"]
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("camera pixels must be finite")
    return np.stack((x, y, np.ones_like(x)), axis=-1)


def project(stream, point):
    p = _pinhole(stream)
    point = np.asarray(point, dtype=float)
    if not np.all(np.isfinite(point)) or np.any(point[2] <= 0):
        raise ValueError("camera points require finite coordinates and positive Z")
    x, y = point[0] / point[2], point[1] / point[2]
    return p["fx"]*x + p["skew"]*y + p["cx"], p["fy"]*y + p["cy"]


def stereo(camera):
    """Whether a camera profile is a stereo rgb pair (layout: stereo)."""
    return camera.get("layout") == "stereo"


def camera_stream(camera, eye=None):
    """The geometry stream an eye selects: color, or a stereo camera's left or right."""
    if stereo(camera) != (eye is not None):
        raise ValueError("eye is required for, and only supported by, a stereo camera")
    if eye not in (None, "left", "right"):
        raise ValueError("eye must be left or right")
    return eye or "color"


def array(message):
    """Native-order pixels of a sensor_msgs/Image: HxWx3 RGB or HxW mono8/16UC1."""
    if message.encoding not in ENCODINGS:
        raise ValueError(f"unsupported image encoding {message.encoding}")
    scalar, channels = ENCODINGS[message.encoding]
    dtype = np.dtype(scalar).newbyteorder(">" if message.is_bigendian else "<")
    rows = np.frombuffer(message.data, dtype).reshape(message.height, message.step // dtype.itemsize)
    values = rows[:, :message.width * channels].astype(scalar, copy=False)
    if channels == 1:
        return values
    values = values.reshape(message.height, message.width, channels)
    return values[:, :, ::-1] if message.encoding == "bgr8" else values


def save(message):
    """Write an image as a temporary PNG, keeping 16-bit depth, and return its path."""
    with tempfile.NamedTemporaryFile(prefix="kinex-observation-", suffix=".png", delete=False) as file:
        Image.fromarray(array(message)).save(file, format="PNG")
    return file.name


def _shown(image):
    """An image for a sheet, HxWx3 uint8: a 16-bit image is stretched between its 1st and 99th percentile, missing samples black."""
    if hasattr(image, "encoding"):
        values = array(image)
    elif isinstance(image, (str, Path)):
        with Image.open(image) as source:
            return np.asarray(source.convert("RGB"))
    else:
        values = np.asarray(image)
    if values.dtype == np.uint16:
        present = values[values > 0]
        low, high = np.percentile(present, [1, 99]) if present.size else (0.0, 0.0)
        gray = np.zeros(values.shape, np.uint8)
        if high > low:
            gray = np.clip((values - low) * (255 / (high - low)), 0, 255).astype(np.uint8)
        elif present.size:
            gray[:] = 127
        gray[values == 0] = 0
        values = np.stack((gray, gray, gray), axis=-1)
    elif values.dtype == np.uint8 and values.ndim == 2:
        values = np.stack((values, values, values), axis=-1)
    if values.dtype != np.uint8 or values.ndim != 3 or values.shape[2] != 3 or not all(values.shape[:2]):
        raise ValueError("a sheet shows 8-bit or 16-bit images, gray or RGB, with pixels")
    return values


def sheet(images, labels=None, columns=None, width=640, height=360):
    """Several images as one labeled sheet: the Path of a temporary PNG.

    images are image messages, image files or arrays as array() gives, in order, in as many rows as
    columns take, the squarest layout by default. Each fills width x height with its aspect ratio
    kept, under its label.
    """
    images = [_shown(image) for image in images]
    if not images:
        raise ValueError("a sheet shows at least one image")
    if labels is not None and len(labels) != len(images):
        raise ValueError("labels name every image of the sheet, in order")
    columns = math.ceil(math.sqrt(len(images))) if columns is None else columns
    if columns < 1 or width < 1 or height < 1:
        raise ValueError("a sheet needs columns, a width and a height of at least one pixel")
    rows, banner = -(-len(images) // columns), 22 if labels else 0
    canvas = Image.new("RGB", (columns * width + (columns - 1) * _SHEET_GAP, rows * (banner + height) + (rows - 1) * _SHEET_GAP), _SHEET_BACKGROUND)
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=14) if labels else None
    for index, (values, label) in enumerate(zip(images, labels or [None] * len(images))):
        x, y = (index % columns) * (width + _SHEET_GAP), (index // columns) * (banner + height + _SHEET_GAP)
        tile = ImageOps.contain(Image.fromarray(values), (width, height), Image.Resampling.LANCZOS)
        canvas.paste(tile, (x + (width - tile.width) // 2, y + banner + (height - tile.height) // 2))
        if label is not None:
            draw.rectangle((x, y, x + width - 1, y + banner - 1), fill=_SHEET_BANNER)
            while label and draw.textlength(label, font=font) > width - 8:
                label = label[:-2] + "…"
            draw.text((x + 4, y + 4), label, fill=_SHEET_TEXT, font=font)
    with tempfile.NamedTemporaryFile(prefix="kinex-sheet-", suffix=".png", delete=False) as file:
        canvas.save(file, format="PNG")
    return Path(file.name)


async def frame(camera, *, timeout_s=None, eye=None):
    """The next image of camera, a Device, and for an rgbd camera its depth from the same acquisition.

    Subscribing yields a current frame: live cameras stream, and simulators publish one
    to each new subscriber and repeat it while the world is paused. Depth is paired with
    the image of equal stamp. eye selects a stereo camera's left or right image. timeout_s
    defaults to the image operation's timeout_s.
    """
    names = [f"{eye}_image"] if eye else ["image"] + (["depth"] if f"{camera.name}.depth" in camera.scope.catalog else [])
    # A stream of its own, opened here: it does not take a frame from one the program follows.
    streams = [camera.topic(name, depth=1) for name in names]
    limit = timeout_s if timeout_s is not None else streams[0].spec.get("timeout_s", 10)

    def stamp(message):
        return message.header.stamp.sec, message.header.stamp.nanosec
    try:
        async with asyncio.timeout(limit):
            latest = [await stream.next(timeout_s=limit) for stream in streams]
            while len(latest) == 2 and stamp(latest[0]) != stamp(latest[1]):
                older = 0 if stamp(latest[0]) < stamp(latest[1]) else 1
                latest[older] = await streams[older].next(timeout_s=limit)
    finally:
        for stream in streams:
            stream.close()
    return latest[0], latest[1] if len(latest) == 2 else None


async def stereo_frame(camera, *, timeout_s=None):
    """The next left and right images of camera, a stereo camera's Device.

    Each image keeps its own stamp and optical frame. Reading a pair does not imply
    hardware synchronization, so compare the stamps when the task depends on it.
    """
    streams = [camera.topic(f"{eye}_image", depth=1) for eye in ("left", "right")]
    limit = timeout_s if timeout_s is not None else streams[0].spec.get("timeout_s", 10)
    try:
        async with asyncio.timeout(limit):
            return tuple(await asyncio.gather(*(stream.next(timeout_s=limit) for stream in streams)))
    finally:
        for stream in streams:
            stream.close()
