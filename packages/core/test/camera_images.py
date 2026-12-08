"""Camera images convert ROS payloads, pair frames from topics and tile into sheets."""

import asyncio
import os
import unittest
from types import SimpleNamespace

import numpy as np
from PIL import Image

from kinex.common.camera import array, frame, save, sheet
from kinex.device import Device

def message(encoding, values, bigendian=False, pad=0):
    values = np.asarray(values)
    dtype = values.dtype.newbyteorder(">" if bigendian else "<")
    rows = values.astype(dtype).reshape(values.shape[0], -1)
    padded = np.zeros((rows.shape[0], rows.shape[1] + pad), dtype)
    padded[:, :rows.shape[1]] = rows
    return SimpleNamespace(encoding=encoding, is_bigendian=bigendian, height=values.shape[0],
                           width=values.shape[1], step=padded.strides[0], data=padded.tobytes())


class CameraImages(unittest.TestCase):
    def test_conversion_honors_stride_channel_order_and_byte_order(self):
        rgb = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        np.testing.assert_array_equal(array(message("rgb8", rgb, pad=2)), rgb)
        np.testing.assert_array_equal(array(message("bgr8", rgb[:, :, ::-1])), rgb)
        depth = np.array([[0, 1], [256, 65535]], dtype=np.uint16)
        converted = array(message("16UC1", depth, bigendian=True))
        self.assertEqual(converted.dtype, np.dtype(np.uint16))
        np.testing.assert_array_equal(converted, depth)
        path = save(message("16UC1", depth, bigendian=True))
        try:
            with Image.open(path) as image:
                np.testing.assert_array_equal(np.asarray(image), depth)
        finally:
            os.unlink(path)


class Sheets(unittest.TestCase):
    def pixels(self, path):
        try:
            with Image.open(path) as image:
                return np.asarray(image)
        finally:
            os.unlink(path)

    def colors(self, *values):
        return [message("rgb8", np.broadcast_to(value, (4, 4, 3)).astype(np.uint8)) for value in values]

    def test_sheet_tiles_images_in_order_under_their_labels(self):
        red, green, blue = self.colors((200, 30, 30), (30, 200, 30), (30, 30, 200))
        pixels = self.pixels(sheet([red, green, blue], labels=["front", "wrist", "depth"], columns=2, width=40, height=30))
        # Two columns and two rows of a 22 px banner over a 30 px tile, 4 px apart.
        self.assertEqual(pixels.shape, (108, 84, 3))
        for y, x, color in ((37, 20, (200, 30, 30)), (37, 64, (30, 200, 30)), (93, 20, (30, 30, 200))):
            np.testing.assert_array_equal(pixels[y, x], color)
        np.testing.assert_array_equal(pixels[93, 64], (16, 18, 22))
        np.testing.assert_array_equal(pixels[37, 2], (16, 18, 22))
        np.testing.assert_array_equal(pixels[10, 39], (34, 37, 44))
        self.assertGreater(pixels[:22, :40].max(), 150)

    def test_sheet_stretches_depth_and_leaves_missing_samples_black(self):
        def quadrant(meters):
            return np.full((20, 20), meters, np.uint16)
        depth = message("16UC1", np.block([[quadrant(0), quadrant(500)], [quadrant(1000), quadrant(1500)]]))
        pixels = self.pixels(sheet([depth], width=40, height=40))
        self.assertEqual(pixels.shape, (40, 40, 3))
        for y, x, expected in ((10, 10, 0), (10, 30, 0), (30, 10, 127), (30, 30, 255)):
            self.assertLessEqual(abs(int(pixels[y, x, 0]) - expected), 1, (y, x, pixels[y, x]))

    def test_sheet_takes_arrays_and_files_and_refuses_what_it_cannot_show(self):
        gray = np.full((6, 6), 90, np.uint8)
        file = save(message("rgb8", np.full((6, 6, 3), (10, 200, 10), np.uint8)))
        try:
            pixels = self.pixels(sheet([gray, file], width=20, height=20))
        finally:
            os.unlink(file)
        np.testing.assert_array_equal(pixels[10, 10], (90, 90, 90))
        np.testing.assert_array_equal(pixels[10, 34], (10, 200, 10))
        for refused in (lambda: sheet([]), lambda: sheet([gray], ["one", "two"]), lambda: sheet([gray.astype(float)]), lambda: sheet([gray], None, 0)):
            with self.assertRaises(ValueError):
                refused()


def stamped(seconds):
    return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=seconds, nanosec=0)))


class Stream:
    buffer, latest = (), None

    def __init__(self, stamps):
        self.messages, self.closed = [stamped(s) for s in stamps], False

    async def next(self, timeout_s=None):
        if not self.messages:
            await asyncio.sleep(3600)
        return self.messages.pop(0)

    def close(self):
        self.closed = True


def camera(**streams):
    """A camera device whose topics are these streams."""
    catalog = {f"camera.{name}": {"timeout_s": 1, "direction": "output", "stream": stream} for name, stream in streams.items()}
    return Device(SimpleNamespace(catalog=catalog, topics={}, operation=lambda reference, transport=None: catalog[reference],
                                  subscribe=lambda spec, depth: spec["stream"]), "camera")


class CameraFrames(unittest.IsolatedAsyncioTestCase):
    async def test_rgb_reads_one_image_and_closes_its_stream(self):
        image = Stream([4])
        self.assertEqual(await frame(camera(image=image)), (stamped(4), None))
        self.assertTrue(image.closed)

    async def test_rgbd_pairs_image_and_depth_with_equal_stamps(self):
        image, depth = Stream([1, 2, 3]), Stream([2])
        color, registered = await frame(camera(image=image, depth=depth))
        self.assertEqual((color.header.stamp.sec, registered.header.stamp.sec), (2, 2))
        self.assertTrue(image.closed and depth.closed)

    async def test_unpaired_streams_time_out_and_close(self):
        image, depth = Stream([1]), Stream([2])
        with self.assertRaises(TimeoutError):
            await frame(camera(image=image, depth=depth), timeout_s=.05)
        self.assertTrue(image.closed and depth.closed)


if __name__ == "__main__":
    unittest.main()
