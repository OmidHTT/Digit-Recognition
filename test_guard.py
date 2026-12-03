import io
import unittest

from PIL import Image, ImageDraw

from guard import GuardError, RateLimiter, guard_image


def _to_image(img, fmt="PNG"):
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    buf.seek(0)
    return Image.open(buf)


def _digit_like():
    img = Image.new("L", (120, 120), 0)
    d = ImageDraw.Draw(img)
    d.line([(60, 20), (60, 100)], fill=255, width=12)
    return _to_image(img)


class GuardTests(unittest.TestCase):
    def test_accepts_digit_like_png(self):
        guard_image(_digit_like())

    def test_rejects_bmp(self):
        img = _to_image(Image.new("L", (120, 120), 0), fmt="BMP")
        with self.assertRaises(GuardError) as cm:
            guard_image(img)
        self.assertEqual(cm.exception.status, 415)

    def test_rejects_too_small(self):
        img = _to_image(Image.new("L", (8, 8), 0))
        with self.assertRaises(GuardError) as cm:
            guard_image(img)
        self.assertEqual(cm.exception.status, 422)

    def test_rejects_extreme_aspect(self):
        img = _to_image(Image.new("L", (400, 40), 0))
        with self.assertRaises(GuardError):
            guard_image(img)

    def test_rejects_blank_white(self):
        img = _to_image(Image.new("L", (120, 120), 255))
        with self.assertRaises(GuardError) as cm:
            guard_image(img)
        self.assertIn("blank", cm.exception.message)

    def test_rejects_blank_black(self):
        img = _to_image(Image.new("L", (120, 120), 0))
        with self.assertRaises(GuardError) as cm:
            guard_image(img)
        self.assertIn("blank", cm.exception.message)

    def test_rejects_mostly_filled(self):
        img = Image.new("L", (120, 120), 0)
        d = ImageDraw.Draw(img)
        d.rectangle([5, 5, 114, 114], fill=255)
        with self.assertRaises(GuardError) as cm:
            guard_image(_to_image(img))
        self.assertIn("does not look like a digit", cm.exception.message)


class RateLimiterTests(unittest.TestCase):
    def test_blocks_after_limit(self):
        rl = RateLimiter(limit=3, window=60)
        self.assertTrue(rl.allow("ip1"))
        self.assertTrue(rl.allow("ip1"))
        self.assertTrue(rl.allow("ip1"))
        self.assertFalse(rl.allow("ip1"))

    def test_keys_are_independent(self):
        rl = RateLimiter(limit=1, window=60)
        self.assertTrue(rl.allow("ip1"))
        self.assertTrue(rl.allow("ip2"))


if __name__ == "__main__":
    unittest.main()