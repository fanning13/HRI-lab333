"""The laptop preview never imports the Reachy connection."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from disco_moo_laptop.simulate import LaptopMotion


class LaptopMotionTests(unittest.TestCase):
    def test_perform_records_the_action_key_without_moving(self):
        motion = LaptopMotion()
        with patch("disco_moo_laptop.simulate.time.sleep"):
            motion.perform("nod")
            motion.oops()
            motion.reward()
        self.assertEqual(motion.performed, ["nod"])
        self.assertEqual(motion.oopses, 1)
        self.assertEqual(motion.celebrations, 1)

    def test_preview_module_does_not_name_the_robot_connection(self):
        from pathlib import Path

        text = (Path(__file__).resolve().parent / "__main__.py").read_text(encoding="utf-8")
        self.assertNotIn("connect_reachy", text)
        self.assertNotIn("reachy_adapter", text)


if __name__ == "__main__":
    unittest.main()
