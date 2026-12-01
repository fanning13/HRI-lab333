"""Registry, detection, ordering, dry-run, and display tests.

Hardware is not required. Reachy pose tests use a fake ``goto_target``.
The Tk window test runs only when this Python has Tk.
"""

from __future__ import annotations

import ast
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from reachy_lego.game import Session
from reachy_lego.block_library import (
    ARUCO_DICTIONARY,
    BLOCK_ACTIONS,
    BY_ID,
    BY_KEY,
    MOVES,
    BlockAction,
    filename_for,
    marker_ids_for,
)
from reachy_lego.detection import MarkerHit, aruco_dictionary, detect_markers, order_hits
from reachy_lego.marker_sheet import (
    CARD_HEIGHT_CM,
    CARD_WIDTH_CM,
    PRINT_DPI,
    card_layout,
    render_marker_sheet,
    write_marker_pack,
)
from reachy_lego.motion import RecordingMotion
from reachy_lego.runner import AppState, Analysis, perform_sequence, run_frame, scan_allowed
from reachy_lego.sequence import code_listing, natural_language, resolve_hits


PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parent
EXPECTED = (
    (10, "Ear to shoulder", "head.move(roll=15)", "head_tilt_roll"),
    (11, "Ear to shoulder", "head.move(roll=15)", "head_tilt_roll"),
    (12, "Grid snap", "head.move(pitch=20, yaw=20)", "grid_snap"),
    (13, "Grid snap", "head.move(pitch=20, yaw=20)", "grid_snap"),
    (14, "Rectangle", "head.move(roll=-6.9, y=0.035, z=0.015)", "jackson_square"),
    (15, "Rectangle", "head.move(roll=-6.9, y=0.035, z=0.015)", "jackson_square"),
    (16, "Pendulum", "head.move(roll=-25)", "pendulum_swing"),
    (17, "Pendulum", "head.move(roll=-25)", "pendulum_swing"),
    (18, "Peekaboo", "head.move(pitch=20, y=0.015, z=-0.020)", "side_peekaboo"),
    (19, "Peekaboo", "head.move(pitch=20, y=0.015, z=-0.020)", "side_peekaboo"),
)


def _hit(marker_id: int, y: float, x: float = 0.0) -> MarkerHit:
    corners = np.array(
        [[x, y], [x + 10, y], [x + 10, y + 10], [x, y + 10]],
        dtype=np.float64,
    )
    return MarkerHit(marker_id, corners)


def _stack(marker_ids: list[int], side: int = 200, gap: int = 90) -> np.ndarray:
    margin = 50
    height = margin + len(marker_ids) * (side + gap)
    canvas = np.full((height, side + 2 * margin), 255, dtype=np.uint8)
    dictionary = aruco_dictionary()
    for index, marker_id in enumerate(marker_ids):
        marker = cv2.aruco.generateImageMarker(dictionary, marker_id, side)
        y = margin + index * (side + gap)
        canvas[y : y + side, margin : margin + side] = marker
    return canvas


class RegistryTests(unittest.TestCase):
    def test_registry_matches_the_ten_actions(self):
        self.assertEqual(ARUCO_DICTIONARY, "DICT_6X6_250")
        self.assertEqual(len(BLOCK_ACTIONS), 10)
        found = tuple((item.marker_id, item.label, item.syntax, item.action_key) for item in BLOCK_ACTIONS)
        self.assertEqual(found, EXPECTED)
        self.assertEqual(len(set(BY_ID)), 10)
        self.assertEqual(len(MOVES), 5)
        self.assertEqual(set(BY_ID), {item[0] for item in EXPECTED})
        self.assertEqual(set(BY_KEY), {item[3] for item in EXPECTED})
        self.assertEqual([move.action_key for move in MOVES], [
            "head_tilt_roll",
            "grid_snap",
            "jackson_square",
            "pendulum_swing",
            "side_peekaboo",
        ])
        for action in BLOCK_ACTIONS:
            self.assertEqual(action.action_key, action.library_move)
            self.assertIn("tfrere/reachy-mini-move-previews", action.preview_url or "")
            self.assertTrue((action.preview_url or "").endswith(action.library_move + ".mp4"))
            self.assertIn("head.move(", action.motion_code)
            self.assertIn("antennas.move(left=", action.motion_code)
            self.assertIn("body.move(yaw=0)", action.motion_code)
            self.assertEqual(action.syntax, action.motion_code.splitlines()[0])
            self.assertTrue(action.description)
        self.assertEqual(marker_ids_for("head_tilt_roll"), (10, 11))
        self.assertEqual(marker_ids_for("side_peekaboo"), (18, 19))
        self.assertEqual(BY_ID[10].motion_code, BY_ID[11].motion_code)
        self.assertIn("roll=15", BY_ID[10].motion_code)
        self.assertIn("left=0.785, right=-0.785", BY_ID[10].motion_code)

    def test_filename_uses_id_and_action_key(self):
        self.assertEqual(filename_for(BY_ID[12]), "12_grid_snap.png")
        self.assertEqual(filename_for(BY_ID[13]), "13_grid_snap.png")


class DetectionTests(unittest.TestCase):
    def test_each_registered_marker_generates_and_detects(self):
        for action in BLOCK_ACTIONS:
            with self.subTest(marker_id=action.marker_id):
                sheet = render_marker_sheet(action)
                hits = detect_markers(sheet)
                self.assertEqual([hit.marker_id for hit in hits], [action.marker_id])

    def test_sheet_keeps_a_square_marker_and_puts_text_outside_it(self):
        action = BY_ID[14]
        width, height, margin, side = card_layout()
        marker = cv2.aruco.generateImageMarker(aruco_dictionary(), action.marker_id, side)
        sheet = render_marker_sheet(action)
        crop = sheet[margin : margin + side, margin : margin + side]
        np.testing.assert_array_equal(crop, marker)
        self.assertEqual(sheet.shape, (height, width))
        self.assertAlmostEqual(width / PRINT_DPI * 2.54, CARD_WIDTH_CM, delta=0.05)
        self.assertAlmostEqual(height / PRINT_DPI * 2.54, CARD_HEIGHT_CM, delta=0.05)
        self.assertGreater(sheet.shape[1], sheet.shape[0])
        self.assertEqual(crop.shape, (side, side))
        quiet = sheet[margin : margin + side, margin + side : margin + side + margin]
        self.assertTrue(np.all(quiet == 255))
        text_column = sheet[:, margin + side + margin :]
        ink = np.argwhere(text_column < 200)
        self.assertGreater(len(ink), 0)
        self.assertLess(int(ink[:, 1].min()), 8)

    def test_order_is_top_to_bottom_and_keeps_duplicate_ids(self):
        ordered = order_hits([_hit(12, 300), _hit(10, 10), _hit(10, 150, x=4)])
        self.assertEqual([(hit.marker_id, hit.center_y) for hit in ordered], [(10, 15.0), (10, 155.0), (12, 305.0)])

        frame = _stack([10, 10, 12])
        hits = detect_markers(frame)
        self.assertEqual([hit.marker_id for hit in hits], [10, 10, 12])
        self.assertLess(hits[0].center_y, hits[1].center_y)
        self.assertLess(hits[1].center_y, hits[2].center_y)

    def test_manifest_lists_dictionary_label_syntax_and_key(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = write_marker_pack(Path(directory))
            import json

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["dictionary"], ARUCO_DICTIONARY)
        self.assertEqual(
            [(row["marker_id"], row["label"], row["syntax"], row["action_key"]) for row in manifest["markers"]],
            list(EXPECTED),
        )
        self.assertEqual(manifest["width_cm"], CARD_WIDTH_CM)
        self.assertEqual(manifest["height_cm"], CARD_HEIGHT_CM)
        self.assertIn("facing", manifest["print_instructions"].lower())
        self.assertIn("square", manifest["print_instructions"].lower())
        self.assertIn("7 cm", manifest["print_instructions"])


class SequenceTests(unittest.TestCase):
    def test_duplicate_ids_stay_in_order(self):
        resolved = resolve_hits([_hit(10, 0), _hit(10, 40), _hit(12, 80)])
        self.assertTrue(resolved.ok)
        self.assertEqual([step.action_key for step in resolved.steps], ["head_tilt_roll", "head_tilt_roll", "grid_snap"])
        self.assertEqual(natural_language(resolved.steps), "1. Ear to shoulder\n2. Ear to shoulder\n3. Grid snap")
        self.assertEqual(
            code_listing(resolved.steps),
            "head.move(roll=15)\nhead.move(roll=15)\nhead.move(pitch=20, yaw=20)",
        )

    def test_listing_comes_from_the_registry_and_is_not_evaluated(self):
        import builtins

        evil = BlockAction(10, "Look left", "__import__('os').system('echo pwned')", "look_left")
        seen = []
        original_eval = builtins.eval
        original_exec = builtins.exec

        def guard_eval(*args, **kwargs):
            seen.append("eval")
            return original_eval(*args, **kwargs)

        def guard_exec(*args, **kwargs):
            seen.append("exec")
            return original_exec(*args, **kwargs)

        builtins.eval = guard_eval
        builtins.exec = guard_exec
        try:
            text = code_listing([evil, BY_ID[12]])
        finally:
            builtins.eval = original_eval
            builtins.exec = original_exec
        self.assertEqual(text, evil.syntax + "\n" + BY_ID[12].syntax)
        self.assertEqual(seen, [])

        roots = list(PACKAGE.glob("*.py")) + [REPO / "tools" / "generate_markers.py"]
        for path in roots:
            if path.name == "test_lego.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", "")
                self.assertNotIn(name, {"eval", "exec"}, path.name)

    def test_empty_and_unknown_sequences_do_not_move(self):
        motion = RecordingMotion()
        empty = run_frame(np.full((320, 320), 255, np.uint8), motion)
        self.assertEqual(empty.state, AppState.ERROR)
        self.assertEqual(motion.performed, [])
        self.assertEqual(motion.celebrations, 0)

        unknown_motion = RecordingMotion()
        unknown = run_frame(_stack([10, 42, 12]), unknown_motion)
        self.assertEqual(unknown.state, AppState.ERROR)
        self.assertIn("42", unknown.message)
        self.assertEqual(unknown.performed, ())
        self.assertEqual(unknown_motion.performed, [])
        self.assertEqual(unknown_motion.celebrations, 0)

        def refuse(action_key):
            raise AssertionError(action_key)

        motion.perform = refuse
        motion.celebrate = lambda: refuse("celebrate")
        rejected = perform_sequence(
            Analysis(False, "no", (), (), None),
            motion,
        )
        self.assertEqual(rejected.state, AppState.ERROR)

    def test_valid_sequence_runs_keys_then_celebrates(self):
        motion = RecordingMotion()
        seen = []

        def on_update(update):
            seen.append((update.state, len(motion.performed), motion.celebrations))

        result = run_frame(cv2.cvtColor(_stack([11, 15]), cv2.COLOR_GRAY2BGR), motion, on_update)
        self.assertEqual(result.state, AppState.READY)
        self.assertEqual(result.message, "Moo danced that stack.")
        self.assertEqual(motion.performed, ["head_tilt_roll", "jackson_square"])
        self.assertTrue(all("(" not in key for key in motion.performed))
        self.assertEqual(motion.celebrations, 0)
        self.assertEqual(
            code_listing(result.steps),
            "head.move(roll=15)\nhead.move(roll=-6.9, y=0.035, z=0.015)",
        )
        self.assertEqual(seen[0][0], AppState.SCANNING)
        self.assertLess(
            [item[0] for item in seen].index(AppState.SHOWING_SEQUENCE),
            [item[0] for item in seen].index(AppState.RUNNING),
        )
        showing = next(item for item in seen if item[0] == AppState.SHOWING_SEQUENCE)
        self.assertEqual(showing[1], 0)
        self.assertEqual(seen[-1][0], AppState.READY)
        self.assertEqual(seen[-1][1], 2)

    def test_movement_error_stops_before_celebration(self):
        steps = (BY_ID[10], BY_ID[12], BY_ID[13])
        motion = RecordingMotion(fail_on=1)
        result = perform_sequence(Analysis(True, "", steps, (), None), motion)
        self.assertEqual(result.state, AppState.ERROR)
        self.assertEqual(motion.performed, ["head_tilt_roll"])
        self.assertEqual(motion.celebrations, 0)

    def test_scan_button_policy(self):
        self.assertTrue(scan_allowed(AppState.READY, True))
        self.assertTrue(scan_allowed(AppState.ERROR, True))
        self.assertFalse(scan_allowed(AppState.READY, False))
        for state in (AppState.SCANNING, AppState.SHOWING_SEQUENCE, AppState.RUNNING, AppState.CELEBRATING):
            self.assertFalse(scan_allowed(state, True))


class MotionCommandTests(unittest.TestCase):
    def test_action_keys_match_the_registry(self):
        from reachy_lego.reachy_adapter import ACTION_HANDLERS

        self.assertEqual(set(ACTION_HANDLERS), set(BY_KEY))
        self.assertNotIn("celebrate", ACTION_HANDLERS)

    def test_commanded_signs_match_the_course_helpers(self):
        try:
            R, create_head_pose = _load_sdk_pose_helpers()
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        pose = create_head_pose(yaw=18, pitch=12, roll=0, degrees=True)
        roll, pitch, yaw = (
            float(value) for value in R.from_matrix(pose[:3, :3]).as_euler("xyz", degrees=True)
        )
        self.assertAlmostEqual(yaw, 18, delta=0.2)
        self.assertAlmostEqual(pitch, 12, delta=0.2)
        self.assertAlmostEqual(roll, 0, delta=0.2)
        from reachy_lego.reachy_adapter import (
            ANTENNA_CAP_RAD,
            BODY_TWIST_RAD,
            BODY_YAW_CAP_RAD,
            HEAD_YAW_DEG,
            ReachyMotion,
        )

        class FakeMini:
            def __init__(self):
                self.calls = []

            def goto_target(self, head=None, antennas=None, body_yaw=0.0, duration=0.5):
                yaw = pitch = roll = None
                if head is not None:
                    roll, pitch, yaw = (
                        float(value)
                        for value in R.from_matrix(head[:3, :3]).as_euler("xyz", degrees=True)
                    )
                self.calls.append(
                    {
                        "yaw": yaw,
                        "pitch": pitch,
                        "roll": roll,
                        "antennas": None if antennas is None else [float(value) for value in antennas],
                        "body_yaw": float(body_yaw),
                        "duration": float(duration),
                    }
                )

        def run(method_name: str):
            mini = FakeMini()
            getattr(ReachyMotion(mini), method_name)()
            return mini.calls

        def assert_bounded(calls):
            for call in calls:
                self.assertGreaterEqual(call["duration"], 0.5)
                self.assertLessEqual(abs(call["body_yaw"]), BODY_YAW_CAP_RAD + 1e-9)
                for antenna in call["antennas"]:
                    self.assertLessEqual(abs(antenna), ANTENNA_CAP_RAD + 1e-9)
                self.assertLessEqual(abs(call["yaw"]), HEAD_YAW_DEG + 0.2)
                self.assertLessEqual(abs(call["pitch"]), HEAD_YAW_DEG + 0.2)
                self.assertLessEqual(abs(call["roll"]), 10.2)

        left = run("look_left")
        assert_bounded(left)
        self.assertGreater(left[0]["yaw"], 10)
        self.assertAlmostEqual(left[-1]["yaw"], 0, delta=0.2)
        self.assertEqual(left[0]["body_yaw"], 0)

        right = run("look_right")
        assert_bounded(right)
        self.assertLess(right[0]["yaw"], -10)

        nod = run("nod")
        assert_bounded(nod)
        self.assertEqual(sum(call["pitch"] > 5 for call in nod), 1)
        self.assertAlmostEqual(nod[-1]["pitch"], 0, delta=0.2)

        look_up = run("look_up")
        assert_bounded(look_up)
        self.assertLess(look_up[0]["pitch"], -5)
        self.assertAlmostEqual(look_up[-1]["pitch"], 0, delta=0.2)

        look_down = run("look_down")
        assert_bounded(look_down)
        self.assertGreater(look_down[0]["pitch"], 5)

        tilt_left = run("tilt_left")
        assert_bounded(tilt_left)
        self.assertGreater(tilt_left[0]["roll"], 5)
        self.assertAlmostEqual(tilt_left[-1]["roll"], 0, delta=0.2)

        tilt_right = run("tilt_right")
        assert_bounded(tilt_right)
        self.assertLess(tilt_right[0]["roll"], -5)

        bounce = run("bounce")
        assert_bounded(bounce)
        self.assertLess(bounce[0]["pitch"], -5)
        self.assertGreater(bounce[1]["pitch"], 5)
        self.assertAlmostEqual(bounce[-1]["pitch"], 0, delta=0.2)

        shake = run("shake_head")
        assert_bounded(shake)
        self.assertGreater(shake[0]["yaw"], 10)
        self.assertLess(shake[1]["yaw"], -10)

        wiggle = run("wiggle_antennas")
        assert_bounded(wiggle)
        self.assertAlmostEqual(wiggle[0]["antennas"][0], 0.40, delta=0.001)
        self.assertAlmostEqual(wiggle[0]["antennas"][1], -0.40, delta=0.001)
        self.assertAlmostEqual(wiggle[-1]["antennas"][0], 0, delta=0.001)

        twist_left = run("body_twist_left")
        assert_bounded(twist_left)
        self.assertAlmostEqual(twist_left[0]["body_yaw"], BODY_TWIST_RAD, delta=0.001)
        self.assertAlmostEqual(twist_left[0]["yaw"], 0, delta=0.2)
        self.assertAlmostEqual(twist_left[-1]["body_yaw"], 0, delta=0.001)

        twist_right = run("body_twist_right")
        assert_bounded(twist_right)
        self.assertAlmostEqual(twist_right[0]["body_yaw"], -BODY_TWIST_RAD, delta=0.001)

        dance = run("celebrate")
        assert_bounded(dance)
        last = dance[-1]
        self.assertAlmostEqual(last["yaw"], 0, delta=0.2)
        self.assertAlmostEqual(last["pitch"], 0, delta=0.2)
        self.assertAlmostEqual(last["body_yaw"], 0, delta=0.001)
        self.assertEqual(last["antennas"], [0.0, 0.0])


class RuntimeTests(unittest.TestCase):
    def test_symlinks_libpython_where_the_camera_plugin_looks(self):
        import sys

        from reachy_lego import runtime

        source = runtime.libpython_dylib()
        if source is None:
            self.skipTest("this Python has no libpython dylib")
        with tempfile.TemporaryDirectory() as tmp:
            library_dir = Path(tmp)
            dest = runtime.expose_libpython(library_dir)
            self.assertEqual(dest, library_dir / source.name)
            self.assertTrue(dest.is_symlink())
            self.assertEqual(dest.resolve(), source.resolve())
            dest.unlink()
            dest.symlink_to(source)
            again = runtime.expose_libpython(library_dir)
            self.assertEqual(again, dest)


class ConnectionTests(unittest.TestCase):
    def test_no_address_is_hard_coded(self):
        for path in PACKAGE.glob("*.py"):
            if path.name.startswith("test_"):
                continue
            self.assertNotIn("192.168", path.read_text(encoding="utf-8"), path.name)

    def test_host_comes_from_the_cli_or_environment(self):
        try:
            from reachy_lego import connection
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        self.assertEqual(connection.resolve_robot_host("10.1.2.3"), "10.1.2.3")
        with patch.dict(os.environ, {"REACHY_IP": "10.9.8.7"}):
            self.assertEqual(connection.resolve_robot_host("  "), "10.9.8.7")
        with patch.object(connection, "load_dotenv", lambda *args, **kwargs: False):
            with patch.dict(os.environ, {"REACHY_IP": ""}):
                with self.assertRaises(RuntimeError) as caught:
                    connection.resolve_robot_host("")
        self.assertIn("REACHY_IP", str(caught.exception))

    def test_runtime_path_does_not_save_frames(self):
        runtime = (
            "detection.py",
            "runner.py",
            "gui.py",
            "frames.py",
            "connection.py",
            "reachy_adapter.py",
            "sequence.py",
            "block_library.py",
            "motion.py",
            "game.py",
            "audio.py",
            "previews.py",
            "__main__.py",
        )
        for name in runtime:
            text = (PACKAGE / name).read_text(encoding="utf-8")
            self.assertNotIn("imwrite", text, name)
            self.assertNotIn("save_frame", text, name)


class GuiTests(unittest.TestCase):
    def test_old_mac_tk_draws_the_camera_and_scan_state(self):
        try:
            import tkinter

            from reachy_lego.gui import compose_view, needs_drawn_window
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        with patch.dict(os.environ, {"DISCO_MOO_TK": ""}):
            self.assertTrue(needs_drawn_window())
        with patch.dict(os.environ, {"DISCO_MOO_TK": "1"}):
            self.assertEqual(needs_drawn_window(), tkinter.TkVersion < 8.6)
        image, button = compose_view(
            AppState.SCANNING,
            "Scanning the stack.",
            "Connected to Reachy",
            np.zeros((40, 40, 3), dtype=np.uint8),
            (),
            None,
            "",
            False,
        )
        self.assertEqual(image.shape[1], 1280)
        self.assertEqual(image.shape[2], 3)
        x0, y0, x1, y1 = button
        self.assertGreater(y1, y0)
        self.assertTrue(np.any(image[y0 + 4:y1 - 4, x0 + 4:x1 - 4] != image[0, 0]))
    def test_dry_run_window_shows_the_sequence_and_records_keys(self):
        try:
            import tkinter
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))
        from reachy_lego.frames import StillFrames
        from reachy_lego.gui import LegoApp

        frame = cv2.cvtColor(_stack([10, 12]), cv2.COLOR_GRAY2BGR)
        motion = RecordingMotion(pause_s=0)
        try:
            app = LegoApp(StillFrames(frame), motion, dry_run=True, camera_ready=True)
        except tkinter.TclError as exc:
            self.skipTest(str(exc))

        def finish_if_done():
            done = (
                AppState.SCANNING in app.state_log
                and not app._worker_running
                and app.state in (AppState.READY, AppState.ERROR)
            )
            if done:
                app.snapshot = {
                    "message": app.message_var.get(),
                    "program": app.program.get("1.0", "end"),
                    "recorded": app.recorded_var.get(),
                    "button": str(app.scan_button["state"]),
                }
                app.after(150, app.destroy)
                return
            app.after(40, finish_if_done)

        app.after(100, app._on_scan)
        app.after(40, finish_if_done)
        app.after(10000, app.destroy)
        app.mainloop()

        self.assertEqual(app.state, AppState.READY)
        self.assertEqual(app.snapshot["message"], "Played from the top block down.")
        self.assertEqual(motion.performed, ["head_tilt_roll", "grid_snap"])
        self.assertEqual(motion.celebrations, 0)
        self.assertIn("Grid snap", app.snapshot["program"])
        self.assertIn("head.move(pitch=20, yaw=20)", app.snapshot["program"])
        self.assertIn("head.move(roll=15)", app.snapshot["program"])
        self.assertIn("grid_snap", app.snapshot["recorded"])
        self.assertEqual(app.snapshot["button"], "normal")
        names = [state for state in app.state_log]
        self.assertLess(names.index(AppState.SCANNING), names.index(AppState.SHOWING_SEQUENCE))
        self.assertLess(names.index(AppState.SHOWING_SEQUENCE), names.index(AppState.RUNNING))
        self.assertEqual(names[-1], AppState.READY)


class TaskTests(unittest.TestCase):
    def _steps(self, *keys: str) -> tuple:
        return tuple(BY_KEY[key] for key in keys)

    def test_task0_accepts_any_order(self):
        session = Session()
        self.assertEqual(session.part.key, "task0")
        plan = session.plan(self._steps("grid_snap", "pendulum_swing"))
        self.assertIsNone(plan.matched)
        self.assertEqual(plan.ending, "none")
        self.assertEqual(plan.message, "Played from the top block down.")

    def test_task1_compares_the_dance(self):
        from reachy_lego.game import TASK1_TARGET

        session = Session()
        session.press("1")
        self.assertEqual(session.part.target, TASK1_TARGET)
        swapped = list(TASK1_TARGET)
        swapped[1], swapped[2] = swapped[2], swapped[1]
        wrong = session.plan(self._steps(*swapped))
        self.assertEqual(wrong.ending, "oops")
        self.assertFalse(wrong.matched)
        self.assertEqual(wrong.marks[0], "match")
        self.assertEqual(wrong.marks[1], "wrong")
        self.assertIn("Step 2", wrong.message)
        session.press("h")
        neutral = session.plan(self._steps(*swapped))
        self.assertEqual(
            neutral.message,
            "That's not the right order. Step 2 does not match the dance. Scan again to try.",
        )
        self.assertIn("Scan again to try.", wrong.message)
        match = session.plan(self._steps(*TASK1_TARGET))
        self.assertTrue(match.matched)
        self.assertEqual(match.message, "Task 1 complete! That is the right order.")

    def test_task2_snippet_matches_the_registry(self):
        from reachy_lego.game import TASK1_TARGET, TASK2_TARGET

        session = Session()
        session.press("2")
        self.assertEqual(session.part.target, TASK2_TARGET)
        self.assertNotEqual(session.part.target, TASK1_TARGET)
        self.assertEqual(
            session.part.snippet,
            "\n".join(BY_KEY[key].syntax for key in TASK2_TARGET),
        )
        self.assertEqual(
            tuple(step.syntax for step in session.part.actions),
            tuple(session.part.snippet.splitlines()),
        )

    def test_dances_cover_their_tracks_and_the_list_follows_the_step(self):
        from reachy_lego.audio import TRACK_SPAN
        from reachy_lego.films import MOVE_SECONDS, place_on_timeline
        from reachy_lego.game import TASK1_TARGET, TASK2_TARGET
        from reachy_lego.gui import program_scroll

        self.assertEqual(TRACK_SPAN["task0"], (77.0, 30.0))
        self.assertEqual(TRACK_SPAN["task1"], (65.0, 15.0))
        self.assertEqual(TRACK_SPAN["task2"], (30.0, 30.0))
        from reachy_lego.films import fitted_durations
        from reachy_lego.gui import _lesson_lines

        self.assertEqual(len(TASK1_TARGET), 5)
        self.assertEqual(round(sum(fitted_durations(TASK1_TARGET)), 2), TRACK_SPAN["task1"][1])
        self.assertEqual(round(sum(fitted_durations(TASK2_TARGET, 30.0)), 2), TRACK_SPAN["task2"][1])
        lesson = _lesson_lines()
        self.assertEqual(sum(1 for row in lesson if row.startswith("10. ")), 1)
        self.assertIn("antennas.move(", "\n".join(lesson))
        self.assertIn("body.move(yaw=0)", "\n".join(lesson))
        self.assertEqual(place_on_timeline(TASK1_TARGET, MOVE_SECONDS, 0.0), (TASK1_TARGET[0], 0.0))
        card, gap, view = 100, 10, 250
        self.assertEqual(program_scroll(8, 0, view, card, gap), 0)
        offset = program_scroll(8, 6, view, card, gap)
        card_top = 6 * (card + gap)
        self.assertLessEqual(offset, card_top)
        from reachy_lego.gui import wheel_delta

        self.assertEqual(wheel_delta(0, 4), -4)
        self.assertEqual(wheel_delta(6, 1), -6)
        self.assertEqual(wheel_delta(0, -3), 3)
        self.assertGreaterEqual(offset + view, card_top + card)

    def test_replay_stops_after_three_shows(self):
        session = Session()
        session.press("1")
        self.assertIsNone(session.begin_demo())
        self.assertIsNone(session.begin_demo())
        self.assertIsNone(session.begin_demo())
        self.assertEqual(session.begin_demo(), "Moo already showed this dance 3 times.")

    def test_uploaded_tracks_are_used_and_a_missing_file_is_named(self):
        from reachy_lego.audio import MUSIC_DIR, TASK_TRACKS, missing_music_message, task_track

        for key, (name, limit) in TASK_TRACKS.items():
            path, found_limit = task_track(key)
            self.assertEqual(path, MUSIC_DIR / name)
            self.assertTrue(path.is_file(), name)
            self.assertEqual(found_limit, limit)
            self.assertEqual(missing_music_message(key), "")
        with patch("reachy_lego.audio.MUSIC_DIR", Path("/tmp/no-such-music-library")):
            message = missing_music_message("task0")
        self.assertIn("Bee Gees - Stayin' Alive - KidCutUp Club Edit.mp3", message)

    def test_each_task_plays_one_minute_and_the_steps_are_buttons(self):
        import time

        from reachy_lego.audio import bind_speaker, play_task_music, playback, stop_task_music
        from reachy_lego.gui import compose_view, step_boxes

        played: list[str] = []
        bind_speaker(lambda path: played.append(path), lambda: None)
        try:
            with patch("reachy_lego.audio._minute_clip", side_effect=lambda _key, path: path):
                note = play_task_music("task1")
                self.assertEqual(note, "")
                deadline = time.monotonic() + 2
                state = playback()
                while time.monotonic() < deadline and not state.active:
                    time.sleep(0.02)
                    state = playback()
            self.assertTrue(played)
            state = playback()
            self.assertEqual(state.part_key, "task1")
            self.assertEqual(state.title, "I'm Every Woman")
            self.assertEqual(state.artist, "Chaka Khan")
            self.assertEqual(state.duration, 15.0)
            self.assertTrue(state.active)
        finally:
            stop_task_music()
            bind_speaker(None, None)
        compose_view(AppState.READY, "", "Task 1 · Reverse · Encouraging", None, (), None, "", True)
        self.assertEqual([index for index, _box in step_boxes()], [0, 1, 2])
        from reachy_lego.gui import player_boxes

        self.assertEqual([action for action, _box in player_boxes()], ["mute", "play", "replay"])

    def test_clicks_map_onto_a_picture_drawn_at_retina_size(self):
        from reachy_lego.gui import picture_point

        # A 1000x600-point window at (100, 50) showing a 2000x1200 picture.
        self.assertEqual(picture_point((100 + 750, 50 + 450), (100, 50), (1000, 600), (2000, 1200)), (1500, 300))
        self.assertIsNone(picture_point((90, 60), (100, 50), (1000, 600), (2000, 1200)))

    def test_render_scale_is_sharp_and_can_be_overridden(self):
        from reachy_lego import gui

        with patch.dict(os.environ, {"DISCO_MOO_SCALE": "3"}):
            self.assertEqual(gui.render_scale(1470), 3.0)
        with patch.object(gui, "_RENDER_SCALE", 0.0), patch.dict(os.environ, {"DISCO_MOO_SCALE": ""}):
            self.assertEqual(gui.render_scale(1470), 1.0)
        with patch.object(gui, "_RENDER_SCALE", 1.0), patch.dict(os.environ, {"DISCO_MOO_SCALE": ""}):
            self.assertEqual(gui.render_scale(1920), 2.0)

    def test_move_library_opens_with_every_move(self):
        from reachy_lego import gui
        from reachy_lego.block_library import MOVES

        gui.toggle_library(False)
        gui.compose_view(AppState.READY, "", "Task 1 · Reverse · Encouraging", None, (), None, "", True)
        self.assertEqual([name for name, _box in gui.library_boxes()], ["toggle"])
        try:
            self.assertTrue(gui.toggle_library())
            gui.compose_view(AppState.READY, "", "Task 1 · Reverse · Encouraging", None, (), None, "", True)
            self.assertIn("close", [name for name, _box in gui.library_boxes()])
            keys = [key for key, _box in gui._VIDEO_SLOTS]
            self.assertEqual(sorted(keys), sorted(action.action_key for action in MOVES))
        finally:
            gui.toggle_library(False)

    def test_player_can_pause_replay_and_mute(self):
        import time

        from reachy_lego.audio import (
            bind_speaker,
            bind_volume,
            control_player,
            play_task_music,
            playback,
            stop_task_music,
        )

        played: list[str] = []
        stopped: list[str] = []
        volumes: list[int] = []
        bind_speaker(lambda path: played.append(path), lambda: stopped.append("stop"))
        bind_volume(lambda level: volumes.append(level), lambda: 55)
        try:
            with patch("reachy_lego.audio._minute_clip", side_effect=lambda _key, path: path):
                play_task_music("task0")
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline and not playback().active:
                    time.sleep(0.02)
                self.assertTrue(playback().active)
                control_player("play")
                self.assertTrue(playback().paused)
                self.assertFalse(playback().active)
                self.assertTrue(stopped)
                played.clear()
                control_player("replay")
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline and not playback().active:
                    time.sleep(0.02)
                self.assertTrue(played)
                self.assertFalse(playback().paused)
                control_player("mute")
                self.assertEqual(volumes, [0])
                self.assertTrue(playback().muted)
                self.assertTrue(playback().active)
                control_player("mute")
                self.assertEqual(volumes, [0, 55])
                self.assertFalse(playback().muted)
        finally:
            stop_task_music()
            bind_speaker(None, None)
            bind_volume(None, None)


def _load_sdk_pose_helpers():
    """Load ``create_head_pose`` without importing ReachyMini.

    Importing the top-level package pulls in GStreamer. Pose checks only
    need the SDK's Euler helper, which does not.
    """
    import importlib.util
    import sys
    import types

    util_dir = None
    for entry in sys.path:
        candidate = Path(entry) / "reachy_mini" / "utils"
        if (candidate / "rotation.py").is_file():
            util_dir = candidate
            break
    if util_dir is None:
        raise ModuleNotFoundError("reachy_mini.utils")

    package_name = "reachy_mini"
    if package_name not in sys.modules:
        package = types.ModuleType(package_name)
        package.__path__ = [str(util_dir.parent)]
        package.__package__ = package_name
        sys.modules[package_name] = package

    module_name = "reachy_mini.utils"
    spec = importlib.util.spec_from_file_location(
        module_name,
        util_dir / "__init__.py",
        submodule_search_locations=[str(util_dir)],
    )
    if spec is None or spec.loader is None:
        raise ModuleNotFoundError(module_name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.R, module.create_head_pose


if __name__ == "__main__":
    unittest.main()
