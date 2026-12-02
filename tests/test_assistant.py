import ctypes
import queue
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from slime_assistant.vision import (
    Template, Detector, Detection, Tracker, slice_window, z_ui_active,
    motion_snapshot, frame_motion, ground_signature, cliff_ahead
)
from slime_assistant.engine import Engine, Options
from slime_assistant import windows as win


class VisionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(21)
        self.image = rng.integers(30, 230, (40, 50, 3), dtype=np.uint8)
        cv2.ellipse(self.image, (25, 20), (20, 15), 0, 0, 360, (30, 190, 50), 2)
        self.detector = Detector([Template('slime', self.image)])

    def test_scaled_target_coordinates_and_roi(self):
        for scale in (.8, 1., 1.2):
            frame = np.zeros((400, 600, 3), np.uint8)
            target = cv2.resize(self.image, None, fx=scale, fy=scale)
            h, w = target.shape[:2]
            frame[160:160+h, 230:230+w] = target
            matches = self.detector.detect(frame, (.1, .1, .9, .9), .84)
            self.assertTrue(matches, scale)
            self.assertLessEqual(abs(matches[0].x - 230), 1)
            self.assertLessEqual(abs(matches[0].y - 160), 1)
            self.assertEqual([], self.detector.detect(frame, (0., 0., .2, .2), .84))

    def test_background_rejected(self):
        frame = np.random.default_rng(22).integers(0, 256, (400, 600, 3), dtype=np.uint8)
        self.assertEqual([], self.detector.detect(frame, (0., 0., 1., 1.), .84))

    def test_blank_template_rejected(self):
        with self.assertRaises(ValueError):
            Template('blank', np.zeros((40, 40, 3), np.uint8))

    def test_track_loss_requires_new_confirmations(self):
        tracker = Tracker()
        a = Detection(240, 160, 50, 40, .99, 'slime')
        for expected in (1, 2, 3):
            self.assertEqual(expected, tracker.update([a], (400, 600, 3))[1])
        self.assertEqual((None, 0), tracker.update([], (400, 600, 3)))
        self.assertEqual(1, tracker.update([a], (400, 600, 3))[1])

    def test_current_center_target_wins_over_previous_side_target(self):
        tracker = Tracker()
        side = Detection(450, 160, 50, 40, .99, 'slime')
        center = Detection(275, 180, 50, 40, .98, 'slime')
        tracker.update([side], (400, 600, 3))
        selected, hits = tracker.update([side, center], (400, 600, 3))
        self.assertIs(center, selected)
        self.assertEqual(1, hits)

    def test_switching_visible_slime_restarts_confirmation(self):
        tracker = Tracker()
        a = Detection(275, 180, 50, 40, .99, 'blue')
        b = Detection(275, 180, 50, 40, .99, 'green')
        for _ in range(3):
            tracker.update([a], (400, 600, 3))
        self.assertEqual(1, tracker.update([b], (400, 600, 3))[1])


class InputTests(unittest.TestCase):
    # All input primitives are mocked. These tests never click or type on the PC.
    def test_inactive_window_has_no_game_input(self):
        driver = win.Input()
        with patch.object(win, 'foreground', return_value=False), \
             patch.object(driver, '_mouse') as mouse, patch.object(driver, '_key') as key:
            self.assertFalse(driver.attack(123))
            self.assertFalse(driver.aim(123, 30, 10, True))
            self.assertFalse(driver.walk_pulse(123, threading.Event()))
            mouse.assert_not_called()
            key.assert_not_called()

    def test_walk_stop_releases_key(self):
        driver = win.Input()
        stop = threading.Event()
        stop.set()
        with patch.object(win, 'foreground', return_value=True), patch.object(driver, '_key') as key:
            driver.walk_pulse(123, stop)
            self.assertEqual([((0x57,), {}), ((0x57, True), {})], key.call_args_list)
            self.assertEqual(set(), driver.held)

    def test_camera_error_releases_button(self):
        driver = win.Input()
        with patch.object(win, 'foreground', return_value=True), patch.object(driver, '_center', return_value=True), \
             patch.object(driver, '_mouse', side_effect=[None, RuntimeError('test'), None]) as mouse:
            with self.assertRaises(RuntimeError):
                driver.aim(123, 30, 10, True)
            self.assertEqual(0x10, mouse.call_args_list[-1].args[0])
            self.assertFalse(driver.right)

    def test_windows_input_struct_layout(self):
        self.assertEqual(40 if ctypes.sizeof(ctypes.c_void_p) == 8 else 28, ctypes.sizeof(win.INPUT))


class EngineTests(unittest.TestCase):
    def run_fake(self, hunting=False, lose_focus=False, stop_key=False, blocked=None, enemies=True,
                 recover=False, first_fail=False, lose_target=False):
        events = queue.Queue()
        engine = Engine(events)
        windows = (win.Window(101, 1, 'account A'), win.Window(202, 2, 'account B'))
        engine.options = Options(windows, (), hunting=hunting, poll_interval=.01, auto_recover=recover)
        chosen, captures = [], []
        current = [999]
        failed = [False]

        def activate(hwnd):
            chosen.append(hwnd)
            current[0] = hwnd
            return True

        class Screen:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def grab(self, rect):
                captures.append(rect['left'])
                if first_fail and not failed[0]:
                    failed[0] = True
                    raise OSError('temporary capture failure')
                if len(captures) >= 9:
                    engine.stop()
                if lose_focus:
                    current[0] = 888
                return np.zeros((100, 150, 4), np.uint8)

        with patch('slime_assistant.engine.win.Input') as driver, \
             patch('slime_assistant.engine.win.available', return_value=True), \
             patch('slime_assistant.engine.win.activate', side_effect=activate), \
             patch('slime_assistant.engine.win.current_window', side_effect=lambda: current[0]), \
             patch('slime_assistant.engine.win.foreground', side_effect=lambda hwnd: current[0] == hwnd), \
             patch('slime_assistant.engine.win.capture_problem', side_effect=lambda hwnd, roi:
                   '가림' if hwnd == blocked and (not recover or current[0] != hwnd) else None), \
             patch('slime_assistant.engine.win.key_down', return_value=stop_key), \
             patch('slime_assistant.engine.win.client_rect', side_effect=lambda hwnd: {'left': hwnd}), \
             patch('slime_assistant.engine.Detector') as detector, \
             patch('slime_assistant.engine.mss.mss', return_value=Screen()):
            def detect(*args):
                if lose_target and len(captures) % 4 == 0:
                    return []
                height = 8 if lose_target else 20
                return [Detection(65, 50-height//2, 20, height, .99, 'slime')] if enemies else []
            detector.return_value.detect.side_effect = detect
            engine._run()
            if not hunting or lose_focus or stop_key or not enemies:
                for action in ('attack', 'aim', 'walk_pulse'):
                    getattr(driver.return_value, action).assert_not_called()
            driver.return_value.release.assert_called()
            attacks = [call.args[0] for call in driver.return_value.attack.call_args_list]
            engine.test_walk_calls = driver.return_value.walk_pulse.call_count
        return chosen, captures, attacks, list(events.queue), engine

    def test_detect_mode_monitors_both_without_activating_either(self):
        chosen, captures, attacks, events, _ = self.run_fake()
        self.assertEqual([], chosen)
        self.assertEqual([101, 202, 101, 202], captures[:4])
        self.assertEqual('stopped', events[-1][0])

    def test_focus_loss_stops_before_input(self):
        chosen, _, _, events, _ = self.run_fake(hunting=True, lose_focus=True)
        self.assertEqual([], chosen)
        self.assertTrue(any(kind == 'error' for kind, _ in events))

    def test_emergency_key_stops_before_input(self):
        chosen, captures, _, events, _ = self.run_fake(hunting=True, stop_key=True)
        self.assertEqual([], chosen)
        self.assertEqual([], captures)
        self.assertFalse(any(kind == 'error' for kind, _ in events))

    def test_both_accounts_confirm_and_attack_separately(self):
        chosen, captures, attacks, events, engine = self.run_fake(hunting=True)
        self.assertEqual([101, 202], chosen)
        self.assertEqual([101, 202], attacks)
        self.assertEqual({101: 1, 202: 1}, engine.frames.get_nowait()[3])
        self.assertFalse(any(kind == 'error' for kind, _ in events), events)

    def test_no_target_never_activates_windows(self):
        chosen, _, attacks, _, _ = self.run_fake(hunting=True, enemies=False)
        self.assertEqual([], chosen)
        self.assertEqual([], attacks)

    def test_covered_account_is_not_captured_or_activated(self):
        chosen, captures, attacks, events, _ = self.run_fake(hunting=True, blocked=101)
        self.assertNotIn(101, captures)
        self.assertNotIn(101, chosen)
        self.assertNotIn(101, attacks)
        self.assertTrue(any(kind == 'monitor' and data[1] == '가림' for kind, data in events))

    def test_recovery_reveals_account_and_confirms_before_attacking(self):
        chosen, captures, attacks, events, _ = self.run_fake(hunting=True, blocked=101, recover=True)
        self.assertEqual(101, chosen[0])
        self.assertIn(101, captures)
        self.assertIn(101, attacks)
        self.assertFalse(any(kind == 'error' for kind, _ in events), events)

    def test_detect_only_never_reveals_covered_windows(self):
        chosen, captures, attacks, events, _ = self.run_fake(blocked=101, recover=True)
        self.assertEqual([], chosen)
        self.assertNotIn(101, captures)

    def test_temporary_capture_error_keeps_other_account_running(self):
        chosen, captures, attacks, events, _ = self.run_fake(hunting=True, recover=True, first_fail=True)
        self.assertIn(202, attacks)
        self.assertTrue(any(kind == 'log' and 'temporary capture failure' in data for kind, data in events))
        self.assertFalse(any(kind == 'error' for kind, _ in events), events)

    def test_lost_target_does_not_walk_on_old_coordinates(self):
        _, _, _, events, engine = self.run_fake(hunting=True, lose_target=True)
        self.assertEqual(0, engine.test_walk_calls)
        self.assertFalse(any(kind == 'error' for kind, _ in events), events)


class ChaseTests(unittest.TestCase):
    def test_first_person_is_default_without_right_button(self):
        self.assertFalse(Options((), ()).right_aim)

    def test_turn_then_approach_then_attack_and_stop_on_loss(self):
        engine = Engine(queue.Queue())
        engine.options = Options((), (), hunting=True)
        state = {'seen': 10, 'attack_time': 0., 'scan_time': 0.}
        side = Detection(110, 40, 20, 20, .99, 'slime')
        far = Detection(65, 46, 20, 8, .99, 'slime')
        near = Detection(65, 40, 20, 20, .99, 'slime')
        self.assertEqual('aim', engine.action_for(side, 3, (100, 150, 3), state, 10)[0])
        self.assertEqual(('walk',), engine.action_for(far, 3, (100, 150, 3), state, 10))
        self.assertEqual(('attack',), engine.action_for(near, 3, (100, 150, 3), state, 10))
        self.assertIsNone(engine.action_for(near, 2, (100, 150, 3), state, 10))
        self.assertIsNone(engine.action_for(None, 0, (100, 150, 3), state, 10))


class LayoutTests(unittest.TestCase):
    def test_tiles_fit_without_overlap(self):
        for count in (1, 2, 3, 4, 6, 9):
            rects = win.tile_rects(count, (0, 0, 1920, 1040))
            self.assertEqual(count, len(rects))
            for n, (x, y, w, h) in enumerate(rects):
                self.assertLessEqual(x + w, 1920)
                self.assertLessEqual(y + h, 1040)
                for a, b, c, d in rects[n+1:]:
                    self.assertTrue(x + w <= a or a + c <= x or y + h <= b or b + d <= y)

    def test_union_rect_covers_nine_tiled_windows(self):
        rects = [{'left': x, 'top': y, 'width': w, 'height': h}
                 for x, y, w, h in win.tile_rects(9, (10, 20, 1920, 1040))]
        bounds = win.union_rect(rects)
        self.assertEqual({'left': 10, 'top': 20, 'width': 1920, 'height': 1038}, bounds)


class FastDetectorAndZTests(unittest.TestCase):
    def test_fast_template_and_color_blob_detection(self):
        slime = np.full((36, 44, 3), (20, 20, 20), np.uint8)
        cv2.ellipse(slime, (22, 18), (18, 14), 0, 0, 360, (240, 200, 30), -1)
        cv2.circle(slime, (16, 15), 3, (15, 15, 15), -1)
        cv2.circle(slime, (28, 15), 3, (15, 15, 15), -1)
        tpl = Template('blue_slime', slime)
        frame = np.full((300, 480, 3), (18, 22, 18), np.uint8)
        frame[120:156, 200:244] = slime
        for mode in ('fast_template', 'color_blob'):
            det = Detector([tpl], mode=mode)
            matches = det.detect(frame, (.05, .05, .95, .95), .80)
            self.assertTrue(matches, mode)
            self.assertLess(abs(matches[0].center[0] - 222), 10, mode)
            self.assertLess(abs(matches[0].center[1] - 138), 10, mode)
            blank = np.full((300, 480, 3), (18, 22, 18), np.uint8)
            self.assertEqual([], det.detect(blank, (.05, .05, .95, .95), .80), mode)

    def test_slice_window_extracts_exact_subregion(self):
        desktop = np.zeros((200, 300, 3), np.uint8)
        desktop[40:100, 50:150] = (10, 20, 30)
        part = slice_window(desktop, {'left': 100, 'top': 100, 'width': 300, 'height': 200},
                            {'left': 150, 'top': 140, 'width': 100, 'height': 60})
        self.assertEqual((60, 100, 3), part.shape)
        self.assertTrue(np.all(part == (10, 20, 30)))

    def test_cast_z_foreground_and_cursor_and_release(self):
        driver = win.Input()
        with patch.object(win, 'foreground', return_value=False), \
             patch.object(driver, '_key') as key:
            self.assertFalse(driver.cast_z(123))
            key.assert_not_called()

        with patch.object(win, 'foreground', return_value=True), \
             patch.object(win, 'key_down', return_value=False), \
             patch.object(driver, '_move_client', return_value=True) as move, \
             patch.object(driver, '_key') as key:
            self.assertTrue(driver.cast_z(123, stop=threading.Event(), target_point=(80, 60),
                                          aim_cursor=True, hold_seconds=0))
            move.assert_called_once_with(123, 80, 60)
            self.assertEqual([((0x5A,), {}), ((0x5A, True), {})], key.call_args_list)
            self.assertEqual(set(), driver.held)

    def test_z_skill_action_modes_and_cooldown(self):
        engine = Engine(queue.Queue())
        state = {'seen': 10, 'attack_time': 0., 'z_time': -1e9, 'scan_time': 0.}
        off_center_mid = Detection(115, 42, 16, 12, .99, 'slime')
        center_mid = Detection(67, 44, 16, 12, .99, 'slime')

        # 'center' mode aims before casting Z
        engine.options = Options((), (), hunting=True, use_z_skill=True, z_range_ratio=.08,
                                 z_aim_mode='center', confirm_frames=2)
        self.assertEqual('aim', engine.action_for(off_center_mid, 2, (100, 150, 3), state, 10)[0])
        self.assertEqual('z_skill', engine.action_for(center_mid, 2, (100, 150, 3), state, 10)[0])

        # 'cursor' and 'auto' modes cast Z immediately without turning camera
        for aim_mode in ('cursor', 'auto'):
            engine.options = Options((), (), hunting=True, use_z_skill=True, z_range_ratio=.08,
                                     z_aim_mode=aim_mode, confirm_frames=2)
            self.assertEqual('z_skill', engine.action_for(off_center_mid, 2, (100, 150, 3), state, 10)[0])

        # While Z is on 5s cooldown, falls back to walk or melee attack (when auto_attack=True)
        state['z_time'] = 8.0
        engine.options = Options((), (), hunting=True, use_z_skill=True, z_cooldown=5.0,
                                 z_range_ratio=.08, near_ratio=.16, z_aim_mode='center', confirm_frames=2,
                                 auto_attack=True)
        self.assertEqual(('walk',), engine.action_for(center_mid, 2, (100, 150, 3), state, 10))
        near = Detection(65, 40, 20, 20, .99, 'slime')
        self.assertEqual(('attack',), engine.action_for(near, 2, (100, 150, 3), state, 10))
        # With auto_attack=False (Z-only mode), melee click is suppressed while Z is cooling
        engine.options = Options((), (), hunting=True, use_z_skill=True, z_cooldown=5.0,
                                 z_range_ratio=.08, near_ratio=.16, z_aim_mode='center', confirm_frames=2,
                                 auto_attack=False)
        self.assertIsNone(engine.action_for(near, 2, (100, 150, 3), state, 10))
        # After 5s cooldown elapses, Z is ready again even when auto_attack=False
        self.assertEqual('z_skill', engine.action_for(center_mid, 2, (100, 150, 3), state, 13.1)[0])

    def test_fast_pipeline_single_grab_for_nine_windows(self):
        events = queue.Queue()
        engine = Engine(events)
        windows = tuple(win.Window(100 + i, i + 1, f'acc {i+1}') for i in range(9))
        rects = {w.hwnd: {'left': x, 'top': y, 'width': w_px, 'height': h_px}
                 for w, (x, y, w_px, h_px) in zip(windows, win.tile_rects(9, (0, 0, 1920, 1040)))}
        engine.options = Options(windows, (), hunting=False, poll_interval=.01,
                                 fast_pipeline=True, confirm_frames=2, use_z_skill=True)
        grab_rects = []

        class Screen:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def grab(self, rect):
                grab_rects.append(rect)
                return np.zeros((rect['height'], rect['width'], 4), np.uint8)

        detect_calls = [0]

        def fake_detect(*args):
            detect_calls[0] += 1
            if detect_calls[0] >= 18:
                engine.stop()
            return []

        with patch('slime_assistant.engine.win.Input') as driver, \
             patch('slime_assistant.engine.win.available', return_value=True), \
             patch('slime_assistant.engine.win.current_window', return_value=999), \
             patch('slime_assistant.engine.win.capture_problem', return_value=None), \
             patch('slime_assistant.engine.win.key_down', return_value=False), \
             patch('slime_assistant.engine.win.client_rect', side_effect=lambda hwnd: rects[hwnd]), \
             patch('slime_assistant.engine.Detector') as detector, \
             patch('slime_assistant.engine.mss.mss', return_value=Screen()):
            detector.return_value.detect.side_effect = fake_detect
            engine._run()
            # 2 full cycles across 9 windows = exactly 2 whole-screen grabs (NOT 18 per-window grabs)
            self.assertEqual(2, len(grab_rects))
            self.assertEqual(1920, grab_rects[0]['width'])
            self.assertEqual(18, detector.return_value.detect.call_count)
            driver.return_value.cast_z.assert_not_called()

    def test_fast_pipeline_z_priority_cooldown_and_stale_guard(self):
        events = queue.Queue()
        engine = Engine(events)
        windows = (win.Window(101, 1, 'far_walk'), win.Window(202, 2, 'z_ready'), win.Window(303, 3, 'z_lost'))
        rects = {
            101: {'left': 0, 'top': 0, 'width': 200, 'height': 150},
            202: {'left': 200, 'top': 0, 'width': 200, 'height': 150},
            303: {'left': 400, 'top': 0, 'width': 200, 'height': 150},
        }
        engine.options = Options(windows, (), hunting=True, poll_interval=.01,
                                 use_z_skill=True, z_cooldown=5.0, z_range_ratio=.08,
                                 z_aim_mode='cursor', fast_pipeline=True, focus_delay=0.,
                                 confirm_frames=2, turn_budget=.15, walk_seconds=.05, auto_recover=True)
        current = [999]
        activated = []
        cycle_counter = [0]

        def activate(hwnd):
            activated.append(hwnd)
            current[0] = hwnd
            return True

        class Screen:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def grab(self, rect):
                if rect['width'] == 600:
                    cycle_counter[0] += 1
                    if cycle_counter[0] >= 4:
                        engine.stop()
                frame = np.zeros((rect['height'], rect['width'], 4), np.uint8)
                # Tag each 200px band with its window id in channel 0 so detect knows which window it is
                if rect['width'] == 600:
                    frame[:, 0:200, 0] = 1
                    frame[:, 200:400, 0] = 2
                    frame[:, 400:600, 0] = 3
                else:
                    tag = 1 if rect['left'] == 0 else (2 if rect['left'] == 200 else 3)
                    frame[:, :, 0] = tag
                    frame[:, :, 1] = 1  # mark fresh re-observation
                return frame

        def fake_detect(frame, roi, threshold):
            tag = int(frame[0, 0, 0])
            is_fresh = int(frame[0, 0, 1]) == 1
            if tag == 1:
                # Far slime (height 6 / 150 = 0.04 < z_range_ratio 0.08): needs walk
                return [Detection(95, 72, 10, 6, .99, 'slime')]
            if tag == 2:
                # In Z range (height 18 / 150 = 0.12 >= 0.08)
                return [Detection(130, 66, 18, 18, .99, 'slime')]
            if tag == 3:
                # Disappears on fresh observe after activation! Must NOT cast Z!
                return [] if is_fresh else [Detection(130, 66, 18, 18, .99, 'slime')]
            return []

        with patch('slime_assistant.engine.win.Input') as driver, \
             patch('slime_assistant.engine.win.available', return_value=True), \
             patch('slime_assistant.engine.win.activate', side_effect=activate), \
             patch('slime_assistant.engine.win.current_window', side_effect=lambda: current[0]), \
             patch('slime_assistant.engine.win.foreground', side_effect=lambda hwnd: current[0] == hwnd), \
             patch('slime_assistant.engine.win.capture_problem', return_value=None), \
             patch('slime_assistant.engine.win.key_down', return_value=False), \
             patch('slime_assistant.engine.win.client_rect', side_effect=lambda hwnd: rects[hwnd]), \
             patch('slime_assistant.engine.Detector') as detector, \
             patch('slime_assistant.engine.mss.mss', return_value=Screen()):
            driver.return_value.cast_z.return_value = True
            detector.return_value.detect.side_effect = fake_detect
            engine._run()
            z_calls = [call.args[0] for call in driver.return_value.cast_z.call_args_list]
            # Window 202 cast Z exactly once (5s cooldown blocks repeat), window 303 never cast Z on stale target!
            self.assertEqual([202], z_calls)
            self.assertEqual(202, activated[0])  # Z-ready window beat far-walk window 101!
            self.assertEqual({101: 0, 202: 1, 303: 0}, engine.z_counts)

    def test_fast_pipeline_emergency_stop_blocks_input(self):
        events = queue.Queue()
        engine = Engine(events)
        windows = (win.Window(101, 1, 'acc 1'),)
        engine.options = Options(windows, (), hunting=True, fast_pipeline=True, use_z_skill=True)
        with patch('slime_assistant.engine.win.Input') as driver, \
             patch('slime_assistant.engine.win.key_down', return_value=True), \
             patch('slime_assistant.engine.mss.mss'):
            engine._run()
            driver.return_value.cast_z.assert_not_called()
            driver.return_value.walk_pulse.assert_not_called()
            driver.return_value.attack.assert_not_called()
            driver.return_value.release.assert_called()

    def test_z_ui_active_and_frame_motion(self):
        dark = np.full((200, 300, 3), 35, np.uint8)
        lit = dark.copy()
        lit[150:190, 240:285] = (60, 230, 240)
        z_roi = (240 / 300, 150 / 200, 285 / 300, 190 / 200)
        self.assertFalse(z_ui_active(dark, z_roi, .55)[0])
        self.assertTrue(z_ui_active(lit, z_roi, .55)[0])

        snap_a = motion_snapshot(dark, (.1, .1, .9, .9))
        snap_b = motion_snapshot(dark.copy(), (.1, .1, .9, .9))
        moved = np.full((200, 300, 3), 180, np.uint8)
        snap_c = motion_snapshot(moved, (.1, .1, .9, .9))
        self.assertLess(frame_motion(snap_a, snap_b), .1)
        self.assertGreater(frame_motion(snap_a, snap_c), 50.0)

    def test_evade_stuck_requires_foreground_and_releases_keys(self):
        driver = win.Input()
        with patch.object(win, 'foreground', return_value=False), \
             patch.object(driver, '_key') as key:
            self.assertFalse(driver.evade_stuck(123, threading.Event()))
            key.assert_not_called()

        with patch.object(win, 'foreground', return_value=True), \
             patch.object(win, 'key_down', return_value=False), \
             patch.object(driver, 'aim', return_value=True) as aim, \
             patch.object(driver, '_key') as key:
            self.assertTrue(driver.evade_stuck(123, threading.Event(), direction=-1, strafe_seconds=.05))
            vks = [c.args for c in key.call_args_list]
            self.assertEqual([(0x20,), (0x20, True), (0x41,), (0x41, True)], vks)
            self.assertEqual(set(), driver.held)
            aim.assert_called_once_with(123, -28, 0, False)

    def test_z_ui_modes_walk_until_active_and_fire_immediately(self):
        engine = Engine(queue.Queue())
        z_roi = (.8, .8, .95, .95)
        mid = Detection(67, 44, 16, 12, .99, 'slime')
        state = {'seen': 10, 'attack_time': 0., 'z_time': -1e9, 'scan_time': 0., 'z_ui_lit': False}

        # ui_only: when Z UI is OFF, keep walking even if slime size >= z_range_ratio
        engine.options = Options((), (), hunting=True, use_z_skill=True, z_range_ratio=.08,
                                 near_ratio=.20, confirm_frames=2, z_ui_roi=z_roi, z_ui_mode='ui_only')
        self.assertEqual(('walk',), engine.action_for(mid, 2, (100, 150, 3), state, 10))
        # When Z UI turns ON, fire Z immediately even if tree hides the slime (target=None)
        state['z_ui_lit'] = True
        self.assertEqual(('z_skill', None), engine.action_for(None, 0, (100, 150, 3), state, 10))

        # ui_and_slime: requires both Z UI ON and confirmed slime
        engine.options = Options((), (), hunting=True, use_z_skill=True, z_range_ratio=.08,
                                 near_ratio=.20, confirm_frames=2, z_ui_roi=z_roi, z_ui_mode='ui_and_slime')
        self.assertIsNone(engine.action_for(None, 0, (100, 150, 3), state, 10))
        self.assertEqual('z_skill', engine.action_for(mid, 2, (100, 150, 3), state, 10)[0])

    def test_anti_stuck_triggers_evade_on_static_walk_frames(self):
        events = queue.Queue()
        engine = Engine(events)
        windows = (win.Window(101, 1, 'acc 1'),)
        rects = {101: {'left': 0, 'top': 0, 'width': 200, 'height': 150}}
        engine.options = Options(windows, (), hunting=True, poll_interval=.01,
                                 fast_pipeline=True, focus_delay=0., confirm_frames=1,
                                 turn_budget=.25, walk_seconds=.05, near_ratio=.25,
                                 anti_stuck=True, auto_recover=True)
        current = [101]
        evades = []

        class Screen:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def grab(self, rect):
                return np.full((rect['height'], rect['width'], 4), 80, np.uint8)

        def fake_evade(hwnd, stop, direction=1, right_button=False):
            evades.append((hwnd, direction))
            engine.stop()
            return True

        with patch('slime_assistant.engine.win.Input') as driver, \
             patch('slime_assistant.engine.win.available', return_value=True), \
             patch('slime_assistant.engine.win.activate', return_value=True), \
             patch('slime_assistant.engine.win.current_window', side_effect=lambda: current[0]), \
             patch('slime_assistant.engine.win.foreground', return_value=True), \
             patch('slime_assistant.engine.win.capture_problem', return_value=None), \
             patch('slime_assistant.engine.win.key_down', return_value=False), \
             patch('slime_assistant.engine.win.client_rect', side_effect=lambda hwnd: rects[hwnd]), \
             patch('slime_assistant.engine.Detector') as detector, \
             patch('slime_assistant.engine.mss.mss', return_value=Screen()):
            driver.return_value.evade_stuck.side_effect = fake_evade
            # Always sees far slime -> walks repeatedly -> identical frames -> triggers evade!
            detector.return_value.detect.return_value = [Detection(94, 70, 12, 10, .99, 'slime')]
            engine._run()
            self.assertEqual([(101, 1)], evades)

    def test_cliff_ahead_detects_void_and_ignores_slime_at_feet(self):
        rng = np.random.default_rng(7)
        # Safe textured green grass ground
        grass = np.zeros((200, 300, 3), np.uint8)
        grass[:, :, 1] = rng.integers(110, 175, (200, 300), dtype=np.uint8)
        grass[:, :, 0] = rng.integers(30, 60, (200, 300), dtype=np.uint8)
        grass[:, :, 2] = rng.integers(30, 60, (200, 300), dtype=np.uint8)
        safe = ground_signature(grass)
        self.assertFalse(cliff_ahead(grass, safe, threshold=.58)[0])

        # Bright uniform sky/void ahead in lower-center band
        cliff = grass.copy()
        cliff[140:185, 85:215] = (245, 225, 195)
        self.assertTrue(cliff_ahead(cliff, safe, threshold=.58)[0])
        # A close slime covering our feet should NOT trigger false cliff alarm
        slime_at_feet = [Detection(90, 130, 120, 60, .95, 'slime')]
        self.assertFalse(cliff_ahead(cliff, safe, threshold=.58, detections=slime_at_feet)[0])

    def test_retreat_cliff_requires_foreground_and_releases_s_key(self):
        driver = win.Input()
        with patch.object(win, 'foreground', return_value=False), \
             patch.object(driver, '_key') as key:
            self.assertFalse(driver.retreat_cliff(123, threading.Event()))
            key.assert_not_called()

        with patch.object(win, 'foreground', return_value=True), \
             patch.object(win, 'key_down', return_value=False), \
             patch.object(driver, 'aim', return_value=True) as aim, \
             patch.object(driver, '_key') as key:
            self.assertTrue(driver.retreat_cliff(123, threading.Event(), back_seconds=.05, turn_dx=120))
            self.assertEqual([(0x53,), (0x53, True)], [c.args for c in key.call_args_list])
            self.assertEqual(set(), driver.held)
            self.assertEqual(3, aim.call_count)

    def test_cliff_guard_blocks_walk_and_triggers_retreat_in_engine(self):
        events = queue.Queue()
        engine = Engine(events)
        windows = (win.Window(101, 1, 'acc 1'),)
        rects = {101: {'left': 0, 'top': 0, 'width': 200, 'height': 150}}
        engine.options = Options(windows, (), hunting=True, poll_interval=.01,
                                 fast_pipeline=True, focus_delay=0., confirm_frames=1,
                                 turn_budget=.25, walk_seconds=.05, near_ratio=.25,
                                 cliff_guard=True, cliff_threshold=.55, auto_recover=True)
        rng = np.random.default_rng(11)
        grass = np.zeros((150, 200, 4), np.uint8)
        grass[:, :, 1] = rng.integers(120, 180, (150, 200), dtype=np.uint8)
        grass[:, :, 0] = 35
        grass[:, :, 2] = 35
        cliff = grass.copy()
        cliff[100:145, 50:150, :3] = (240, 230, 220)
        grabs = [0]
        retreats = []

        class Screen:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def grab(self, rect):
                grabs[0] += 1
                # First frame establishes safe grass; subsequent frames show cliff ahead
                return grass if grabs[0] == 1 else cliff

        def fake_retreat(hwnd, stop, right_button=False, turn_dx=140):
            retreats.append((hwnd, turn_dx))
            engine.stop()
            return True

        with patch('slime_assistant.engine.win.Input') as driver, \
             patch('slime_assistant.engine.win.available', return_value=True), \
             patch('slime_assistant.engine.win.activate', return_value=True), \
             patch('slime_assistant.engine.win.current_window', return_value=101), \
             patch('slime_assistant.engine.win.foreground', return_value=True), \
             patch('slime_assistant.engine.win.capture_problem', return_value=None), \
             patch('slime_assistant.engine.win.key_down', return_value=False), \
             patch('slime_assistant.engine.win.client_rect', side_effect=lambda hwnd: rects[hwnd]), \
             patch('slime_assistant.engine.Detector') as detector, \
             patch('slime_assistant.engine.mss.mss', return_value=Screen()):
            driver.return_value.retreat_cliff.side_effect = fake_retreat
            # Far slime ahead -> normally walks, but cliff guard must block walk and retreat instead!
            detector.return_value.detect.return_value = [Detection(94, 55, 12, 10, .99, 'slime')]
            engine._run()
            self.assertEqual([(101, 140)], retreats)
            # On frame 1 of grass it might walk once or wait; once cliff appears it must retreat without falling!
            self.assertTrue(len(retreats) == 1)

    def test_pre_z_clicks_swings_twice_before_casting_z(self):
        events = queue.Queue()
        engine = Engine(events)
        window = win.Window(101, 1, 'acc 1')
        engine.options = Options((window,), (), hunting=True, use_z_skill=True,
                                 pre_z_clicks=2, pre_z_click_gap=0.)
        state = {'attack_time': 0., 'z_time': -1e9}
        counts = {101: 0}
        z_counts = {101: 0}
        order = []

        class FakeDriver:
            def attack(self, hwnd):
                order.append(('attack', hwnd))
                return True

            def cast_z(self, hwnd, stop, target_point=None, aim_cursor=False):
                order.append(('z', hwnd, target_point))
                return True

        with patch('slime_assistant.engine.win.foreground', return_value=True), \
             patch('slime_assistant.engine.win.key_down', return_value=False):
            engine._execute_action(window, state, ('z_skill', (100, 80)), FakeDriver(), counts, z_counts)
            self.assertEqual([('attack', 101), ('attack', 101), ('z', 101, (100, 80))], order)
            self.assertEqual(2, counts[101])
            self.assertEqual(1, z_counts[101])

        # Focus loss before Z must abort without casting Z
        order.clear()
        with patch('slime_assistant.engine.win.foreground', side_effect=[True, False]), \
             patch('slime_assistant.engine.win.key_down', return_value=False):
            engine._execute_action(window, state, ('z_skill', (100, 80)), FakeDriver(), counts, z_counts)
            self.assertEqual([('attack', 101)], order)


if __name__ == '__main__':
    unittest.main()
