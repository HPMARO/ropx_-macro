from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
import time

import mss
import numpy as np

from .vision import (
    Detector, Tracker, preview, dashboard, slice_window, z_ui_active,
    motion_snapshot, frame_motion, DEFAULT_GROUND_ROI, ground_signature, cliff_ahead
)
from . import windows as win


@dataclass(frozen=True)
class Options:
    targets: tuple
    templates: tuple
    roi: tuple = (.08, .10, .88, .74)
    threshold: float = .84
    hunting: bool = False
    poll_interval: float = .25
    auto_approach: bool = True
    auto_scan: bool = False
    right_aim: bool = False
    near_ratio: float = .16
    camera_gain: float = .20
    attack_interval: float = .65
    auto_recover: bool = True
    # 8~9 account fast Z-skill pipeline options (unverified defaults until live calibration)
    use_z_skill: bool = False
    z_cooldown: float = 5.0
    z_range_ratio: float = .06
    z_aim_mode: str = 'center'  # 'center' | 'cursor' | 'auto'
    fast_pipeline: bool = False
    focus_delay: float = .12
    confirm_frames: int = 3
    turn_budget: float = .50
    walk_seconds: float = .10
    detector_mode: str = 'template'  # 'template' | 'fast_template' | 'color_blob'
    z_ui_roi: tuple | None = None
    z_ui_mode: str = 'off'  # 'off' | 'ui_only' | 'ui_and_slime'
    z_ui_threshold: float = .55
    anti_stuck: bool = False
    cliff_guard: bool = False
    ground_roi: tuple = DEFAULT_GROUND_ROI
    cliff_threshold: float = .58
    auto_attack: bool = True  # True: mix melee sword clicks while Z cools; False: Z-only (no clicks)
    pre_z_clicks: int = 0  # Sword clicks right before casting Z (GUI default 2: clear near slime so Z pulls far slime)
    pre_z_click_gap: float = .12


class ObservationError(RuntimeError):
    pass


class Engine:
    def __init__(self, events):
        self.events = events
        self.frames = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.thread = None
        self.options = None
        self.z_counts = {}

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, options):
        if self.running:
            raise RuntimeError('이미 실행 중입니다.')
        if not options.targets:
            raise ValueError('대상 창이 없습니다.')
        self.options = options
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    def put_frame(self, value):
        try:
            self.frames.get_nowait()
        except queue.Empty:
            pass
        self.frames.put_nowait(value)

    def interrupted(self):
        if win.key_down(0x78):
            self.stop_event.set()
        return self.stop_event.is_set()

    def z_ready(self, state, now):
        o = self.options
        return o.use_z_skill and (now - state.get('z_time', -1e9) >= o.z_cooldown)

    def action_for(self, target, hits, shape, state, now):
        o = self.options
        cliff_hits = state.get('cliff_hits', 0) if o.cliff_guard else 0
        # Highest safety guard: back away & turn around when cliff/void is confirmed ahead.
        if cliff_hits >= 2:
            return ('retreat', state.get('cliff_dir', 1))
        if o.anti_stuck and state.get('stuck_count', 0) >= 2 and cliff_hits == 0:
            return ('evade', state.get('evade_dir', 1))
        use_z_ui = o.use_z_skill and o.z_ui_roi is not None and o.z_ui_mode != 'off'
        z_lit = bool(state.get('z_ui_lit', False))
        # 'ui_only': fire Z immediately whenever the game's Z HUD icon activates (even if trees obscure slime)
        if use_z_ui and o.z_ui_mode == 'ui_only' and self.z_ready(state, now) and z_lit:
            return ('z_skill', target.center if target else None)
        if target and hits >= o.confirm_frames:
            h, w = shape[:2]
            tx, ty = target.center
            ex, ey = tx - w / 2, ty - h / 2
            aligned = abs(ex) <= w * .07 and abs(ey) <= h * .12
            size_ratio = target.h / max(1, h)
            z_allowed = False
            if use_z_ui:
                if o.z_ui_mode == 'ui_and_slime':
                    z_allowed = self.z_ready(state, now) and z_lit and size_ratio >= o.z_range_ratio
            else:
                z_allowed = self.z_ready(state, now) and size_ratio >= o.z_range_ratio
            if z_allowed:
                if o.z_aim_mode in ('cursor', 'auto') or aligned:
                    return ('z_skill', target.center)
                return ('aim', max(-45, min(45, round(ex * o.camera_gain))),
                        max(-35, min(35, round(ey * o.camera_gain))))
            if not aligned:
                return ('aim', max(-45, min(45, round(ex * o.camera_gain))),
                        max(-35, min(35, round(ey * o.camera_gain))))
            if size_ratio < o.near_ratio:
                # Immediately stop walking forward on the first suspected cliff frame.
                if cliff_hits >= 1:
                    return None
                return ('walk',) if o.auto_approach else None
            if o.auto_attack and now - state['attack_time'] >= o.attack_interval:
                return ('attack',)
        scan_wait = 1.2 if o.fast_pipeline else 2.0
        if not target and o.auto_scan and now - state['seen'] > scan_wait and now - state['scan_time'] > .5:
            return ('scan', 35, 0)
        return None

    def priority_for(self, action, state, now):
        """Lower tuple = higher priority in the 8~9 account Z pipeline."""
        kind = action[0]
        last_turn = state.get('last_turn', 0.)
        z_time = state.get('z_time', -1e9)
        if kind == 'retreat':
            return (-1, last_turn, 0.)
        if kind == 'z_skill':
            return (0, z_time, last_turn)
        if kind == 'attack':
            return (1, state['attack_time'], last_turn)
        if kind == 'evade':
            return (2, last_turn, 0.)
        if kind in ('aim', 'walk'):
            if self.z_ready(state, now):
                return (2, last_turn, z_time)
            return (3, last_turn, 0.)
        return (4, state['scan_time'], last_turn)

    def _process_frame(self, frame, rect, capture_time, detector, window, state):
        o = self.options
        stale_limit = max(1.5, o.turn_budget * 3.0) if o.fast_pipeline else 1.5
        if state['shape'] != frame.shape or capture_time - state['observed'] > stale_limit:
            state['tracker'].reset()
            state['shape'] = frame.shape
        matches = detector.detect(frame, o.roi, o.threshold)
        if o.z_ui_roi is not None and o.z_ui_mode != 'off':
            lit, score = z_ui_active(frame, o.z_ui_roi, o.z_ui_threshold)
            state['z_ui_lit'] = lit
            state['z_ui_score'] = score
        else:
            state['z_ui_lit'] = False
            state['z_ui_score'] = 0.0
        if o.cliff_guard:
            if state.get('safe_ground') is None:
                state['safe_ground'] = ground_signature(frame, o.ground_roi)
                state['cliff_hits'] = 0
                state['cliff_score'] = 0.0
            else:
                danger, c_score = cliff_ahead(frame, state['safe_ground'], o.ground_roi, o.cliff_threshold, matches)
                state['cliff_hits'] = state.get('cliff_hits', 0) + 1 if danger else 0
                state['cliff_score'] = c_score
        else:
            state['cliff_hits'] = 0
            state['cliff_score'] = 0.0
        if o.anti_stuck:
            snap = motion_snapshot(frame, o.roi)
            prev_walk_snap = state.get('walk_snap')
            if prev_walk_snap is not None:
                state['walk_snap'] = None
                if frame_motion(prev_walk_snap, snap) < 3.5:
                    state['stuck_count'] = state.get('stuck_count', 0) + 1
                else:
                    state['stuck_count'] = 0
            state['curr_snap'] = snap
        if (not win.available(window.hwnd, window.pid) or win.client_rect(window.hwnd) != rect
                or win.capture_problem(window.hwnd, o.roi)):
            raise ObservationError('관측 중 창이 가려지거나 위치가 바뀌었습니다.')
        if time.monotonic() - capture_time > .8:
            raise ObservationError('인식 지연: 기준 이미지 수·화면 크기를 줄여 보세요.')
        target, hits = state['tracker'].update(matches, frame.shape)
        state['observed'] = time.monotonic()
        if target:
            state['seen'] = time.monotonic()
        return frame, matches, target, hits

    def observe(self, screen, detector, window, state):
        o = self.options
        if self.interrupted():
            return None
        if not win.available(window.hwnd, window.pid):
            raise ObservationError('닫힘·최소화: 창을 다시 열면 확인을 재개합니다.')
        if win.capture_problem(window.hwnd, o.roi):
            raise ObservationError('아직 가려져 있거나 화면 밖에 있습니다.')
        capture_time = time.monotonic()
        rect = win.client_rect(window.hwnd)
        frame = np.array(screen.grab(rect))[:, :, :3].copy()
        return self._process_frame(frame, rect, capture_time, detector, window, state)

    def activate(self, window, driver):
        if self.interrupted():
            return False
        driver.release()
        already = win.foreground(window.hwnd)
        if not win.available(window.hwnd, window.pid) or not win.activate(window.hwnd):
            raise ObservationError('창 활성화 실패: 잠시 후 다시 시도합니다.')
        delay = 0. if already else max(0., self.options.focus_delay)
        if delay > 0 and (self.stop_event.wait(delay) or self.interrupted()):
            return False
        if self.interrupted():
            return False
        if not win.foreground(window.hwnd):
            raise ObservationError('활성화 직후 포커스가 바뀌었습니다.')
        return True

    def _record_failure(self, window, state, pictures, labels, driver, exc):
        driver.release()
        state['tracker'].reset()
        state['failures'] += 1
        delay = min(8, 2 ** min(3, state['failures'] - 1))
        state['retry_at'] = time.monotonic() + delay
        pictures.pop(window.hwnd, None)
        labels[window.hwnd] = f'RETRY IN {delay}s'
        self.events.put(('monitor', (window, f'{delay}초 후 재시도: {exc}')))
        self.events.put(('log', f'PID {window.pid}: {exc} / {delay}초 후 재시도'))

    def _execute_action(self, window, state, action, driver, counts, z_counts, walk_seconds=None):
        o = self.options
        kind = action[0]
        if kind == 'z_skill':
            for _ in range(max(0, o.pre_z_clicks)):
                if self.interrupted() or not win.foreground(window.hwnd):
                    return kind
                if driver.attack(window.hwnd):
                    counts[window.hwnd] += 1
                    state['attack_time'] = time.monotonic()
                if o.pre_z_click_gap > 0 and (self.stop_event.wait(o.pre_z_click_gap) or self.interrupted()):
                    return kind
            if self.interrupted() or not win.foreground(window.hwnd):
                return kind
            aim_cursor = o.z_aim_mode == 'cursor'
            if driver.cast_z(window.hwnd, self.stop_event, target_point=action[1], aim_cursor=aim_cursor):
                z_counts[window.hwnd] += 1
                state['z_time'] = time.monotonic()
                self.z_counts = dict(z_counts)
                self.events.put(('z_counts', dict(z_counts)))
            phase = f'검 {o.pre_z_clicks}타+Z' if o.pre_z_clicks > 0 else 'Z 스킬'
        elif kind in ('aim', 'scan'):
            driver.aim(window.hwnd, *action[1:], o.right_aim)
            if kind == 'scan':
                state['tracker'].reset()
                state['scan_time'] = time.monotonic()
            phase = '방향 조정' if kind == 'aim' else '회전 탐색'
        elif kind == 'retreat':
            driver.retreat_cliff(window.hwnd, self.stop_event, right_button=o.right_aim, turn_dx=140 * action[1])
            state['cliff_dir'] = -state.get('cliff_dir', 1)
            state['cliff_hits'] = 0
            state['stuck_count'] = 0
            state['walk_snap'] = None
            state['tracker'].reset()
            phase = '낭떠러지 회피(후진)'
        elif kind == 'evade':
            driver.evade_stuck(window.hwnd, self.stop_event, direction=action[1], right_button=o.right_aim)
            state['evade_dir'] = -state.get('evade_dir', 1)
            state['stuck_count'] = 0
            state['walk_snap'] = None
            state['tracker'].reset()
            phase = '막힘 회피'
        elif kind == 'walk':
            if o.anti_stuck and state.get('curr_snap') is not None:
                state['walk_snap'] = state['curr_snap']
            step = o.walk_seconds if walk_seconds is None else walk_seconds
            driver.walk_pulse(window.hwnd, self.stop_event, seconds=step)
            phase = '몹에게 접근'
        else:
            if driver.attack(window.hwnd):
                counts[window.hwnd] += 1
                state['attack_time'] = time.monotonic()
            phase = '공격'
        self.events.put(('monitor', (window, phase)))
        return kind

    def _run_fast_cycle(self, screen, detector, driver, states, counts, z_counts, pictures, labels, expected_focus):
        o = self.options
        live = 0
        visible = []
        covered_to_recover = []
        for window in o.targets:
            if self.interrupted():
                return live, expected_focus
            if o.hunting and not o.auto_recover and win.current_window() != expected_focus:
                raise RuntimeError('사용자가 다른 창을 선택해 사냥을 정지했습니다.')
            state = states[window.hwnd]
            if time.monotonic() < state['retry_at']:
                continue
            if not win.available(window.hwnd, window.pid):
                state['tracker'].reset()
                state['retry_at'] = time.monotonic() + 1
                pictures.pop(window.hwnd, None)
                labels[window.hwnd] = 'WAIT FOR WINDOW'
                self.events.put(('monitor', (window, '닫힘·최소화: 대기')))
                continue
            live += 1
            try:
                reason = win.capture_problem(window.hwnd, o.roi)
                if reason:
                    if o.hunting and o.auto_recover:
                        covered_to_recover.append(window)
                    else:
                        state['tracker'].reset()
                        pictures.pop(window.hwnd, None)
                        labels[window.hwnd] = 'PAUSED'
                        self.events.put(('monitor', (window, reason)))
                    continue
                rect = win.client_rect(window.hwnd)
                visible.append((window, rect))
            except (RuntimeError, OSError, ValueError) as exc:
                if not o.auto_recover:
                    raise
                self._record_failure(window, state, pictures, labels, driver, exc)

        # Whole-screen single grab across all visible windows to eliminate per-window capture cost.
        desktop_frame = None
        bounds = win.union_rect([r for _, r in visible])
        desktop_capture_time = time.monotonic()
        if bounds is not None:
            try:
                desktop_frame = np.array(screen.grab(bounds))[:, :, :3]
            except (RuntimeError, OSError, ValueError):
                desktop_frame = None

        candidates = []
        for window, rect in visible:
            if self.interrupted():
                return live, expected_focus
            state = states[window.hwnd]
            try:
                if desktop_frame is not None:
                    frame = slice_window(desktop_frame, bounds, rect).copy()
                    observation = self._process_frame(frame, rect, desktop_capture_time, detector, window, state)
                else:
                    observation = self.observe(screen, detector, window, state)
                if observation is None:
                    return live, expected_focus
                frame, matches, target, hits = observation
                g_roi = o.ground_roi if o.cliff_guard else None
                c_danger = state.get('cliff_hits', 0) >= 1
                pictures[window.hwnd] = preview(frame, matches, target, o.roi, o.z_ui_roi, state.get('z_ui_lit', False), g_roi, c_danger)
                c_tag = ' | 낭떠러지!' if c_danger else ''
                z_tag = ' | Z:ON' if state.get('z_ui_lit') else (' | Z준비' if self.z_ready(state, time.monotonic()) else '')
                labels[window.hwnd] = f'{len(matches)} found / {hits}c{z_tag}{c_tag}'
                self.events.put(('monitor', (window, f'감지 {len(matches)} / 확인 {hits}회{z_tag}{c_tag}')))
                now = time.monotonic()
                action = self.action_for(target, hits, frame.shape, state, now)
                if o.hunting and action:
                    candidates.append((self.priority_for(action, state, now), window, action))
                state['failures'] = 0
                state['retry_at'] = 0.
            except (RuntimeError, OSError, ValueError) as exc:
                if not o.auto_recover:
                    raise
                self._record_failure(window, state, pictures, labels, driver, exc)

        # If any window was covered and auto_recover is on, recover one per cycle when idle or rotating.
        if o.hunting and not candidates and covered_to_recover and not self.interrupted():
            window = min(covered_to_recover, key=lambda w: states[w.hwnd]['last_turn'])
            state = states[window.hwnd]
            try:
                self.events.put(('monitor', (window, '가림 복구: 창 활성화')))
                if not self.activate(window, driver):
                    return live, expected_focus
                expected_focus = window.hwnd
                state['last_turn'] = time.monotonic()
                observation = self.observe(screen, detector, window, state)
                if observation is not None:
                    frame, matches, target, hits = observation
                    pictures[window.hwnd] = preview(frame, matches, target, o.roi)
                    labels[window.hwnd] = f'{len(matches)} found / {hits}c'
                    now = time.monotonic()
                    action = self.action_for(target, hits, frame.shape, state, now)
                    if action:
                        candidates.append((self.priority_for(action, state, now), window, action))
                state['failures'] = 0
                state['retry_at'] = 0.
            except (RuntimeError, OSError, ValueError) as exc:
                if not o.auto_recover:
                    raise
                self._record_failure(window, state, pictures, labels, driver, exc)

        # Execute time-boxed turn for the single highest-priority account.
        if o.hunting and candidates and not self.interrupted():
            candidates.sort(key=lambda item: item[0])
            _, window, _ = candidates[0]
            state = states[window.hwnd]
            try:
                if not o.auto_recover and win.current_window() != expected_focus:
                    raise RuntimeError('포커스 변경으로 사냥을 정지했습니다.')
                if not self.activate(window, driver):
                    return live, expected_focus
                expected_focus = window.hwnd
                state['last_turn'] = time.monotonic()
                turn_deadline = time.monotonic() + max(.05, o.turn_budget)
                steps = 0
                while not self.interrupted() and steps < 6:
                    steps += 1
                    fresh = self.observe(screen, detector, window, state)
                    if fresh is None or self.interrupted():
                        break
                    fresh_frame, fresh_matches, fresh_target, confirmations = fresh
                    g_roi = o.ground_roi if o.cliff_guard else None
                    pictures[window.hwnd] = preview(fresh_frame, fresh_matches, fresh_target, o.roi, o.z_ui_roi,
                                                    state.get('z_ui_lit', False), g_roi, state.get('cliff_hits', 0) >= 1)
                    action = self.action_for(fresh_target, confirmations, fresh_frame.shape, state, time.monotonic())
                    if not win.foreground(window.hwnd):
                        raise ObservationError('입력 전 포커스 변경: 재확인 예정')
                    if not action:
                        break
                    remaining = turn_deadline - time.monotonic()
                    step_walk = min(o.walk_seconds, max(.05, remaining)) if action[0] == 'walk' else None
                    kind = self._execute_action(window, state, action, driver, counts, z_counts, walk_seconds=step_walk)
                    # Instant-yield actions: Z one-shot, melee tap, scan step, stuck evade, or cliff retreat.
                    if kind in ('z_skill', 'attack', 'scan', 'evade', 'retreat') or time.monotonic() >= turn_deadline:
                        break
                state['failures'] = 0
                state['retry_at'] = 0.
            except (RuntimeError, OSError, ValueError) as exc:
                if not o.auto_recover:
                    raise
                self._record_failure(window, state, pictures, labels, driver, exc)

        return live, expected_focus

    def _run(self):
        o = self.options
        driver = win.Input()
        detector = Detector(o.templates, mode=o.detector_mode)
        states = {w.hwnd: {'tracker': Tracker(), 'seen': time.monotonic(),
                          'observed': 0., 'attack_time': 0., 'z_time': -1e9,
                          'scan_time': 0., 'last_turn': 0., 'shape': None,
                          'retry_at': 0., 'failures': 0,
                          'z_ui_lit': False, 'z_ui_score': 0.0,
                          'curr_snap': None, 'walk_snap': None,
                          'stuck_count': 0, 'evade_dir': 1,
                          'safe_ground': None, 'cliff_hits': 0,
                          'cliff_score': 0.0, 'cliff_dir': 1} for w in o.targets}
        counts = {w.hwnd: 0 for w in o.targets}
        z_counts = {w.hwnd: 0 for w in o.targets}
        self.z_counts = dict(z_counts)
        pictures, labels = {}, {}
        expected_focus = win.current_window()
        try:
            with mss.mss() as screen:
                while not self.interrupted():
                    cycle = time.monotonic()
                    if o.fast_pipeline:
                        live, expected_focus = self._run_fast_cycle(
                            screen, detector, driver, states, counts, z_counts, pictures, labels, expected_focus
                        )
                    else:
                        live = 0
                        for window in o.targets:
                            if self.interrupted():
                                break
                            if o.hunting and not o.auto_recover and win.current_window() != expected_focus:
                                raise RuntimeError('사용자가 다른 창을 선택해 사냥을 정지했습니다.')
                            state = states[window.hwnd]
                            if time.monotonic() < state['retry_at']:
                                continue
                            if not win.available(window.hwnd, window.pid):
                                state['tracker'].reset()
                                state['retry_at'] = time.monotonic() + 1
                                pictures.pop(window.hwnd, None)
                                labels[window.hwnd] = 'WAIT FOR WINDOW'
                                self.events.put(('monitor', (window, '닫힘·최소화: 대기')))
                                continue
                            live += 1
                            try:
                                reason = win.capture_problem(window.hwnd, o.roi)
                                if reason:
                                    if o.hunting and o.auto_recover:
                                        self.events.put(('monitor', (window, '가림 복구: 창 활성화')))
                                        if not self.activate(window, driver):
                                            break
                                        expected_focus = window.hwnd
                                    else:
                                        state['tracker'].reset()
                                        pictures.pop(window.hwnd, None)
                                        labels[window.hwnd] = 'PAUSED'
                                        self.events.put(('monitor', (window, reason)))
                                        continue
                                observation = self.observe(screen, detector, window, state)
                                if observation is None:
                                    break
                                # Confirm in a short burst so overlapping accounts do not keep
                                # resetting each other's tracker before reaching confirm_frames.
                                if o.hunting:
                                    for _ in range(max(0, o.confirm_frames - 1)):
                                        if observation[2] is None or observation[3] >= o.confirm_frames or self.interrupted():
                                            break
                                        if self.stop_event.wait(.08):
                                            break
                                        observation = self.observe(screen, detector, window, state)
                                        if observation is None:
                                            break
                                if observation is None or self.interrupted():
                                    break
                                frame, matches, target, hits = observation
                                g_roi = o.ground_roi if o.cliff_guard else None
                                pictures[window.hwnd] = preview(frame, matches, target, o.roi, o.z_ui_roi,
                                                                state.get('z_ui_lit', False), g_roi, state.get('cliff_hits', 0) >= 1)
                                labels[window.hwnd] = f'{len(matches)} found / {hits} confirmations'
                                self.events.put(('monitor', (window, f'감지 {len(matches)} / 확인 {hits}회')))
                                action = self.action_for(target, hits, frame.shape, state, time.monotonic())
                                if o.hunting and action:
                                    if not o.auto_recover and win.current_window() != expected_focus:
                                        raise RuntimeError('포커스 변경으로 사냥을 정지했습니다.')
                                    if not self.activate(window, driver):
                                        break
                                    expected_focus = window.hwnd
                                    fresh = self.observe(screen, detector, window, state)
                                    if fresh is None or self.interrupted():
                                        break
                                    fresh_frame, _, fresh_target, confirmations = fresh
                                    action = self.action_for(fresh_target, confirmations, fresh_frame.shape, state, time.monotonic())
                                    if not win.foreground(window.hwnd):
                                        raise ObservationError('입력 전 포커스 변경: 재확인 예정')
                                    if action:
                                        self._execute_action(window, state, action, driver, counts, z_counts)
                                state['failures'] = 0
                                state['retry_at'] = 0.
                            except (RuntimeError, OSError, ValueError) as exc:
                                if not o.auto_recover:
                                    raise
                                self._record_failure(window, state, pictures, labels, driver, exc)
                    duration = time.monotonic() - cycle
                    mode_tag = '고속 파이프라인' if o.fast_pipeline else '순차 순회'
                    self.put_frame((None, dashboard(o.targets, pictures, labels),
                                    f'{len(o.targets)}개 창 {mode_tag} · {duration:.2f}초 · F9 정지', dict(counts), duration))
                    wait_min = .01 if (live and o.fast_pipeline) else (.05 if live else .5)
                    self.stop_event.wait(max(wait_min, o.poll_interval - duration))
        except Exception as exc:
            self.events.put(('error', str(exc)))
        finally:
            try:
                driver.release()
            except Exception as exc:
                self.events.put(('log', f'입력 해제 확인 필요: {exc}'))
            self.stop_event.set()
            self.events.put(('stopped', None))
