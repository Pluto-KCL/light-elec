"""No hardware, weights or training required. Run python -B -m unittest -v test_feedback."""
from dataclasses import replace
import math
from pathlib import Path
import struct
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from demo_fixture import StubDetector
from feedback import CorrectionGate, PositionLoop, Reports, local_approach, transported
from feedback_demo import fixture, fake_report, run
from localize import wall_observations
from protocol import telemetry
from rdk_camera import Pipeline, nv12
from vehicle_link import process_frame, VehicleLink
from vision import H, W
from yolo_detector import (Box, class_map, DEFAULT_CLASSES, Detector, PIECE_POINTS,
                           dequantize, dfl_rows, filter_boxes, letterbox, onnx_rows, packed_nv12)

POSE = (1020, 485, .030)
OBS = [('E', (500, -350), (500, 420)), ('N', (200, 500), (500, 500))]
GOAL = (1050, 500, 0)


class Outputs(unittest.TestCase):
    def test_letterbox_nms_and_shape_checks(self):
        a = np.zeros((720, 1280, 3), np.uint8)
        img, resize = letterbox(a, 640)
        self.assertEqual(img.shape, (640, 640, 3))
        self.assertEqual(resize, (.5, .5, 0, 140))
        rows = np.array([[300, 340, 30, 20, .9, .1, 0], [301, 340, 30, 20, .89, .01, .02],
                         [240, 180, 10, 10, .1, .15, 0], [400, 200, 45, 50, 0, 0, .98]], np.float32)
        for tensor in (rows[None], rows.T[None]):
            boxes = filter_boxes(onnx_rows(tensor, 3), DEFAULT_CLASSES, resize, a.shape)
            self.assertEqual([b.name for b in boxes], ['opponent', 'red_piece'])
            np.testing.assert_allclose(boxes[1].xyxy, [570, 380, 630, 420])
        with self.assertRaises(ValueError):
            onnx_rows(np.zeros((1, 84, 8400)), 3)
        rows[0, -1] = np.nan
        with self.assertRaises(ValueError):
            onnx_rows(rows[None], 3)

    def test_maps(self):
        self.assertEqual(class_map(DEFAULT_CLASSES[:2]), DEFAULT_CLASSES[:2])
        self.assertEqual(len(class_map([*PIECE_POINTS, 'opponent'])), 15)
        for bad in [('red_piece',)*2, ('person', 'bus'), ('red_piece', 'opponent')]:
            with self.assertRaises(ValueError):
                class_map(bad)

    def test_nv12(self):
        frame = np.full((12, 16, 3), (45, 76, 190), np.uint8)
        raw = packed_nv12(frame)
        self.assertEqual(raw.shape, (288,))
        np.testing.assert_allclose(nv12(raw, 16, 12), frame, atol=3)

    def test_quant(self):
        a = np.array([[[[7, 5, 2]]]], np.int32)
        np.testing.assert_allclose(dequantize(a, [.5, 2, .1], [1, 1, 2], 3), [[[[3, 8, 0]]]])
        for invalid in [None, [], [0], [1, 2]]:
            with self.assertRaises(ValueError):
                dequantize(a, invalid)

    @staticmethod
    def heads():
        raw = []
        for n in (40, 20, 10):
            cls = np.full((1, n, n, 3), -15., np.float32)
            if n == 40:
                cls[0, 20, 10, 1] = 8
            boxes = np.full((1, 64, n, n), -20., np.float32)
            boxes[:, 2::16] = 10
            raw.extend([boxes, cls])
        return raw[::-1]

    def test_split_dfl(self):
        a = dfl_rows(self.heads(), 320, 3, .55)
        self.assertEqual(a.shape, (1, 7))
        np.testing.assert_allclose(a[0, :4], [84, 164, 32, 32], atol=.001)
        self.assertGreater(a[0, 5], .99)
        with self.assertRaises(ValueError):
            dfl_rows(self.heads()[:-1], 320, 3, .55)
        with self.assertRaises(ValueError):
            dfl_rows(self.heads(), 320, 2, .55)

    def test_x5_mock_runtime(self):
        from types import SimpleNamespace
        import tempfile
        heads = self.heads()
        output = {str(i): (a*2).astype(np.int32) for i, a in enumerate(heads)}
        quant = SimpleNamespace(scale=[.5], zero_point=[], axis=-1)

        def infer(feed):
            self.assertEqual(feed['net']['img'].shape, (320*320*3//2,))
            return {'net': output}
        model = SimpleNamespace(model_names=['net'], input_names={'net': ['img']},
                                input_shapes={'net': {'img': (1, 3, 320, 320)}},
                                output_names={'net': list(output)}, run=infer,
                                output_quants={'net': {k: quant for k in output}})
        runtime = SimpleNamespace(HB_HBMRuntime=lambda _: model)
        with tempfile.TemporaryDirectory() as tmp, patch.dict('sys.modules', {'hbm_runtime': runtime}):
            f = Path(tmp)/'mock.bin'
            f.touch()
            detector = Detector(f, side=320)
            (b,) = detector(np.zeros((320, 320, 3), np.uint8))
            self.assertEqual(b.name, 'white_piece')
            np.testing.assert_allclose(b.xyxy, [68, 148, 100, 180], atol=.01)


class Fake(StubDetector):
    def __init__(self, values):
        self.values = values

    def __call__(self, img):
        if isinstance(self.values, Exception):
            raise self.values
        return self.values


class Detections(unittest.TestCase):
    def test_public_fixture_fallback_is_offline_only(self):
        from unittest.mock import patch
        import tempfile
        cfg, image = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / 'absent.npz'
            with patch('rdk_camera.path', missing):
                pipe = Pipeline(cfg, cv_only=True)
                self.assertEqual(pipe.bank_source, 'synthetic-fixture-only')
                self.assertEqual([t['label'] for t in pipe.infer(image)], ['帅', '卒', '马', '兵'])
                for flag in [False, None, 'true', 1]:
                    with self.assertRaises(FileNotFoundError):
                        Pipeline(dict(cfg, synthetic=flag), cv_only=True)
                self.assertFalse(missing.exists())

    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.image = fixture()
        cls.boxes = StubDetector()(cls.image)
        cls.four = [*cls.boxes, Box('red_piece', .8, (346, 685, 412, 751))]

    def test_fallback_on_missing_model(self):
        p = Pipeline(self.cfg, model='__absent__.bin')
        self.assertEqual(len(p.infer(self.image)), 4)
        self.assertIn('FileNotFoundError', p.vision.status['reason'])

    def test_fallback_on_runtime_error_low_confidence_or_implausible_box(self):
        d = Fake(RuntimeError('test'))
        p = Pipeline(self.cfg, detector=d)
        for values in (RuntimeError('test'), [], [replace(self.boxes[0], confidence=.12)],
                       [Box('red_piece', .9, (1, 400, 600, 900))]):
            d.values = values
            tokens = p.infer(self.image)
            self.assertEqual(len(tokens), 4)
            self.assertTrue(all(t['source'] == 'opencv' for t in tokens))
            self.assertTrue(p.vision.status['reason'])
        d.values = self.four
        p.infer(self.image)
        self.assertEqual(p.vision.status['backend'], 'mock-boxes')

    def test_partial_recovery_and_roi(self):
        d = Fake(self.boxes)
        p = Pipeline(self.cfg, detector=d, scan_every=8)
        for _ in range(3):
            tokens = p.infer(self.image)
            self.assertEqual(p.vision.status['cv_added'], 1)
            self.assertEqual(sum(t['source'] == 'yolo+opencv' for t in tokens), 3)
            self.assertEqual([t['label'] for t in tokens], ['帅', '卒', '马', '兵'])
        d.values = self.four
        p.infer(self.image)
        tokens = p.infer(self.image)
        self.assertEqual(p.vision.status['cv_scan'], 'roi')
        self.assertEqual([(t['x_mm'], t['y_mm']) for t in tokens],
                         [(242, 24), (260, 337), (325, -190), (382, 221)])
        d.values = self.boxes
        self.assertEqual(len(p.infer(self.image)), 4)
        self.assertEqual(p.vision.status['cv_scan'], 'full')

    def test_model_glyph_and_conflict(self):
        b = self.boxes[0]
        detector = Fake([replace(b, name='red_帅')])
        pipe = Pipeline(self.cfg, detector=detector)
        t = pipe.infer(self.image)[0]
        self.assertEqual((t['label_source'], t['points']), ('yolo', 10))
        for values in ([replace(b, name='white_piece')], [b, replace(b, name='white_piece')]):
            detector.values = values
            t = pipe.infer(self.image)[0]
            self.assertEqual((t['team'], t['points']), ('unknown', None))
            self.assertTrue(t['conflict'])

    def test_rolling_vehicle_occlusion(self):
        robot = Box('opponent', .81, (515, 725, 650, 962))
        p = Pipeline(self.cfg, detector=Fake([robot, self.boxes[0]]))
        token = p.infer(self.image)[0]
        self.assertTrue(token['occluded'])
        self.assertEqual(token['team'], 'unknown')
        self.assertEqual(p.vision.robots[0]['x_mm'], 138)

    def test_two_planes_and_distortion(self):
        # H0 deliberately differs from H17. Redistort a known pixel, then undo that lens model.
        cfg = dict(self.cfg, D=[-.20, .03, .002, -.001, 0])
        cfg['points0'] = [[u, v, x+25, y-7] for u, v, x, y in cfg['points17']]
        p = Pipeline(cfg, cv_only=True)
        pix, _ = cv.projectPoints(np.array([[.2, .3, 1.]]), np.zeros(3), np.zeros(3),
                                  np.array(cfg['K'], float), np.array(cfg['D']))
        np.testing.assert_allclose(p.project.raw_to_body(pix), [[340, -140]], atol=.05)
        np.testing.assert_allclose(p.project.raw_to_body(pix, 'points0'), [[365, -147]], atol=.05)


class Feedback(unittest.TestCase):
    def test_wall_gate_and_wrong_wall(self):
        g = CorrectionGate()
        for i in (1, 2, 3):
            g.observe(i*40, POSE, OBS[:1])
        self.assertEqual(g.correction(POSE), (-20, 0, -30))
        g.observe(160, POSE, OBS)
        self.assertIsNone(g.correction(POSE))
        g.observe(180, POSE, [*OBS, ('W', *OBS[0][1:])])
        self.assertIsNone(g.correction(POSE))
        self.assertEqual(g.reason, 'wall_outlier')
        g.observe(200, (1100, 500, 0), OBS)
        self.assertIsNone(g.correction(POSE))
        g.observe(220, POSE, [])
        self.assertIsNone(g.correction(POSE))

    def test_reject_print_and_invalid_footprint(self):
        cfg, image = fixture()
        p = cfg['wall_profile']
        valid = np.ones((H, W), np.uint8)
        self.assertGreaterEqual(len(wall_observations(image, valid, POSE, p)), 2)
        self.assertFalse(wall_observations(image, valid*0, POSE, p))
        self.assertFalse(wall_observations(image, valid, POSE, {}))
        self.assertFalse(wall_observations(image, valid, POSE,
                                           dict(p, walls={'E': [210]*3, 'N': [213]*3})))
        stripe = np.full_like(image, 215)
        stripe[597:604] = 120
        self.assertFalse(wall_observations(stripe, valid, POSE, p))

    def test_reject_unstable(self):
        gate = CorrectionGate()
        for i, dx in enumerate([0, 25, -15, 10, 0]):
            gate.observe(i*40, (1020+dx, 485, .030), OBS)
            self.assertIsNone(gate.correction(POSE))
        gate.observe(180, POSE, [])
        self.assertEqual(gate.reason, 'no_verified_wall')

    def test_rotation_compensation(self):
        delta = (0, 0, .1)
        self.assertEqual(transported(delta, (0, 0, 0), (80, 0, 0), {0, 1}), (0, 8, 100))
        self.assertEqual(transported(delta, (0, 0, 0), (80, 0, 0), {0}), (0, 0, 100))

    def test_uart_split_corrupt_crc_and_wrap(self):
        rx = Reports()
        p = fake_report(0xfffffff6, POSE, 65535)
        q = fake_report(10, POSE, 0)
        bad = p[:-1]+bytes([p[-1]^1])
        self.assertFalse(rx.feed(b'junk'+bad+b'\x5a'))
        self.assertFalse(rx.feed(p[1:8]))
        self.assertEqual(rx.feed(p[8:]+q), [p, q])
        loop = PositionLoop()
        self.assertTrue(loop.report(p, 20))
        self.assertFalse(loop.report(p, 21))
        self.assertTrue(loop.report(q, 40))
        self.assertTrue(loop.observe_verified(30, []))
        raw = loop.packet(40, GOAL, permitted=True)
        self.assertEqual(struct.unpack_from('<H', raw, 2)[0], 0)
        self.assertEqual(telemetry(q)['ms'], 10)

    def test_age_and_ack(self):
        loop = PositionLoop()
        loop.report(fake_report(0, POSE), 0)
        for i in range(1, 4):
            t = i*20
            loop.report(fake_report(t, POSE, i-1), t)
            self.assertTrue(loop.observe_verified(t-10, OBS))
            self.assertFalse(loop.observe_verified(t-10, OBS))
            data = loop.packet(t, GOAL, permitted=True)
            self.assertEqual(data[4], 130 if i == 3 else 2)
        self.assertEqual(struct.unpack_from('<3hH', data, 11), (-20, 15, -30, 15))
        self.assertEqual(loop.packet(70, GOAL, permitted=True)[4], 2)
        loop.report(fake_report(80, (1014, 490, .021), 4), 80)
        self.assertEqual(len(loop.poses), 1)
        self.assertFalse(loop.observe_verified(65, OBS))
        self.assertEqual(loop.packet(80, GOAL, permitted=True)[4], 2)
        self.assertEqual(loop.last['age_ms'], 35)
        for now in (100, 120, 140, 160):
            loop.report(fake_report(now, POSE, 5), now)
            data = loop.packet(now, GOAL, permitted=True)
        self.assertEqual(data[4], 0)
        self.assertEqual(loop.last['reason'], 'stale_frame')
        self.assertFalse(loop.observe_verified(150, OBS))
        self.assertEqual(loop.packet(180, GOAL, permitted=True)[4], 0)

    def test_timing_discontinuity(self):
        for gap in (90, 300):
            loop = PositionLoop()
            loop.report(fake_report(0, POSE), 0)
            loop.report(fake_report(gap, POSE), gap)
            self.assertFalse(loop.observe_verified(15, OBS))
            self.assertEqual(loop.packet(gap, GOAL, permitted=True)[4], 0)
        loop = PositionLoop()
        loop.report(fake_report(0, POSE), 0)
        loop.report(fake_report(20, POSE), 20)
        self.assertTrue(loop.observe_verified(10, OBS))
        self.assertEqual(loop.packet(80, GOAL, permitted=True)[4], 0)
        self.assertEqual(loop.last['reason'], 'stale_report_or_clock')

    def test_disarmed_and_inhibit(self):
        link = VehicleLink('red', tx_ms=5)
        link.feed(fake_report(0, POSE, armed=False), 0)
        self.assertEqual(link.packet(5, GOAL, permitted=True)[4], 0)
        link = VehicleLink('red', tx_ms=5)
        link.feed(fake_report(0, POSE)+fake_report(20, POSE), 20)
        self.assertTrue(link.loop.observe_verified(10, OBS))
        self.assertEqual(link.packet(20, GOAL)[4], 0)

    def test_image_to_packet(self):
        rows = list(run())
        self.assertEqual([r['correction'] for r in rows], [None, None, (-21, 14, -30), None])
        self.assertEqual([r['age_ms'] for r in rows], [30, 30, 30, 50])
        self.assertEqual(list(run(cv_only=True))[2]['correction'], rows[2]['correction'])


    def test_halt_can_repeat_last_tick(self):
        loop = PositionLoop()
        loop.report(fake_report(200, POSE), 200)
        loop.report(fake_report(220, POSE), 220)
        self.assertTrue(loop.observe_verified(210, OBS))
        self.assertTrue(loop.report(fake_report(220, POSE, armed=False), 221))
        self.assertFalse(loop.armed)
        self.assertEqual(loop.packet(222, GOAL, permitted=True)[4], 0)

    def test_wall_sampling(self):
        from wall_profile import measured_profile
        cfg, image = fixture()
        profile = measured_profile(image, (600, 710), [('E', 500, 420), ('N', 40, 700)], 28)
        self.assertEqual(profile, cfg['wall_profile'])
        with self.assertRaises(ValueError):
            measured_profile(image, (600, 710), [('E', 620, 710)], 28)
        with self.assertRaises(ValueError):
            measured_profile(image, (600, 710), [('E', 600, 600)], 28)

    def test_local_lock_lost_and_latency(self):
        t = dict(x_mm=230, y_mm=0, team='red', refined=True)
        still = (0, 0, 0)
        def approach(tokens):
            return local_approach(tokens, 'red', (230, 0), still, (30, 0, 0), 0)
        self.assertEqual(approach([t]), (50, 0, 0))
        for items in ([], [dict(t, team='white')], [dict(t, refined=False)], [t, t]):
            self.assertEqual(approach(items), still)

    def test_approach_needs_confirmed_track_and_refinement(self):
        cfg, image = fixture()
        pipe = Pipeline(cfg, detector=StubDetector())
        link = VehicleLink('red', tx_ms=5)
        link.feed(fake_report(0, POSE), 0)
        frame = process_frame(pipe, image, 10, walls=False)
        for i in range(1, 5):
            t = i*20
            link.feed(fake_report(t, POSE, i-1), t)
            self.assertTrue(link.accept(replace(frame, exposure_ms=t-10), t))
            packet = link.packet(t, (0, 0, 30), approach_uid=0 if i < 4 else 1, permitted=True)
            self.assertEqual(packet[4], 1)
            # First two frames not confirmed, third corrects y only, fourth is an opposing UID.
            expected = (0, 38, 0) if i == 3 else (0, 0, 0)
            self.assertEqual(struct.unpack_from('<3h', packet, 5), expected)
        self.assertFalse(link.accept(frame, 300))
        self.assertFalse(link.status['scene_checked'])


class TimingAndTracking(unittest.TestCase):
    def test_real_frame_ages_across_correction(self):
        # The same 12 timing combinations exercise valid delays and one honest timeout.
        for period in (20, 40, 60):
            for latency in (20, 40, 60, 80):
                with self.subTest(period=period, latency=latency):
                    loop = PositionLoop()
                    count = 0
                    for t in range(0, 1001, 20):
                        loop.report(fake_report(t, POSE, loop.seq), t)
                        if t < latency:
                            continue
                        if (t-latency) % period == 0:
                            self.assertTrue(loop.observe_verified(t-latency, OBS))
                        packet = loop.packet(t, GOAL, permitted=True)
                        age = latency + (t-latency) % period + 5
                        if age > 110:
                            self.assertEqual(packet[4], 0)
                            self.assertEqual(loop.last['reason'], 'stale_frame')
                            break
                        self.assertEqual(packet[4] & 127, 2)
                        self.assertEqual(loop.last['age_ms'], age)
                        count += int(bool(packet[4] & 128))
                    self.assertEqual(loop.stopped, (latency, period) == (80, 60))
                    if not loop.stopped:
                        self.assertGreater(count, 1)

    def test_ack_rebases_moving_history_and_wraps(self):
        from feedback import PoseShift
        pivot = (400, -120, 3.137)
        s = PoseShift(pivot, (40, -50, 80))
        p = s.pose((300, -120, 3.137))
        np.testing.assert_allclose(p, [412-100*math.cos(.024), -135-100*math.sin(.024),
                                       3.161-2*math.pi], atol=1e-6)

    @staticmethod
    def ready_link():
        cfg, image = fixture()
        pipe = Pipeline(cfg, detector=StubDetector())
        frame = process_frame(pipe, image, 0)
        link = VehicleLink('red', cfg['wall_profile'], tx_ms=5)
        link.report(fake_report(0, POSE), 0)
        for i in range(1, 4):
            t = i*20
            link.report(fake_report(t, POSE, i-1), t)
            link.accept(replace(frame, exposure_ms=t-20), t)
            link.packet(t, GOAL, permitted=True)
        return link, frame

    def test_late_image_tracks_only(self):
        link, frame = self.ready_link()
        self.assertEqual(link.loop.pending, 3)
        old = link.objects[0]
        self.assertEqual(old['team'], 'red')
        hold = link.packet(65, GOAL, permitted=True, approach_uid=old['uid'])
        self.assertEqual(hold[4], 1)
        self.assertEqual(struct.unpack_from('<3h', hold, 5), (0, 0, 0))
        link.report(fake_report(80, (1014, 489, .021), 3), 80)
        self.assertEqual(link.loop.epoch, 1)
        self.assertEqual(link.objects[0]['uid'], old['uid'])
        np.testing.assert_allclose(link.objects[0]['xy'], link.loop.shift.point(old['xy']))
        self.assertTrue(link.accept(replace(frame, exposure_ms=55), 80))
        self.assertFalse(link.accept(replace(frame, exposure_ms=55), 81))
        self.assertEqual(link.loop.gate.reason, 'tracking_only')
        self.assertFalse(link.loop.gate.history)
        self.assertEqual(link.objects[0]['uid'], old['uid'])
        self.assertEqual(link.packet(80, GOAL, permitted=True)[4], 2)
        self.assertEqual(link.loop.last['age_ms'], 30)
        link.report(fake_report(100, (1014, 489, .021), 4), 100)
        self.assertTrue(link.accept(replace(frame, exposure_ms=80), 100))
        self.assertEqual(link.loop.gate.reason, 'confirming')

    def test_skipped_ack_does_not_transfer_lock(self):
        link, frame = self.ready_link()
        before = {t['uid'] for t in link.objects}
        self.assertTrue(before)
        link.packet(70, GOAL, permitted=True)
        link.report(fake_report(80, POSE, 4), 80)
        self.assertIsNone(link.loop.shift)
        self.assertFalse(link.objects)
        self.assertFalse(link.accept(replace(frame, exposure_ms=60), 80))
        link.report(fake_report(100, POSE, 4), 100)
        self.assertTrue(link.accept(replace(frame, exposure_ms=95), 100))
        self.assertFalse(before & {t['uid'] for t in link.objects})
        self.assertTrue(all(o['team'] == 'unknown' for o in link.objects))


class WorkerAndRecovery(unittest.TestCase):
    def test_retry_then_recover(self):
        cfg, image = fixture()
        detector = Fake(RuntimeError('transient fault'))
        pipe = Pipeline(cfg, detector=detector)
        for i in (1, 2, 3):
            self.assertEqual(len(pipe.infer(image)), 4)
            self.assertEqual(pipe.vision.status['consecutive_errors'], i)
        self.assertEqual(pipe.vision.status['retry_after_frames'], 10)
        detector.values = StubDetector()(image)
        for i in range(10):
            self.assertEqual(len(pipe.infer(image)), 4)
            self.assertEqual(pipe.vision.status['backend'], 'opencv')
            self.assertEqual(pipe.vision.status['retry_after_frames'], 9-i)
        pipe.infer(image)
        self.assertEqual(pipe.vision.status['backend'], 'mock-boxes')
        self.assertEqual(pipe.vision.status['consecutive_errors'], 0)

    def test_empty_and_bad_outputs(self):
        cfg, image = fixture()
        d = Fake([])
        p = Pipeline(cfg, detector=d)
        for _ in range(4):
            p.infer(image)
            self.assertEqual(p.vision.status['consecutive_errors'], 0)
        d.values = [Box('red_piece', .85, (2, 3, math.inf, 7))]
        self.assertEqual(len(p.infer(image)), 4)
        self.assertEqual(p.vision.status['consecutive_errors'], 1)
        p = Pipeline(cfg, detector=d, cv_only=True)
        self.assertEqual(len(p.infer(image)), 4)
        self.assertEqual(p.vision.status['reason'], 'cv_only')

    def test_busy_camera_drops_backlog_and_preserves_buffer(self):
        from threading import Event
        from vision_worker import VisionWorker
        entered, resume = Event(), Event()
        cfg, img = fixture()
        calls = []

        class Slow(StubDetector):
            def __call__(self, image):
                calls.append(int(image[0, 0, 0]))
                if len(calls) == 1:
                    entered.set()
                    if not resume.wait(3):
                        raise TimeoutError('test did not release worker')
                return super().__call__(image)

        pipe = Pipeline(cfg, detector=Slow())
        with VisionWorker(pipe, walls=False) as worker:
            try:
                self.assertTrue(worker.submit(img, 10))
                self.assertTrue(entered.wait(2))
                self.assertIsNone(worker.latest())
                img[0, 0, 0] = 121
                self.assertTrue(worker.submit(img, 20))
                img[0, 0, 0] = 122
                self.assertTrue(worker.submit_read(42_000_000, img, camera_delay_ms=12))
                img[0, 0, 0] = 123
                self.assertFalse(worker.submit(img, 25))
            finally:
                resume.set()
            self.assertTrue(worker.wait_ready(timeout=3, after_ms=20))
            latest = worker.latest()
            self.assertEqual(latest.exposure_ms, 30)
            self.assertEqual(latest.state['dropped'], 1)
            self.assertEqual(worker.processed, 2)
            self.assertEqual(calls, [120, 122])
            self.assertEqual(len(latest.tokens), 4)
            self.assertIsNone(latest.floor)

    def test_worker_failure_visible_to_control(self):
        from vision_worker import VisionWorker
        cfg, img = fixture()
        with VisionWorker(Pipeline(cfg, cv_only=True)) as worker:
            with self.assertRaises(ValueError):
                worker.submit_read(12_000_000, img, camera_delay_ms=-1)
            worker.submit(img[::2], 40)
            with self.assertRaises(RuntimeError):
                worker.wait_ready(timeout=2)
            with self.assertRaises(RuntimeError):
                worker.latest()


if __name__ == '__main__':
    unittest.main()
