"""Reproducible offline image -> pose residual -> V2 packet example. Never opens a port."""
import json
import struct

import cv2 as cv
import numpy as np

from vehicle_link import VehicleLink, process_frame
from protocol import crc
from rdk_camera import Pipeline
from demo_fixture import FIXTURES, StubDetector


def fake_report(ms, pose, seq=0, armed=True):
    raw = struct.pack('<BBHIhhhB', 0x5a, 0xb2, seq, ms & 0xffffffff,
                      round(pose[0]), round(pose[1]), round(1000*pose[2]), 130 if armed else 0)
    return raw+crc(raw)


def fixture():
    calib = json.loads((FIXTURES/'sample_calib.json').read_text(encoding='utf8'))
    image = cv.imdecode(np.fromfile(str(FIXTURES/'sample_frame.png'), np.uint8), cv.IMREAD_COLOR)
    return calib, image


def run(cv_only=False):
    cfg, image = fixture()
    pipe = Pipeline(cfg, detector=None if cv_only else StubDetector(), cv_only=cv_only)
    link = VehicleLink('red', cfg['wall_profile'], tx_ms=5)
    pose = (1020, 485, .030)  # injected bias, actual pose in fixture is (1000, 500, 0)
    link.feed(fake_report(0, pose), 0)
    for i in range(1, 4):
        # Fake telemetry and clocks are for deterministic replay only.
        now = i*40
        link.feed(fake_report(now-20, pose, i-1)+fake_report(now, pose, i-1), now)
        frame = process_frame(pipe, image, exposure_ms=now-25)
        if not link.accept(frame, now):
            raise RuntimeError('bad demo timestamps')
        packet = link.packet(now, (1050, 500, 0), permitted=True)
        yield dict(frame=i, vision=frame.state, pieces=len(frame.tokens), **link.loop.last, packet=packet.hex())
    packet = link.packet(140, (1050, 500, 0), permitted=True)
    yield dict(frame='heartbeat', **link.loop.last, packet=packet.hex())


if __name__ == '__main__':
    for row in run():
        print(json.dumps(row, ensure_ascii=False))
