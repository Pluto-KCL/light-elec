"""Run Python control packets against the C99 controller, virtual wheels and a slip model."""
import argparse
import math
from pathlib import Path
import subprocess

from feedback import PositionLoop
from feedback_demo import run
from protocol import command, telemetry


def fixed_lines(truth):
    """Ideal, already associated E and N wall endpoints, expressed at exposure time."""
    x, y, yaw = truth
    c, s = math.cos(yaw), math.sin(yaw)

    def body(u, v):
        return ((u-x)*c+(v-y)*s, -(u-x)*s+(v-y)*c)
    return [('E', body(1500, 340), body(1500, 810)),
            ('N', body(1160, 1000), body(1450, 1000))]


def exchange(exe, steps, decide, *, push=False):
    history = []
    with subprocess.Popen([str(Path(exe).resolve()), '--push-bridge' if push else '--bridge'], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True, encoding='ascii') as p:
        try:
            for i in range(steps+1):
                line = p.stdout.readline()
                if not line:
                    raise RuntimeError(f'C bridge stopped at step {i}: {p.poll()}')
                raw, x, y, a = line.split()
                frame = bytes.fromhex(raw)
                truth = float(x), float(y), float(a)
                history.append((telemetry(frame), truth))
                if i == steps:
                    break
                packet = decide(i, frame, truth)
                p.stdin.write(packet.hex()+'\n')
                p.stdin.flush()
        finally:
            p.stdin.close()
        if p.wait(timeout=3) != 0:
            raise RuntimeError('C bridge rejected command')
    return history


def compare(exe, use_walls, delay_ms=20, period_ms=40):
    loop = PositionLoop()
    goal = (760, 650, 240)
    injections = []
    trajectory = []
    ages = []
    assert delay_ms >= 20 and delay_ms % 20 == 0 and period_ms >= 20 and period_ms % 20 == 0

    def decide(i, report, truth):
        trajectory.append(truth)
        t = i*20
        assert loop.report(report, t)
        if t < delay_ms:
            # Bench only: stationary while the first frame is in flight.
            loop.seq = i
            packet = command(i, 1)
        else:
            exposure = t-delay_ms
            if exposure % period_ms == 0:
                obs = fixed_lines(trajectory[exposure//20]) if use_walls else []
                assert loop.observe_verified(exposure, obs), (i, loop.gate.reason)
            packet = loop.packet(t, goal, permitted=True)
            assert packet[4] & 127 == 2, (i, loop.last)
            ages.append(loop.last['age_ms'])
            assert ages[-1] == delay_ms + exposure % period_ms + loop.tx_ms
            if packet[4] & 128:
                injections.append((t, loop.last['correction']))
        return packet

    final, truth = exchange(exe, 300, decide)[-1]
    assert final['armed'] and final['ms'] == 6000
    return dict(updates=len(injections), max_age_ms=max(ages), estimate_mm=math.dist(truth[:2], final['pose'][:2]),
                target_mm=math.dist(truth[:2], goal[:2]), yaw_mrad=abs(truth[2]*1000-goal[2]))


def check(exe):
    rows = list(run())
    assert rows[2]['correction'] == (-21, 14, -30) and rows[3]['correction'] is None
    reports = exchange(exe, len(rows), lambda i, raw, truth: bytes.fromhex(rows[i]['packet']))
    a, b = reports[2][0]['pose'], reports[3][0]['pose']
    assert abs(b[0]-a[0]+6.3) < 1.5 and abs(b[1]-a[1]-4.2) < 1.5 and abs(b[2]-a[2]+.009) < .002
    assert reports[-1][0]['seq'] == 4
    off, on = compare(exe, False), compare(exe, True)
    print('One-shot image correction, mm/mm/rad:', a, '->', b)
    print('No correction:', off)
    print('Fixed walls:', on)
    assert off['updates'] == 0 and on['updates'] > 0
    assert on['estimate_mm'] < off['estimate_mm'] and on['target_mm'] < off['target_mm']
    assert on['yaw_mrad'] < off['yaw_mrad']
    for delay in (60, 80):
        slow_off = compare(exe, False, delay)
        slow_on = compare(exe, True, delay)
        print(f'{delay} ms delay, 25 fps:', slow_off, '->', slow_on)
        assert slow_on['updates'] >= 3
        assert slow_on['max_age_ms'] == delay+25
        assert slow_on['estimate_mm'] < slow_off['estimate_mm']
        assert slow_on['target_mm'] < slow_off['target_mm']


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('need assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bench', type=Path)
    check(parser.parse_args().bench)
