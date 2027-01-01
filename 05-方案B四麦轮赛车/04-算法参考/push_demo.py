"""Host-only synthetic push against the compiled test_motion.c motor plant.

The C subprocess speaks hex over pipes. No COM port, camera, motors or GPIO.
Usage: python -B push_demo.py ./bench.exe [--trace new.jsonl]
"""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
import tempfile
from pathlib import Path

from planner import in_goal
from planning_worker import TraceWriter
from predictive import PushPlanner
from replay import replay
from protocol import command
from push_model import Slip, ZERO
from test_bridge import exchange
from vehicle_link import Frame, VehicleLink


def run(exe, trace=None, *, pair=False, dropout=False, compensate=True, delay_ms=0):
    """A simulated overhead reference measures contacts independently of the forecast.

    Synthetic camera observations are ideal, with the C plant's simulated slip
    and gyro bias. Disks slide along +X once hit by the flat bar. The bench
    sends a velocity only to the subprocess, never to the live packet API.
    """
    if delay_ms not in (0, 20, 40, 60, 80):
        raise ValueError('delay must be a multiple of 20 ms up to 80 ms')
    link = VehicleLink('white', tx_ms=5)
    residual = Slip(.92, .78) if compensate else Slip()
    session = PushPlanner('white', pair=pair, slip=residual)
    rows, phases = [], Counter()
    pieces = [[860., -34.], [860., 34.]] if pair else [[860., 0.]]
    pending = []
    touched = False
    lost = False
    worst_contact = 0.
    first_lost_x = None
    steps = 300

    def decide(i, raw, truth):
        nonlocal touched, lost, worst_contact, first_lost_x
        t = 20*i
        x, y, a = truth
        c, s = math.cos(a), math.sin(a)
        if not link.report(raw, t):
            raise AssertionError('controller report missing')
        if i == 0:
            # Need two adjacent reports to bracket the first exposure.
            return command(1, 1, ZERO, age_ms=5)
        # Independent axis-aligned bench, no target estimates from the predictor.
        for piece in pieces:
            if x+168.5 > piece[0]:
                touched = True
                worst_contact = max(worst_contact, abs(y-piece[1]))
                if abs(y-piece[1]) > 56.5:
                    raise AssertionError('piece reached a wing')
                piece[0] = x+168.5
        if dropout and touched and not lost:
            first_lost_x = x
            lost = True
        tokens = [] if lost else [
            dict(x_mm=(u-x)*c+(v-y)*s, y_mm=-(u-x)*s+(v-y)*c,
                 team='white', points=3, refined=True) for u, v in pieces]
        pending.append(Frame(t, tokens, dict(backend='synthetic'), [], None))
        if len(pending) <= delay_ms//20:
            return command(i+1, 1, ZERO, age_ms=5)
        frame = pending.pop(0)
        if not link.accept(frame, t):
            raise AssertionError('frame not accepted')
        snap = link.planning_snapshot(t, 40-frame.exposure_ms/1000, scene_checked=True, opponents=[])
        preview = session.decide(snap)
        phases[preview['phase']] += 1
        cmd = preview['command']
        if not frame.tokens and cmd != ZERO:
            raise AssertionError('predicted motion after lost observation')
        rows.append((t, preview['reason'], cmd))
        if writer:
            snap['simulation'] = dict(slip=[residual.forward, residual.lateral], pair=pair)
            snap['bench_only_command'] = cmd
            writer.write(snap, decision=preview,
                         outcome=dict(simulated=True, observed_xy=pieces, lost=lost))
        # Only in this test subprocess, simulate passing advisory commands to
        # the low-level controller. The ordinary VehicleLink remains unchanged.
        return command(i+1, 1, cmd, age_ms=delay_ms+5)

    with (TraceWriter(trace) if trace else nullcontext()) as writer:
        final, truth = exchange(exe, steps, decide, push=True)[-1]
    observed = all(in_goal('white', q) for q in pieces)
    if (not final['armed'] or not touched or not phases['align'] or not phases['approach']
            or not phases['push'] or rows[-1][-1] != ZERO):
        raise AssertionError((final, truth, pieces, phases, rows[-5:]))
    if dropout:
        if not lost or observed or not any(why == 'unconfirmed_target' for _,why,_ in rows):
            raise AssertionError('unexpected occlusion behavior')
    elif not observed or not any(why == 'verify_goal' for _,why,_ in rows):
        raise AssertionError((truth, pieces, phases))
    return dict(steps=steps, delay_ms=delay_ms, pair=pair, lost=lost, compensate=compensate, phases=dict(phases),
                after_loss_mm=round(truth[0]-first_lost_x, 2) if lost else None,
                entry_margin_mm=round(min(p[0] for p in pieces)-1133.5, 2),
                final_disks_mm=pieces, in_goal=observed, max_abs_contact_y_mm=round(worst_contact, 2),
                final_car_mm=truth[:2], final_advice=rows[-1][-1])


def check_matrix(exe):
    """Compare every saved preview with an independent replay of its observations."""
    cases = [(0, False, False, False)]
    cases.extend((ms, pair, lost, True) for ms in (0, 20, 40, 60, 80)
                 for pair, lost in [(False, False), (True, False), (False, True)])
    frames = 0
    with tempfile.TemporaryDirectory() as tmp:
        for i, (delay, pair, lost, compensate) in enumerate(cases):
            path = Path(tmp)/f'case-{i}.jsonl'
            info = run(exe, path, pair=pair, dropout=lost, compensate=compensate, delay_ms=delay)
            lines = path.read_text(encoding='utf-8').splitlines()
            slip = Slip(.92, .78) if compensate else Slip()
            if len(lines) != 299-delay//20:
                raise AssertionError('missing observations')
            simulated = replay(lines, 'white', pair=pair, predict=True, slip=slip)
            for line, row in zip(lines, simulated, strict=True):
                recorded = json.loads(line)['decision']
                prediction = {k: v for k, v in row.items() if k not in ('t_ms', 'tracks')}
                if json.loads(json.dumps(prediction)) != recorded:
                    raise AssertionError((i, row['t_ms'], 'non-reproducible decision'))
                frames += 1
            if compensate and not lost and info['entry_margin_mm'] < 25:
                raise AssertionError('synthetic goal reserve missed')
            print(json.dumps(info), flush=True)
    print(f'{len(cases)} cases, {frames} frames matched. Synthetic plant only.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bench', type=Path)
    p.add_argument('--pair', action='store_true')
    p.add_argument('--dropout', action='store_true')
    p.add_argument('--trace', type=Path)
    p.add_argument('--delay-ms', type=int, default=0, choices=(0, 20, 40, 60, 80))
    p.add_argument('--nominal', action='store_true', help='no slip compensation')
    p.add_argument('--check', action='store_true', help='simulate and replay all 16 cases')
    a = p.parse_args()
    if a.check:
        if a.trace or a.nominal or a.delay_ms or a.pair or a.dropout:
            p.error('--check runs the whole matrix, omit single-case options')
        check_matrix(a.bench)
    else:
        print(json.dumps(run(a.bench, a.trace, pair=a.pair, dropout=a.dropout,
                             compensate=not a.nominal, delay_ms=a.delay_ms)))
