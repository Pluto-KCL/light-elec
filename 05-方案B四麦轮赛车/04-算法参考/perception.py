"""Chess observations in body coordinates. Only fixed, independently checked walls localize the car."""
import math

import cv2 as cv
import numpy as np

from vision import W, H, detect
from yolo_detector import load_detector, PIECE_POINTS, DEFAULT_CLASSES


def distance(a, b):
    return math.hypot(a['x_mm']-b['x_mm'], a['y_mm']-b['y_mm'])


def center(token):
    return W//2-token['y_mm'], H-token['x_mm']


def valid_disk(t, mask):
    u, v = center(t)
    return 36 <= u < W-36 and 36 <= v < H-36 and bool(mask[v, u])


def roi_disks(bird, targets):
    out = []
    for token in targets:
        u, v = center(token)
        x, y = max(0, u-66), max(0, v-66)
        for d in detect(bird[y:v+67, x:u+67], (x, y)):
            if all(distance(d, z) > 40 for z in out):
                out.append(d)
    return out


def project_boxes(boxes, project, valid):
    chips, robots, raw_robots = [], [], []
    w, h = project.size
    rejected = 0
    for b in sorted(boxes, key=lambda b: -b.confidence):
        x0, y0, x1, y1 = b.xyxy
        u, v = (x0+x1)/2, (y0+y1)/2
        if b.name == 'opponent':
            raw_robots.append(b.xyxy)
            if y1 < h-2:
                x, y = project.raw_to_body([(u, y1)], 'points0')[0]
                if 0 < x < H and abs(y) < W/2:
                    robots.append(dict(x_mm=round(x), y_mm=round(y),
                                       confidence=round(b.confidence, 4), source='yolo'))
            continue
        if (b.name not in DEFAULT_CLASSES and b.name not in PIECE_POINTS) or min(x0, y0, w-1-x1, h-1-y1) < 1:
            rejected += 1
            continue
        # Top-face boxes, not entire cylinders. Only use width as a loose plausibility check.
        (x, y), a, c = project.raw_to_body([(u, v), (x0, v), (x1, v)])
        width = math.dist(a, c)
        if not (0 < x < H and abs(y) < W/2 and 36 <= width <= 105):
            rejected += 1
            continue
        t = dict(x_mm=round(x), y_mm=round(y), team=b.name.split('_')[0],
                 diameter_mm=67., source='yolo', confidence=round(b.confidence, 4),
                 refined=False)
        if b.name in PIECE_POINTS:
            t['glyph_class'] = b.name
        if not valid_disk(t, valid):
            rejected += 1
            continue
        dup = next((d for d in chips if distance(t, d) < 45), None)
        if dup is not None:
            if dup['team'] != t['team']:
                dup.update(team='unknown', conflict=True)
            if dup.get('glyph_class') != t.get('glyph_class'):
                dup.pop('glyph_class', None)
            continue
        chips.append(t)
    return chips, robots, raw_robots, rejected


def merge(chips, disks):
    """One-to-one assignment. HSV disagreement vetoes selection, never overrides the network."""
    edges = sorted((distance(t, d), i, j) for i, t in enumerate(chips) for j, d in enumerate(disks))
    assigned, used = set(), set()
    for dist, i, j in edges:
        if dist > 30:
            break
        if i in assigned or j in used:
            continue
        assigned.add(i)
        used.add(j)
        t, d = chips[i], disks[j]
        if d['team'] not in ('unknown', t['team']):
            t.update(team='unknown', conflict=True)
        t.update(x_mm=d['x_mm'], y_mm=d['y_mm'], diameter_mm=d['diameter_mm'],
                 refined=True, source='yolo+opencv', center_shift_mm=round(dist, 2))
    for j, d in enumerate(disks):
        if j not in used and all(distance(t, d) >= 52 for t in chips):
            chips.append(dict(d, source='opencv', refined=True, confidence=None))
    return sorted(chips, key=lambda t: t['x_mm'])


class Perception:
    def __init__(self, project, model=None, classes=None, size=640, confidence=.55, scan_every=3,
                 detector=None, cv_only=False):
        if scan_every < 1 or not .05 <= confidence <= .99:
            raise ValueError('scan interval or confidence out of range')
        self.project = project
        self.threshold = confidence
        self.detector = None if cv_only else detector
        self.errors = self.retry_at = 0
        self.last_fault = ''
        self.note = 'cv_only' if cv_only else ''
        if detector is None and not cv_only:
            self.detector, self.note = load_detector(model, classes=classes, side=size, confidence=confidence)
        self.scan_every = scan_every
        self.frame = 0
        self.last_count = 0
        self.recheck = False
        # Exclude the image border and the rim of the camera's calibrated footprint.
        self.valid = cv.erode(project.valid['points17'], np.ones((63, 63), np.uint8))
        self.status = {}
        self.robots = []
        self.raw_robots = []

    def process(self, img, bird):
        backend = 'opencv'
        boxes = []
        reason = self.note
        can_see_robot = False
        if self.detector is not None and self.frame < self.retry_at:
            reason = 'retry_wait: ' + self.last_fault
        elif self.detector is not None:
            try:
                predicted = self.detector(img)
                for b in predicted:
                    if (len(b.xyxy) != 4 or not all(map(math.isfinite, b.xyxy))
                            or not 0 <= b.confidence <= 1
                            or b.xyxy[2] <= b.xyxy[0] or b.xyxy[3] <= b.xyxy[1]):
                        raise ValueError('invalid detector box or confidence')
                    if b.confidence >= self.threshold:
                        boxes.append(b)
                backend = self.detector.backend
                can_see_robot = 'opponent' in self.detector.classes
                # Empty and low-confidence scenes are not hardware faults.
                self.errors = self.retry_at = 0
                self.last_fault = ''
            except Exception as exc:
                boxes = []
                self.errors += 1
                self.last_fault = f'{type(exc).__name__}: {str(exc)[:180]}'
                reason = 'inference_error: ' + self.last_fault
                if self.errors >= 3:
                    # Skip ten frames, then probe again without blocking OpenCV in the meantime.
                    self.retry_at = self.frame + 11
        chips, self.robots, self.raw_robots, rejected = project_boxes(boxes, self.project, self.valid)
        if not chips and not reason:
            reason = 'no_valid_piece'
        # Periodic full scans recover completely missed pieces. Recheck on every frame while
        # a CV-only piece exists so its votes can reach replay.Tracks' three-of-five threshold.
        full = bool(not chips or rejected or self.recheck or len(chips) < self.last_count
                    or self.frame % self.scan_every == 0)
        disks = detect(bird) if full else roi_disks(bird, chips)
        disks = [d for d in disks if valid_disk(d, self.valid)]
        result = merge(chips, disks)
        if self.raw_robots:
            # A wheel or sign on another vehicle must not become a selectable disk.
            mask = np.zeros(img.shape[:2], np.uint8)
            for x0, y0, x1, y1 in self.raw_robots:
                cv.rectangle(mask, (int(x0), int(y0)), (round(x1), round(y1)), 255, -1)
            blocked = cv.remap(mask, *self.project.maps['points17'], cv.INTER_NEAREST)
            for t in result:
                u, v = center(t)
                if blocked[v, u]:
                    t.update(team='unknown', occluded=True)
        fallback = sum(t['source'] == 'opencv' for t in result)
        self.recheck = fallback > 0
        self.last_count = len(result)
        self.frame += 1
        self.status = dict(backend=backend, yolo_boxes=len(boxes), rejected=rejected,
                           consecutive_errors=self.errors, retry_after_frames=max(0, self.retry_at-self.frame),
                           cv_scan='full' if full else 'roi', cv_added=fallback,
                           reason=reason or ('partial_miss' if fallback else None),
                           opponent_supported=can_see_robot, opponent_boxes=len(self.raw_robots))
        return result
