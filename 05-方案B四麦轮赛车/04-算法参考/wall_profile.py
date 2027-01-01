"""Sample interior floor and wall faces on a still frame in raw sensor pixels."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from localize import WALLS


def sample(image, u, v, tolerance):
    u, v = int(u), int(v)
    if not (7 <= u < image.shape[1]-7 and 7 <= v < image.shape[0]-7):
        raise ValueError('sample too close to image edge')
    roi = image[v-7:v+8, u-7:u+8].reshape(-1, 3).astype(float)
    color = np.median(roi, axis=0)
    if np.percentile(abs(roi-color).max(axis=1), 90) > tolerance:
        raise ValueError('mixed patch: avoid the seam, pieces, text, shadows and glare')
    return color.astype(int).tolist()


def measured_profile(image, floor, walls, tolerance):
    if not 0 < tolerance <= 80:
        raise ValueError('check tolerance')
    bg = sample(image, *floor, tolerance)
    result = {}
    for name, u, v in walls:
        if name not in WALLS or name in result:
            raise ValueError('select each visible wall once: E W N S')
        reference = sample(image, u, v, tolerance)
        if max(abs(a-b) for a, b in zip(bg, reference)) <= 2*tolerance:
            raise ValueError('insufficient wall/ground contrast: keep correction off')
        result[name] = reference
    return dict(floor_bgr=bg, walls=result, tolerance=tolerance)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calib', required=True, type=Path)
    p.add_argument('--image', required=True, type=Path)
    p.add_argument('--floor', required=True, nargs=2, type=int, metavar=('U', 'V'))
    p.add_argument('--wall', required=True, action='append', nargs=3, metavar=('ID', 'U', 'V'))
    p.add_argument('--tolerance', required=True, type=int)
    p.add_argument('--out', required=True, type=Path)
    opts = p.parse_args()
    cfg = json.loads(opts.calib.read_text(encoding='utf-8-sig'))
    img = cv.imdecode(np.fromfile(str(opts.image), dtype=np.uint8), cv.IMREAD_COLOR)
    if img is None or img.shape[1::-1] != tuple(cfg['size_wh']):
        p.error('unreadable image or calibration resolution mismatch')
    cfg['wall_profile'] = measured_profile(img, opts.floor, opts.wall, opts.tolerance)
    with opts.out.open('x', encoding='utf8') as out:
        json.dump(cfg, out, ensure_ascii=False, indent=2)
    print(json.dumps(cfg['wall_profile']))
