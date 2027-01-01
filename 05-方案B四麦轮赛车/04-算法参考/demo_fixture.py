"""Deterministic detector stub for the bundled offline frame ONLY. No weights or training."""
from pathlib import Path

from yolo_detector import Box

FIXTURES = Path(__file__).resolve().parent/'fixtures'


def sample_bank():
    """Only for the bundled synthetic test. Four same-frame crops, no file output."""
    import cv2 as cv
    import numpy as np
    from recognize import build
    image = cv.imdecode(np.fromfile(FIXTURES/'sample_frame.png', np.uint8), cv.IMREAD_COLOR)
    if image is None or image.shape != (1100, 1200, 3):
        raise ValueError('invalid sample frame')
    centers = [('red', '帅', 10, 576, 858), ('red', '兵', 1, 379, 718),
               ('white', '卒', 1, 263, 840), ('white', '马', 3, 790, 775)]
    return build([(team, label, points, image[v-32:v+33, u-32:u+33])
                  for team, label, points, u, v in centers])


class StubDetector:
    backend = 'mock-boxes'
    classes = ('red_piece', 'white_piece')

    def __call__(self, image):
        if image.shape != (1100, 1200, 3):
            raise ValueError('only for fixtures/sample_frame.png')
        # Intentional box centre errors. Leave out the fourth disk to exercise recovery.
        return [Box('red_piece', .89, (546, 823, 612, 889)),
                Box('white_piece', .81, (230, 807, 296, 873)),
                Box('white_piece', .84, (764, 741, 830, 807))]
