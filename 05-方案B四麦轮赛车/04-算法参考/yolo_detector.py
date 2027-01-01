"""YOLOv8 Detect inference. API returns boxes on the unmodified BGR sensor image.

ONNX: one decoded cx,cy,w,h,probabilities tensor (no embedded NMS or objectness).
X5: packed NV12 .bin with six pre-sigmoid, pre-DFL heads (8/16/32).
A foreign class map or output layout is a fault, never silently a chess model.
"""
import ast
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

DEFAULT_CLASSES = ('red_piece', 'white_piece', 'opponent')
PIECE_POINTS = {
    f'{team}_{glyph}': points
    for team, glyphs in [('red', '帅车马炮相仕兵'), ('white', '将车马炮象士卒')]
    for glyph, points in zip(glyphs, (10, 5, 3, 3, 2, 2, 1))
}
MODEL_DIR = Path(__file__).resolve().parent / 'models'


@dataclass(frozen=True)
class Box:
    name: str
    confidence: float
    xyxy: tuple


def class_map(names):
    names = tuple(names)
    pieces = set(names) - {'opponent'}
    if len(set(names)) != len(names) or pieces not in (set(DEFAULT_CLASSES[:2]), set(PIECE_POINTS)):
        raise ValueError('use the red/white or 14-glyph class map with optional opponent')
    return names


def letterbox(bgr, size):
    h, w = bgr.shape[:2]
    gain = min(size/w, size/h)
    nw, nh = max(1, round(w*gain)), max(1, round(h*gain))
    left, top = (size-nw)//2, (size-nh)//2
    out = np.full((size, size, 3), 114, np.uint8)
    out[top:top+nh, left:left+nw] = cv.resize(bgr, (nw, nh))
    return out, (nw/w, nh/h, left, top)


def packed_nv12(bgr):
    yuv = cv.cvtColor(bgr, cv.COLOR_BGR2YUV_I420).reshape(-1)
    n = bgr.shape[0] * bgr.shape[1]
    out = np.empty_like(yuv)
    out[:n] = yuv[:n]
    out[n::2], out[n+1::2] = yuv[n:n+n//4], yuv[n+n//4:]
    return out


def dequantize(data, scale=None, zero=None, axis=-1):
    a = np.asarray(data)
    if a.dtype.kind == 'f':
        return a.astype(np.float32, copy=False)
    if a.dtype.kind not in 'iu' or scale is None:
        raise ValueError('integer tensor needs SCALE metadata')
    s = np.asarray(scale, np.float32).ravel()
    z = np.asarray(0 if zero is None else zero, np.float32).ravel()
    if not z.size:
        z = np.zeros(1, np.float32)
    if not s.size or not np.isfinite(s).all() or np.min(s) <= 0 or not np.isfinite(z).all():
        raise ValueError('invalid quantization')
    shape = [1]*a.ndim
    if max(s.size, z.size) > 1:
        if not -a.ndim <= axis < a.ndim or max(s.size, z.size) != a.shape[axis]:
            raise ValueError('quantization axis mismatch')
        shape[axis] = -1
    return (a.astype(np.float32) - z.reshape(shape if z.size > 1 else (1,))) * s.reshape(
        shape if s.size > 1 else (1,))


def onnx_rows(tensor, nc):
    a = np.asarray(tensor, dtype=np.float32)
    if a.ndim != 3 or a.shape[0] != 1 or (a.shape[1] == 4+nc) == (a.shape[2] == 4+nc):
        raise ValueError(f'expected YOLOv8 [1,{4+nc},N] or [1,N,{4+nc}] without NMS, got {a.shape}')
    a = a[0].T if a.shape[1] == 4+nc else a[0]
    if (not np.isfinite(a).all() or (a[:, 4:] < 0).any() or (a[:, 4:] > 1).any()):
        raise ValueError('non-finite boxes or invalid class probabilities')
    return a


def dfl_rows(outputs, side, nc, threshold):
    """Pair cls and DFL heads by grid size and channels, independent of output names/order."""
    if len(outputs) != 6:
        raise ValueError('expected three cls + three DFL heads')
    grids = {side//s: s for s in (8, 16, 32)}
    groups = {}
    for a in outputs:
        a = np.asarray(a)
        if a.ndim != 4 or a.shape[0] != 1 or not np.isfinite(a).all():
            raise ValueError('bad X5 head')
        a = a[0]
        if a.shape[1] == a.shape[2] and a.shape[0] in (nc, 64):
            a = a.transpose(1, 2, 0)
        h, w, channels = a.shape
        if h != w or h not in grids or channels not in (nc, 64) or (h, channels) in groups:
            raise ValueError(f'bad X5 grid/classes {a.shape}')
        groups[h, channels] = a
    rows = []
    for n, stride in grids.items():
        cls = groups[n, nc]
        y, x = np.where(cls.max(axis=2) >= np.log(threshold/(1-threshold)))
        if not len(x):
            continue
        scores = 1/(1 + np.exp(-np.clip(cls[y, x], -80, 80)))
        logits = groups[n, 64][y, x].reshape(-1, 4, 16)
        p = np.exp(logits - logits.max(axis=-1, keepdims=True))
        l, t, r, b = ((p @ np.arange(16, dtype=np.float32))/p.sum(axis=-1)).T
        xywh = np.column_stack((x+.5+(r-l)*.5, y+.5+(b-t)*.5, l+r, t+b))*stride
        rows.append(np.column_stack((xywh, scores)))
    return np.concatenate(rows) if rows else np.empty((0, 4+nc), np.float32)


def filter_boxes(rows, classes, letter, shape, threshold=.55, iou=.45):
    """Class-wise NMS, remove letterbox padding, keep coordinates in raw-image pixels."""
    sx, sy, left, top = letter
    h, w = shape[:2]
    if not len(rows):
        return []
    scores = rows[:, 4:].max(axis=1)
    ids = rows[:, 4:].argmax(axis=1)
    keep = np.flatnonzero((scores >= threshold) & (rows[:, 2] > 0) & (rows[:, 3] > 0))
    keep = keep[np.argsort(-scores[keep])[:1000]]
    result = []
    for idx, name in enumerate(classes):
        sel = keep[ids[keep] == idx]
        if not len(sel):
            continue
        boxes = rows[sel, :4].copy()
        boxes[:, :2] -= boxes[:, 2:]*.5
        chosen = cv.dnn.NMSBoxes(boxes.tolist(), scores[sel].tolist(), 0., iou)
        for k in np.asarray(chosen, dtype=int).ravel():
            x, y, bw, bh = boxes[k].tolist()
            u0, v0 = max(0., (x-left)/sx), max(0., (y-top)/sy)
            u1, v1 = min(w-1., (x+bw-left)/sx), min(h-1., (y+bh-top)/sy)
            if u1-u0 >= 3 and v1-v0 >= 3:
                result.append(Box(name, float(scores[sel[k]]), (u0, v0, u1, v1)))
    return sorted(result, key=lambda b: -b.confidence)[:64]


class Onnx:
    backend = 'onnx-cpu'

    def __init__(self, file, names=None, side=640):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.net = ort.InferenceSession(str(file), sess_options=opts, providers=['CPUExecutionProvider'])
        (inp,) = self.net.get_inputs()
        (out,) = self.net.get_outputs()
        self.input, self.output = inp.name, out.name
        batch, channels, h, w = inp.shape
        if (isinstance(batch, int) and batch != 1) or channels != 3 or inp.type != 'tensor(float)':
            raise ValueError('expected batch=1 RGB NCHW float32 model')
        if h != w and isinstance(h, int) and isinstance(w, int):
            raise ValueError('use square model input')
        self.side = next((d for d in (h, w) if isinstance(d, int)), side)
        meta = self.net.get_modelmeta().custom_metadata_map
        if meta.get('task', 'detect') != 'detect':
            raise ValueError('not an object detector')
        args = meta.get('args', '').lower().replace(' ', '').replace("'", '').replace('"', '')
        if 'nms:true' in args or 'end2end:true' in args or meta.get('end2end', '').lower() == 'true':
            raise ValueError('export with nms=False and end2end=False')
        if 'names' in meta:
            labels = ast.literal_eval(meta['names'])
            embedded = tuple(labels[i] if isinstance(labels, list) or i in labels else labels[str(i)]
                             for i in range(len(labels)))
            if names is None:
                names = embedded
            elif len(names) != len(embedded) or (set(embedded) <= set(DEFAULT_CLASSES).union(PIECE_POINTS)
                                                  and tuple(names) != embedded):
                raise ValueError('model and specified class map disagree')
        if names is None:
            raise ValueError('no ONNX class metadata, specify --classes in training order')
        self.classes = class_map(names)
        # A two-class xywh + scores layout could otherwise be mistaken for xyxy + conf + id.
        self.n = sum((self.side//stride)**2 for stride in (8, 16, 32))

    def predict(self, image, threshold):
        x = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1)[None], np.float32)
        x *= 1/255
        (out,) = self.net.run([self.output], {self.input: x})
        a = onnx_rows(out, len(self.classes))
        if len(a) != self.n:
            raise ValueError(f'incompatible detector output: expected {self.n} anchors, got {len(a)}')
        return a


class X5:
    """Single packed NV12 .bin. Current hbm_runtime or legacy pyeasy_dnn."""
    def __init__(self, file, names=None, side=640):
        self.classes = class_map(DEFAULT_CLASSES if names is None else names)
        self.side = side
        try:
            import hbm_runtime
        except ImportError:
            from hobot_dnn import pyeasy_dnn
            self.backend = 'x5-pyeasy'
            (self.net,) = pyeasy_dnn.load(str(file))
            (inp,) = self.net.inputs
            shape = inp.properties.shape
        else:
            self.backend = 'x5-hbm'
            self.net = hbm_runtime.HB_HBMRuntime(str(file))
            (self.model,) = self.net.model_names
            (self.input,) = self.net.input_names[self.model]
            self.outputs = self.net.output_names[self.model]
            shape = self.net.input_shapes[self.model][self.input]
        if tuple(shape).count(side) < 2:
            raise ValueError(f'check --size for square NV12 model, got {shape}')

    def predict(self, image, threshold):
        raw = packed_nv12(image)
        heads = []
        if self.backend == 'x5-hbm':
            data = self.net.run({self.model: {self.input: raw}})[self.model]
            for name in self.outputs:
                a = np.asarray(data[name])
                if a.dtype.kind == 'f':
                    heads.append(dequantize(a))
                else:
                    q = self.net.output_quants[self.model][name]
                    heads.append(dequantize(a, q.scale, q.zero_point, q.axis))
        else:
            values = self.net.forward(raw)
            for tensor in values:
                a = np.asarray(tensor.buffer)
                q = tensor.properties
                axis = 1 if a.ndim == 4 and a.shape[2] == a.shape[3] else -1
                heads.append(dequantize(a, getattr(q, 'scale_data', None),
                                        getattr(q, 'zero_point_data', None), axis))
        return dfl_rows(heads, self.side, len(self.classes), threshold)


class Detector:
    def __init__(self, file, classes=None, side=640, confidence=.55):
        file = Path(file)
        if not file.is_file():
            raise FileNotFoundError(file)
        runner = {'.onnx': Onnx, '.bin': X5}.get(file.suffix.lower())
        if runner is None:
            raise ValueError('use ONNX or X5 .bin, export .pt first')
        self.runner = runner(file, classes, side)
        self.side = self.runner.side
        if self.side < 160 or self.side % 32 or not .05 <= confidence <= .99:
            raise ValueError('check size or confidence')
        self.confidence = confidence
        self.classes = self.runner.classes
        self.backend = self.runner.backend

    def __call__(self, image):
        small, scale = letterbox(image, self.side)
        rows = self.runner.predict(small, self.confidence)
        return filter_boxes(rows, self.classes, scale, image.shape, self.confidence)


def load_detector(model=None, **kwargs):
    """Automatic lookup deliberately excludes the synthetic demo weights."""
    files = [Path(model)] if model else [MODEL_DIR/'chess.bin', MODEL_DIR/'chess.onnx']
    reasons = []
    for file in files:
        if not model and not file.is_file():
            continue
        try:
            return Detector(file, **kwargs), '; '.join(reasons)
        except Exception as exc:  # Vendor and ORT libraries have different exception hierarchies.
            reasons.append(f'{file.name}: {type(exc).__name__}: {str(exc)[:200]}')
    return None, '; '.join(reasons) or 'no_model'
