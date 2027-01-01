"""One vision worker for an RDK camera producer and an independent control timer.

The queue has one waiting slot. New camera frames replace unscheduled ones.
The latest result is immutable by convention. Packet creation never waits for inference.
"""
from threading import Condition, Thread
import math
import time

from vehicle_link import process_frame


class VisionWorker:
    def __init__(self, pipeline, *, walls=True):
        self.pipe = pipeline
        self.walls = walls
        self._lock = Condition()
        self._pending = self._output = self._error = None
        self._last = -math.inf
        self._closed = False
        self.dropped = self.processed = 0
        self._thread = Thread(target=self._run, name='rdk-vision', daemon=True)
        self._thread.start()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _check(self):
        if self._error is not None:
            raise RuntimeError('vision worker stopped') from self._error
        if self._closed:
            raise RuntimeError('vision worker closed')

    def submit(self, image, exposure_ms):
        """Submit an exposure on the host's monotonic clock. Does not wait for inference."""
        if not math.isfinite(exposure_ms):
            raise ValueError('invalid exposure')
        # Capture drivers may recycle their buffers as soon as submit returns.
        frame = image.copy()
        with self._lock:
            self._check()
            if exposure_ms <= self._last:
                return False
            self._last = exposure_ms
            self.dropped += int(self._pending is not None)
            self._pending = (frame, exposure_ms)
            self._lock.notify_all()
            return True

    def submit_read(self, read_ns, image, *, camera_delay_ms):
        """Use only with a measured receive-to-exposure offset and a matching host clock."""
        if not math.isfinite(camera_delay_ms) or camera_delay_ms < 0:
            raise ValueError('measure camera delay before using receive timestamps')
        return self.submit(image, read_ns/1e6-camera_delay_ms)

    def latest(self):
        """Read without waiting. VehicleLink.accept rejects reused timestamps."""
        with self._lock:
            self._check()
            return self._output

    def wait_ready(self, timeout=2, *, after_ms=-math.inf):
        """Optional startup check before arming. Never call it from a running control timer."""
        with self._lock:
            def ready():
                return self._output is not None and self._output.exposure_ms > after_ms
            self._lock.wait_for(lambda: ready() or self._error is not None or self._closed, timeout=timeout)
            self._check()
            return ready()

    def _run(self):
        try:
            while True:
                with self._lock:
                    self._lock.wait_for(lambda: self._closed or self._pending is not None)
                    if self._closed:
                        return
                    image, t = self._pending
                    self._pending = None
                start = time.monotonic_ns()
                result = process_frame(self.pipe, image, t, walls=self.walls)
                elapsed_ms = (time.monotonic_ns()-start)/1e6
                with self._lock:
                    if self._closed:
                        return
                    self.processed += 1
                    result.state.update(processing_ms=round(elapsed_ms, 2), dropped=self.dropped)
                    self._output = result
                    self._lock.notify_all()
        except Exception as exc:
            with self._lock:
                self._error = exc
                self._pending = self._output = None
                self._lock.notify_all()

    def close(self):
        with self._lock:
            self._closed = True
            self._pending = self._output = None
            self._lock.notify_all()
        self._thread.join(timeout=2)
        if self._thread.is_alive():
            raise TimeoutError('vision backend did not return within 2 seconds')
