"""Process frame arrivals in order with background map matching and window updates."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import threading
import time

import numpy as np


class FrameBuffer:
    """Keep IMU readings from dropped images for the next admitted frame."""

    def __init__(self, capacity=10):
        self.capacity = capacity
        self.items, self.pending_imu = deque(), []
        self.cv = threading.Condition()
        self.closed, self.error = False, None
        self.offered, self.dropped = 0, 0
        self.last_offered_s = None

    def offer(self, frame, timestamp, payload, epoch):
        with self.cv:
            self.offered += 1
            self.last_offered_s = time.perf_counter() - epoch
            imu = payload[-1]
            if len(self.items) == self.capacity:
                self.dropped += 1
                if imu is not None and len(imu):
                    self.pending_imu.append(imu)
                return
            if self.pending_imu:
                if imu is not None and len(imu):
                    self.pending_imu.append(imu)
                payload = (*payload[:-1], np.concatenate(self.pending_imu, axis=0))
                self.pending_imu.clear()
            self.items.append((frame, timestamp, payload))
            self.cv.notify()

    def take(self):
        with self.cv:
            self.cv.wait_for(lambda: self.items or self.closed)
            if self.error is not None:
                raise RuntimeError("Input producer failed") from self.error
            return self.items.popleft() if self.items else None

    def close(self, error=None):
        with self.cv:
            self.closed = True
            if error is not None:
                self.error = error
            self.cv.notify_all()


def run_queued(system, reader, matcher, frames, on_output):
    """Track queued frames at the camera rate after synchronous initialization."""
    times = np.asarray([reader.time(frame) for frame in frames])
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Camera timestamps must be finite and strictly increasing")

    buffer = FrameBuffer()
    stop = threading.Event()
    matcher_lock = threading.Lock()
    pending = []
    frame = image = None

    def feed():
        try:
            for next_frame, stamp in zip(frames[1:], times[1:]):
                if stop.is_set():
                    return
                payload = reader.read(next_frame)
                due = epoch + (stamp - times[0])
                if stop.wait(max(0.0, due - time.perf_counter())):
                    return
                buffer.offer(next_frame, stamp, payload, epoch)
        except BaseException as exc:
            buffer.close(exc)
        finally:
            buffer.close()

    def match_image(request, rgb):
        # Recovery and the background worker share a read-only matching model.
        with matcher_lock:
            return matcher(request, rgb)

    def match(request):
        if request.frame != frame:
            raise RuntimeError(
                "Blocking matcher requested an image outside the active frame"
            )
        return match_image(request, image)

    def finish_match(request, rgb):
        system.add_result(match_image(request, rgb))

    def submit_match(request):
        if request.frame != frame:
            raise RuntimeError("Matcher submission does not own the active image")
        pending.append(worker.submit(finish_match, request, image))

    def check_matches():
        active = []
        for future in pending:
            if future.done():
                future.result()
            else:
                active.append(future)
        pending[:] = active

    system.set_matcher(match)
    system.start_background_ba()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="dop-matcher") as worker:
        system.set_match_submitter(submit_match)
        feeder = threading.Thread(target=feed, daemon=True)
        epoch = time.perf_counter()
        feeder.start()
        try:
            while (packet := buffer.take()) is not None:
                check_matches()
                frame, timestamp, payload = packet
                image, gray, attitude, gyro, altitude, imu = payload
                output = system.process(
                    frame, timestamp, gray, attitude, gyro, altitude, imu
                )
                on_output(output)
            worker.shutdown(wait=True)
            check_matches()
            system.finish_background_matching()
            system.finish_background_ba()
            return time.perf_counter() - epoch, buffer
        finally:
            stop.set()
            feeder.join(timeout=30)
            if feeder.is_alive():
                raise RuntimeError("Input producer did not stop")
