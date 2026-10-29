import time
from collections import deque


class FPSCounter:
    """
    Tracks frames-per-second using a sliding window of frame timestamps.
    Also tracks per-model inference times for profiling.

    Usage:
        fps = FPSCounter()
        while True:
            fps.frame_start()

            fps.model_start("yolo")
            # ... run yolo ...
            fps.model_end("yolo")

            fps.frame_end()
            print(fps.get_fps())
            print(fps.get_model_times())  # {"yolo": 12.3, "seg": 25.1} in ms
    """

    def __init__(self, window_size: int = 30):
        """
        Args:
            window_size: Number of frames to average FPS over.
                         Larger = smoother, smaller = more responsive.
        """
        self.window_size = window_size
        self._frame_times = deque(maxlen=window_size)
        self._frame_start_time = None

        # Per-model timing
        self._model_start_times: dict[str, float] = {}
        self._model_durations: dict[str, deque] = {}

    def frame_start(self):
        """Call at the beginning of each frame."""
        self._frame_start_time = time.perf_counter()

    def frame_end(self):
        """Call at the end of each frame."""
        if self._frame_start_time is not None:
            elapsed = time.perf_counter() - self._frame_start_time
            self._frame_times.append(elapsed)

    def model_start(self, model_name: str):
        """Start timing a specific model's inference."""
        self._model_start_times[model_name] = time.perf_counter()

    def model_end(self, model_name: str):
        """Stop timing a specific model's inference."""
        if model_name in self._model_start_times:
            elapsed = time.perf_counter() - self._model_start_times[model_name]
            if model_name not in self._model_durations:
                self._model_durations[model_name] = deque(maxlen=self.window_size)
            self._model_durations[model_name].append(elapsed)

    def get_fps(self) -> float:
        """Get current FPS (averaged over the sliding window)."""
        if len(self._frame_times) < 2:
            return 0.0
        avg_time = sum(self._frame_times) / len(self._frame_times)
        if avg_time == 0:
            return 0.0
        return 1.0 / avg_time

    def get_frame_time_ms(self) -> float:
        """Get average frame time in milliseconds."""
        if not self._frame_times:
            return 0.0
        return (sum(self._frame_times) / len(self._frame_times)) * 1000

    def get_model_times(self) -> dict[str, float]:
        """
        Get average inference time per model in milliseconds.
        Returns: {"yolo": 12.3, "seg": 25.1, "depth": 45.2}
        """
        result = {}
        for name, times in self._model_durations.items():
            if times:
                result[name] = (sum(times) / len(times)) * 1000
        return result

    def get_summary(self) -> str:
        """Get a formatted summary string for display."""
        fps = self.get_fps()
        model_times = self.get_model_times()
        parts = [f"FPS: {fps:.1f}"]
        for name, ms in model_times.items():
            parts.append(f"{name}: {ms:.1f}ms")
        return " | ".join(parts)
