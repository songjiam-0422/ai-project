import random
import asyncio
import time
from typing import Tuple

class FaultInjector:
    def __init__(self,
                 loss_rate: float = 0.05,
                 latency_range_ms: Tuple[int,int] = (5, 200),
                 fail_prob: float = 0.02,
                 fail_duration_range: Tuple[int,int] = (2, 8)):
        self.loss_rate = loss_rate
        self.min_latency_ms = latency_range_ms[0]
        self.max_latency_ms = latency_range_ms[1]
        self.fail_prob = fail_prob
        self.fail_duration_range = fail_duration_range
        self._failed_until = {}

    def is_failed(self, device_id: str) -> bool:
        return time.time() < self._failed_until.get(device_id, 0)

    def maybe_set_failure(self, device_id: str):
        if random.random() < self.fail_prob:
            dur = random.uniform(self.fail_duration_range[0], self.fail_duration_range[1])
            self._failed_until[device_id] = time.time() + dur
            print(f"[FaultInjector] {device_id} failing for {dur:.1f}s")

    def should_drop(self) -> bool:
        return random.random() < self.loss_rate

    async def maybe_delay(self) -> int:
        if self.max_latency_ms <= 0:
            return 0
        ms = random.randint(self.min_latency_ms, self.max_latency_ms)
        await asyncio.sleep(ms / 1000.0)
        return ms
