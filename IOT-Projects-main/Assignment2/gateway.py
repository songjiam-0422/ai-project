import asyncio
import time
from typing import Dict
from storage.csv_storage import CSVStorage

class Gateway:
    def __init__(self, storage: CSVStorage):
        self.storage = storage
        self.queue = asyncio.Queue()
        self.latencies = []
        self.counts = {'sent':0,'recv':0}

    async def start(self):
        asyncio.create_task(self._consumer())

    async def _consumer(self):
        while True:
            item = await self.queue.get()
            payload = item.get('payload', {})
            sent_ts = item.get('sent_ts', time.time())
            recv_ts = time.time()
            latency_ms = (recv_ts - sent_ts) * 1000.0
            self.latencies.append(latency_ms)
            record = {
                'device_id': payload.get('device_id', 'unknown'),
                'timestamp': payload.get('timestamp') or time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(sent_ts)),
                'protocol': payload.get('protocol'),
                'sensor': payload.get('sensor'),
                'value': payload.get('value'),
                'latency_ms': round(latency_ms, 2),
                'fault_label': payload.get('fault_label', '')
            }
            self.storage.save(record)
            self.counts['recv'] = self.counts.get('recv',0) + 1
            self.queue.task_done()

    async def send(self, payload: Dict):
        self.counts['sent'] = self.counts.get('sent',0) + 1
        await self.queue.put({'payload': payload, 'sent_ts': time.time()})
