import asyncio
import json
from datetime import datetime, timezone

try:
    from aiocoap import Context, Message, POST
    HAVE_AIOCOAP = True
except Exception:
    HAVE_AIOCOAP = False

class CoAPDeviceSimulator:
    def __init__(self, device_id: str, sensor_column: str, loader, interval: float = 4.0, fault_injector=None):
        self.device_id = device_id
        self.sensor = sensor_column
        self.loader = loader
        self.interval = interval
        self.fault_injector = fault_injector

    def _now(self):
        return datetime.utcnow().replace(tzinfo=timezone.utc).isoformat()

    async def run(self):
        if HAVE_AIOCOAP:
            protocol = await Context.create_client_context()
            await asyncio.sleep(0.2)
        else:
            reader, writer = await asyncio.open_connection('localhost', 5683)

        while True:
            if self.fault_injector and self.fault_injector.is_failed(self.device_id):
                await asyncio.sleep(self.interval)
                continue
            if self.fault_injector:
                self.fault_injector.maybe_set_failure(self.device_id)

            row = self.loader.next_row()
            if row is None:
                await asyncio.sleep(self.interval)
                continue

            if not row.get(self.sensor, '') and row.get(self.sensor, '') != 0:
                await asyncio.sleep(self.interval)
                continue

            value = row.get(self.sensor, '')
            payload = {
                "device_id": self.device_id,
                "protocol": "coap",
                "timestamp": row.get('timestamp') or self._now(),
                "sensor": self.sensor,
                "value": value,
                "fault_label": row.get('fault_label', '')
            }

            if self.fault_injector and self.fault_injector.should_drop():
                print(f"[CoAPDevice:{self.device_id}] simulated DROP")
            else:
                if self.fault_injector:
                    await self.fault_injector.maybe_delay()
                if HAVE_AIOCOAP:
                    try:
                        request = Message(code=POST, uri="coap://localhost/sensor", payload=json.dumps(payload).encode('utf-8'))
                        resp = await protocol.request(request).response
                        print(f"[CoAPDevice:{self.device_id}] sent, resp={resp.payload.decode('utf-8')}")
                    except Exception as e:
                        print(f"[CoAPDevice:{self.device_id}] send failed: {e}")
                else:
                    writer.write((json.dumps(payload) + "\n").encode('utf-8'))
                    await writer.drain()
                    ack = await reader.readline()
                    print(f"[CoAPDevice:{self.device_id}] fallback sent, ack={ack.strip().decode('utf-8')}")

            await asyncio.sleep(self.interval)
