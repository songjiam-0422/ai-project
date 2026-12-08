import asyncio
from datetime import datetime, timezone
from modbus_server import ModbusServerWrapper


try:
    from pymodbus.client.asynchronous.async_io import AsyncModbusTcpClient
    HAVE_PYMODBUS = True
except Exception:
    HAVE_PYMODBUS = False

class ModbusDeviceSimulator:

    def __init__(self, device_id: str, sensor_column: str, loader, server_wrapper: ModbusServerWrapper, register_addr: int = 0, interval: float = 3.0, fault_injector=None):
        self.device_id = device_id
        self.sensor = sensor_column
        self.loader = loader
        self.server = server_wrapper
        self.register_addr = register_addr
        self.interval = interval
        self.fault_injector = fault_injector

    def _now(self):
        return datetime.utcnow().replace(tzinfo=timezone.utc).isoformat()

    async def run(self):
        if HAVE_PYMODBUS:
            client = AsyncModbusTcpClient(self.server.host, port=self.server.port)
            await client.connect()
            print(f"[ModbusDevice:{self.device_id}] connected to pymodbus server")
        else:
            client = None
            print(f"[ModbusDevice:{self.device_id}] fallback mode (direct writes)")

        while True:
            # failure handling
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

            try:
                value = float(row.get(self.sensor, 0))
            except Exception:
                value = 0.0

            # prepare register value (simple scaling: round)
            reg_val = int(round(value))

            # simulate drop/delay
            if self.fault_injector and self.fault_injector.should_drop():
                print(f"[ModbusDevice:{self.device_id}] simulated DROP when writing register")
            else:
                if self.fault_injector:
                    await self.fault_injector.maybe_delay()
                if HAVE_PYMODBUS and client:
                    try:
                        await client.write_register(self.register_addr, reg_val)
                        print(f"[ModbusDevice:{self.device_id}] wrote {reg_val} to reg {self.register_addr}")
                    except Exception as e:
                        print(f"[ModbusDevice:{self.device_id}] pymodbus write error: {e}")
                else:
                    self.server.write_register(self.register_addr, reg_val)
                    print(f"[ModbusDevice:{self.device_id}] fallback wrote {reg_val} to reg {self.register_addr}")

            await asyncio.sleep(self.interval)
