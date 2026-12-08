import asyncio
import signal
import sys
from storage.csv_storage import CSVStorage
from utils.csv_loader import CSVSensorLoader
from fault_injector import FaultInjector
from gateway import Gateway
from modbus_server import ModbusServerWrapper
from modbus_device import ModbusDeviceSimulator
from coap_server import start_coap_server
from coap_device import CoAPDeviceSimulator

CSV_INPUT = "industrial_fault_iot.csv"   # put the downloaded CSV here (the one you specified)
OUTPUT_CSV = "gateway_output.csv"
RUN_DURATION = 60  # seconds to run the entire simulation

async def run():
    storage = CSVStorage(OUTPUT_CSV)
    gateway = Gateway(storage)
    await gateway.start()

    loader = CSVSensorLoader(CSV_INPUT)

    fi = FaultInjector(loss_rate=0.1, latency_range_ms=(10,200), fail_prob=0.03, fail_duration_range=(2,6))

    # start modbus server
    modbus_server = ModbusServerWrapper(host='localhost', port=5020)
    modbus_server.start()

    # start coap server
    coap_task = asyncio.create_task(start_coap_server(gateway, bind_host='localhost', bind_port=5683))

    # create device simulators
    modbus_dev = ModbusDeviceSimulator(
        device_id="device_vibration",
        sensor_column="vibration",
        loader=loader,
        server_wrapper=modbus_server,
        register_addr=0,
        interval=2.5,
        fault_injector=fi
    )

    coap_dev = CoAPDeviceSimulator(
        device_id="device_temperature",
        sensor_column="temperature",
        loader=loader,
        interval=3.0,
        fault_injector=fi
    )

    tasks = [
        asyncio.create_task(modbus_dev.run()),
        asyncio.create_task(coap_dev.run())
    ]

    # Poll modbus register
    async def modbus_poller():
        while True:
            val = modbus_server.read_register(0)
            payload = {
                "device_id": "device_vibration",
                "protocol": "modbus",
                "timestamp": None,
                "sensor": "vibration",
                "value": val,
                "fault_label": ""
            }
            await gateway.send(payload)
            await asyncio.sleep(2.0)

    tasks.append(asyncio.create_task(modbus_poller()))

    print(f"Running simulation for {RUN_DURATION} seconds...")
    try:
        await asyncio.sleep(RUN_DURATION)
    finally:
        print("Time limit reached,stopping tasks.")

        for task in tasks:
            task.cancel()
        coap_task.cancel()

        print("Tasks stopped")

if __name__ == "__main__":
    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        print("Interrupted")
        sys.exit(0)