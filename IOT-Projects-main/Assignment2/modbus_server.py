# modbus_server.py
import asyncio
import threading
import time

try:
    from pymodbus.server.async_io import StartTcpServer
    from pymodbus.datastore import ModbusSlaveContext, ModbusServerContext
    from pymodbus.datastore import ModbusSequentialDataBlock
    HAVE_PYMODBUS = True
except Exception:
    HAVE_PYMODBUS = False

class ModbusServerWrapper:
    def __init__(self, host='localhost', port=5020, num_registers=100):
        self.host = host
        self.port = port
        self.registers = [0] * num_registers

    def start(self):
        if HAVE_PYMODBUS:
            def run_server():
                store = ModbusSlaveContext(hr=ModbusSequentialDataBlock(0, self.registers.copy()))
                context = ModbusServerContext(slaves=store, single=True)
                print(f"[ModbusServer] Starting pymodbus async server on {self.host}:{self.port}")
                asyncio.run(StartTcpServer(context, address=(self.host, self.port)))
            t = threading.Thread(target=run_server, daemon=True)
            t.start()
        else:
            print("[ModbusServer] pymodbus not installed — using fallback register store")


    def read_register(self, addr: int) -> int:
        if 0 <= addr < len(self.registers):
            return self.registers[addr]
        return 0

    def write_register(self, addr: int, value: int):
        if 0 <= addr < len(self.registers):
            self.registers[addr] = int(value)
