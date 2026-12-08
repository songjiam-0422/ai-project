# from pymodbus.client import ModbusTcpClient
# import csv
# import logging

# # 配置日志，方便查看运行状态
# logging.basicConfig(level=logging.INFO)

# # 1. 连接到你的 Modbus Slave 软件
# #    Slave 软件作为 TCP 服务器在运行
# client = ModbusTcpClient('192.168.4.202', port=502)

# if client.connect():
#     logging.info("✅ 成功连接到 Modbus Slave 服务器")
    
#     # 2. 从 CSV 文件读取地址和值的对应关系
#     #    这里假设 CSV 文件有 'address' 和 'value' 两列
#     with open('values.csv', 'r') as f:
#         reader = csv.DictReader(f)
#         for row in reader:
#             address = int(row['address'])
#             value = int(row['value'])
#             unit_id = 56  # 这里的 Unit ID 对应你 IOT 里的设备地址，例如 1 或 96
            
#             # 3. 写入数据到保持寄存器 (Holding Register)
#             #    对应 Modbus 功能码 06 或 16
#             write_result = client.write_register(address, value, unit=unit_id)
            
#             if write_result.isError():
#                 logging.error(f"❌ 写入寄存器 {address} 失败: {write_result}")
#             else:
#                 logging.info(f"✅ 成功写入: 地址={address}, 值={value}")
    
#     # 4. 关闭连接
#     client.close()
#     logging.info("🔌 连接已关闭")
# else:
#     logging.error("❌ 无法连接到 Modbus Slave，请确认软件已开启并处于监听状态。")

from pymodbus.client import ModbusTcpClient

# 改成 WSL 的网关地址（即 Windows 主机的 IP）
client = ModbusTcpClient('192.168.4.202', port=56)  # ← 改这里
client.connect()

result = client.write_register(0, 999, unit=56)

if result.isError():
    print(f"❌ 写入失败: {result}")
else:
    print("✅ 写入成功！")

client.close()