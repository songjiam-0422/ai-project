import csv

with open('values.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['address', 'value'])  # 表头
    for i in range(100):
        writer.writerow([i, i + 1])         # 地址=i, 值=i+1