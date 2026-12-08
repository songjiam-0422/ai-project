import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def visualize(csv_path="gateway_output.csv", output="assignment_plots.png"):
    print(f"[Visualize] Loading {csv_path}...")
    df = pd.read_csv(csv_path)

    # Normalize timestamp
    try:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    except:
        df["timestamp"] = pd.to_datetime(df.index, unit="s")

    df["latency_ms"] = pd.to_numeric(df["latency_ms"], errors="coerce")


    modbus_df = df[df["protocol"] == "modbus"].copy()
    coap_df = df[df["protocol"] == "coap"].copy()


    fig, ax = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Assignment Visualization Dashboard", fontsize=18, fontweight="bold")

    ax1 = ax[0, 0]
    if not modbus_df.empty:
        ax1.plot(modbus_df["timestamp"], modbus_df["value"], label="Modbus - vibration")
    if not coap_df.empty:
        ax1.plot(coap_df["timestamp"], coap_df["value"], label="CoAP - temperature")

    ax1.set_title("Time-Series: Modbus vs CoAP")
    ax1.set_xlabel("Time")
    ax1.set_ylabel("Sensor Value")
    ax1.legend()


    ax2 = ax[0, 1]
    if not modbus_df.empty:
        ax2.hist(modbus_df["latency_ms"].dropna(), bins=25, alpha=0.6, label="Modbus")
    if not coap_df.empty:
        ax2.hist(coap_df["latency_ms"].dropna(), bins=25, alpha=0.6, label="CoAP")

    ax2.set_title("Latency Comparison (Modbus vs CoAP)")
    ax2.set_xlabel("Latency (ms)")
    ax2.set_ylabel("Frequency")
    ax2.legend()


    ax3 = ax[1, 0]

    devices = df["device_id"].unique()
    results = []

    for dev in devices:
        sub = df[df["device_id"] == dev]
        if sub.empty:
            continue

        received = len(sub)
        expected = sub["timestamp"].count()
        dropped = max(expected - received, 0)

        fault_vals = sub["fault_label"].dropna()
        try:
            fault_prob = np.mean((fault_vals.astype(float) != 0))
        except:
            fault_prob = 0.0

        pdr = received / (received + dropped + 1e-9)
        results.append((dev, fault_prob, pdr))

    if results:
        devices_list = [r[0] for r in results]
        fault_probs = [r[1] for r in results]
        pdr_vals = [r[2] for r in results]

        ax3.scatter(fault_probs, pdr_vals, s=120, c="purple")
        for i, dev in enumerate(devices_list):
            ax3.annotate(dev, (fault_probs[i], pdr_vals[i]))

    ax3.set_title("Packet Delivery Ratio vs Fault Probability")
    ax3.set_xlabel("Fault Probability (estimated)")
    ax3.set_ylabel("PDR = received / sent")
    ax3.grid(True)


    ax4 = ax[1, 1]

    df_sorted = df.sort_values(by="timestamp")
    df_sorted["jitter"] = df_sorted["latency_ms"].diff().abs()

    ax4.plot(df_sorted["timestamp"], df_sorted["jitter"], color="darkorange")
    ax4.set_title("End-to-End Jitter Over Time")
    ax4.set_xlabel("Time")
    ax4.set_ylabel("Jitter (|Δ latency| ms)")
    ax4.grid(True)

    # Save
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output, dpi=150)
    plt.close()

    print(f"📊 Saved assignment plots as {output}")


if __name__ == "__main__":
    visualize()
