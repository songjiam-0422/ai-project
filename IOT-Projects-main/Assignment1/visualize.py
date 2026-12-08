
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from config import config

def visualize(csv_path, out_path='plots.png'):
    """Create comprehensive visualizations with insights"""
    df = pd.read_csv(csv_path)
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
    
    protocols = df['protocol'].unique()
    colors = {'HTTP': 'blue', 'MQTT': 'red'}
    
    # Print basic summary
    print("\n" + "="*60)
    print("DATA SUMMARY")
    print("="*60)
    print(f"Total messages: {len(df):,}")
    print(f"Unique devices: {df['device_id'].nunique()}")
    print(f"Protocols: {', '.join(protocols)}")
    print("="*60)
    
    # Create comprehensive plots
    fig = plt.figure(figsize=(20, 14))
    gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
    
    # 1. Time Series - All Devices (grouped by protocol)
    ax1 = fig.add_subplot(gs[0, :])
    for protocol in protocols:
        protocol_df = df[df['protocol'] == protocol]
        for dev in protocol_df['device_id'].unique():
            subset = protocol_df[protocol_df['device_id'] == dev]
            ax1.plot(subset['timestamp'], subset['value'], 
                    alpha=0.6, color=colors[protocol], linewidth=1)
    
    legend_elements = [Line2D([0], [0], color='blue', label='HTTP'),
                      Line2D([0], [0], color='red', label='MQTT')]
    ax1.legend(handles=legend_elements, loc='upper left')
    ax1.set_xlabel('Time', fontsize=12)
    ax1.set_ylabel('Sensor Value', fontsize=12)
    ax1.set_title('Time-Series: All Devices (Colored by Protocol)', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # 2. Latency Distribution by Protocol (Box Plot)
    ax2 = fig.add_subplot(gs[1, 0])
    protocol_data = [df[df['protocol'] == p]['latency_ms'].values for p in protocols]
    bp = ax2.boxplot(protocol_data, labels=protocols, patch_artist=True)
    colors_list = [colors[p] for p in protocols]
    for patch, color in zip(bp['boxes'], colors_list):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax2.set_ylabel('Latency (ms)', fontsize=11)
    ax2.set_title('Latency Distribution by Protocol', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Latency Histogram
    ax3 = fig.add_subplot(gs[1, 1])
    for protocol in protocols:
        latency = df[df['protocol'] == protocol]['latency_ms']
        ax3.hist(latency, bins=30, alpha=0.6, label=protocol, 
                color=colors[protocol], edgecolor='black')
    ax3.set_xlabel('Latency (ms)', fontsize=11)
    ax3.set_ylabel('Frequency', fontsize=11)
    ax3.set_title('Latency Distribution (Histogram)', fontsize=12, fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Protocol Comparison (Bar Chart)
    ax4 = fig.add_subplot(gs[1, 2])
    protocol_comparison = df.groupby('protocol').agg({
        'latency_ms': ['mean', 'median'],
        'device_id': 'count'
    })
    protocol_comparison.columns = ['Avg_Latency', 'Median_Latency', 'Message_Count']
    
    x = np.arange(len(protocols))
    width = 0.35
    
    ax4_twin = ax4.twinx()
    ax4.bar(x - width/2, protocol_comparison['Avg_Latency'], 
           width, label='Avg Latency (ms)', color='skyblue', alpha=0.8)
    ax4.bar(x + width/2, protocol_comparison['Median_Latency'], 
           width, label='Median Latency (ms)', color='lightcoral', alpha=0.8)
    ax4_twin.bar(x, protocol_comparison['Message_Count'], 
                width*0.6, label='Message Count', color='lightgreen', alpha=0.6)
    
    ax4.set_xlabel('Protocol', fontsize=11)
    ax4.set_ylabel('Latency (ms)', fontsize=11)
    ax4_twin.set_ylabel('Message Count', fontsize=11, color='green')
    ax4.set_xticks(x)
    ax4.set_xticklabels(protocols)
    ax4.set_title('Protocol Performance Comparison', fontsize=12, fontweight='bold')
    ax4.legend(loc='upper left')
    ax4_twin.legend(loc='upper right')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 5. System Load Over Time
    ax5 = fig.add_subplot(gs[2, :])
    df['minute'] = df['timestamp'].dt.floor('T')
    counts = df.groupby(['minute', 'protocol']).size().unstack(fill_value=0)
    
    for protocol in protocols:
        if protocol in counts.columns:
            ax5.plot(counts.index, counts[protocol], marker='o', 
                    label=protocol, color=colors[protocol], linewidth=2, markersize=4)
    
    ax5.set_xlabel('Time (minute)', fontsize=12)
    ax5.set_ylabel('Messages per Minute', fontsize=12)
    ax5.set_title('System Load Over Time (Messages per Minute)', fontsize=14, fontweight='bold')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    plt.setp(ax5.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    # 6. Device Performance (Average Latency per Device)
    ax6 = fig.add_subplot(gs[3, 0])
    device_perf = df.groupby(['device_id', 'protocol'])['latency_ms'].mean().reset_index()
    device_perf = device_perf.sort_values('latency_ms')
    
    for protocol in protocols:
        subset = device_perf[device_perf['protocol'] == protocol]
        ax6.barh(subset['device_id'], subset['latency_ms'], 
                color=colors[protocol], alpha=0.7, label=protocol)
    
    ax6.set_xlabel('Average Latency (ms)', fontsize=11)
    ax6.set_ylabel('Device ID', fontsize=11)
    ax6.set_title('Device Performance (Avg Latency)', fontsize=12, fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3, axis='x')
    
    
    # 7. Latency Percentiles
    ax8 = fig.add_subplot(gs[3, 2])
    percentiles = [50, 75, 90, 95, 99]
    percentile_data = []
    for protocol in protocols:
        latency = df[df['protocol'] == protocol]['latency_ms']
        percentile_values = [latency.quantile(p/100) for p in percentiles]
        percentile_data.append((protocol, percentile_values))
    
    x = np.arange(len(percentiles))
    width = 0.35
    for i, (protocol, data) in enumerate(percentile_data):
        offset = (i - len(protocols)/2 + 0.5) * width / len(protocols)
        ax8.bar(x + offset, data, width/len(protocols), 
               label=f'{protocol} (n={len(df[df["protocol"] == protocol])})', 
               color=colors[protocol], alpha=0.7)
    
    ax8.set_xlabel('Percentile', fontsize=11)
    ax8.set_ylabel('Latency (ms)', fontsize=11)
    ax8.set_title('Latency Percentiles by Protocol', fontsize=12, fontweight='bold')
    ax8.set_xticks(x)
    ax8.set_xticklabels([f'P{p}' for p in percentiles])
    ax8.legend()
    ax8.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('IoT Sensor Data Analysis Dashboard', fontsize=16, fontweight='bold', y=0.995)
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"\n✅ Visualization saved to {out_path}")
    
    # Key Insights
    print("\n" + "="*60)
    print("KEY INSIGHTS")
    print("="*60)
    
    if len(protocols) > 1:
        http_latency = df[df['protocol'] == 'HTTP']['latency_ms'].mean()
        mqtt_latency = df[df['protocol'] == 'MQTT']['latency_ms'].mean()
        
        print(f"\n🔍 Protocol Comparison:")
        if http_latency > mqtt_latency:
            improvement = ((http_latency - mqtt_latency) / http_latency) * 100
            print(f"   MQTT is {improvement:.1f}% faster than HTTP on average")
            print(f"   HTTP avg latency: {http_latency:.2f} ms")
            print(f"   MQTT avg latency: {mqtt_latency:.2f} ms")
        else:
            improvement = ((mqtt_latency - http_latency) / mqtt_latency) * 100
            print(f"   HTTP is {improvement:.1f}% faster than MQTT on average")
            print(f"   HTTP avg latency: {http_latency:.2f} ms")
            print(f"   MQTT avg latency: {mqtt_latency:.2f} ms")
    
    # Message distribution
    print(f"\n📨 Message Distribution:")
    for protocol in protocols:
        count = len(df[df['protocol'] == protocol])
        percentage = (count / len(df)) * 100
        print(f"   {protocol}: {count:,} messages ({percentage:.1f}%)")
    
    # Latency statistics
    print(f"\n⏱️  Latency Statistics (ms):")
    for protocol in protocols:
        latency = df[df['protocol'] == protocol]['latency_ms']
        print(f"   {protocol}:")
        print(f"      Mean: {latency.mean():.2f} | Median: {latency.median():.2f} | Std: {latency.std():.2f}")
        print(f"      Min: {latency.min():.2f} | Max: {latency.max():.2f} | P95: {latency.quantile(0.95):.2f}")
    
    # Latency variability
    print(f"\n📊 Latency Variability (Coefficient of Variation):")
    for protocol in protocols:
        latency = df[df['protocol'] == protocol]['latency_ms']
        cv = (latency.std() / latency.mean()) * 100 if latency.mean() > 0 else 0
        print(f"   {protocol}: {cv:.1f}% (lower is more consistent)")
    
    print("\n" + "="*60 + "\n")

if __name__ == '__main__':
    # Extract configuration
    csv_path = config['visualization']['csv']
    output_path = config['visualization']['output']
    visualize(csv_path, output_path)
