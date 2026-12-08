"""
Visualization module for RUL prediction analysis
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import os
from config import PLOTS_DIR, SENSOR_COLUMNS, OPERATIONAL_COLUMNS, CYCLE_COLUMN, UNIT_COLUMN


class RULVisualizer:
    """Visualizer for RUL prediction results and data analysis"""
    
    def __init__(self, output_dir=PLOTS_DIR):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (12, 6)
    
    def plot_sensor_trends(self, data, engine_ids=None, n_engines=5, save_path=None):
        """
        Plot sensor trends for multiple engines
        """
        if engine_ids is None:
            engine_ids = data[UNIT_COLUMN].unique()[:n_engines]
        
        n_sensors = min(6, len(SENSOR_COLUMNS))  # Plot first 6 sensors
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        for idx, sensor in enumerate(SENSOR_COLUMNS[:n_sensors]):
            ax = axes[idx]
            for engine_id in engine_ids:
                engine_data = data[data[UNIT_COLUMN] == engine_id].sort_values(CYCLE_COLUMN)
                ax.plot(engine_data[CYCLE_COLUMN], engine_data[sensor], 
                       label=f'Engine {engine_id}', alpha=0.7, linewidth=1.5)
            
            ax.set_xlabel('Cycle')
            ax.set_ylabel('Sensor Value')
            ax.set_title(f'{sensor} Trend')
            ax.legend(loc='best', fontsize=8)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'sensor_trends.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved sensor trends plot to {save_path}")
    
    def plot_rul_vs_cycles(self, data, engine_ids=None, n_engines=10, save_path=None):
        """
        Plot RUL vs cycles for multiple engines
        """
        if engine_ids is None:
            engine_ids = data[UNIT_COLUMN].unique()[:n_engines]
        
        fig, ax = plt.subplots(figsize=(14, 8))
        
        for engine_id in engine_ids:
            engine_data = data[data[UNIT_COLUMN] == engine_id].sort_values(CYCLE_COLUMN)
            max_cycle = engine_data[CYCLE_COLUMN].max()
            rul = max_cycle - engine_data[CYCLE_COLUMN]
            
            ax.plot(engine_data[CYCLE_COLUMN], rul, label=f'Engine {engine_id}', 
                   alpha=0.7, linewidth=2)
        
        ax.set_xlabel('Cycle', fontsize=12)
        ax.set_ylabel('Remaining Useful Life (RUL)', fontsize=12)
        ax.set_title('RUL vs Cycles for Multiple Engines', fontsize=14, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'rul_vs_cycles.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved RUL vs cycles plot to {save_path}")
    
    def plot_rul_distribution(self, data, save_path=None):
        """Plot distribution of RUL values across all engines"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Calculate RUL for all engines
        all_rul = []
        for unit_id in data[UNIT_COLUMN].unique():
            unit_data = data[data[UNIT_COLUMN] == unit_id]
            max_cycle = unit_data[CYCLE_COLUMN].max()
            rul = max_cycle - unit_data[CYCLE_COLUMN]
            all_rul.extend(rul.values)
        
        all_rul = np.array(all_rul)
        
        # Histogram
        axes[0].hist(all_rul, bins=50, edgecolor='black', alpha=0.7)
        axes[0].set_xlabel('RUL (Cycles)')
        axes[0].set_ylabel('Frequency')
        axes[0].set_title('RUL Distribution')
        axes[0].grid(True, alpha=0.3)
        
        # Box plot
        axes[1].boxplot(all_rul, vert=True)
        axes[1].set_ylabel('RUL (Cycles)')
        axes[1].set_title('RUL Box Plot')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'rul_distribution.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved RUL distribution plot to {save_path}")
    
    def plot_non_iid_analysis(self, client_data_dict, save_path=None):
        """
        Plot non-IID analysis: RUL distributions and degradation patterns per client
        """
        n_clients = len(client_data_dict)
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        
        # 1. RUL distribution per client
        ax = axes[0, 0]
        for client_id, (X, y, _) in client_data_dict.items():
            ax.hist(y, bins=30, alpha=0.5, label=f'Client {client_id}')
        ax.set_xlabel('RUL')
        ax.set_ylabel('Frequency')
        ax.set_title('RUL Distribution per Client (Non-IID)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # 2. Degradation length per client
        ax = axes[0, 1]
        degradation_lengths = [len(y) for _, (_, y, _) in client_data_dict.items()]
        client_ids = list(client_data_dict.keys())
        ax.bar(range(len(client_ids)), degradation_lengths, alpha=0.7)
        ax.set_xlabel('Client ID')
        ax.set_ylabel('Number of Windows')
        ax.set_title('Degradation Length per Client')
        ax.set_xticks(range(len(client_ids)))
        ax.set_xticklabels([f'C{i}' for i in client_ids], rotation=45)
        ax.grid(True, alpha=0.3)
        
        # 3. Mean RUL per client
        ax = axes[1, 0]
        mean_rul = [np.mean(y) for _, (_, y, _) in client_data_dict.items()]
        ax.bar(range(len(client_ids)), mean_rul, alpha=0.7, color='orange')
        ax.set_xlabel('Client ID')
        ax.set_ylabel('Mean RUL')
        ax.set_title('Mean RUL per Client')
        ax.set_xticks(range(len(client_ids)))
        ax.set_xticklabels([f'C{i}' for i in client_ids], rotation=45)
        ax.grid(True, alpha=0.3)
        
        # 4. RUL variance per client
        ax = axes[1, 1]
        rul_variance = [np.var(y) for _, (_, y, _) in client_data_dict.items()]
        ax.bar(range(len(client_ids)), rul_variance, alpha=0.7, color='green')
        ax.set_xlabel('Client ID')
        ax.set_ylabel('RUL Variance')
        ax.set_title('RUL Variance per Client')
        ax.set_xticks(range(len(client_ids)))
        ax.set_xticklabels([f'C{i}' for i in client_ids], rotation=45)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'non_iid_analysis.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved non-IID analysis plot to {save_path}")
    
    def plot_training_history(self, history, save_path=None):
        """Plot training history (loss and metrics)"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss
        axes[0].plot(history.history['loss'], label='Train Loss', linewidth=2)
        if 'val_loss' in history.history:
            axes[0].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss (MSE)')
        axes[0].set_title('Training Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # MAE
        axes[1].plot(history.history['mae'], label='Train MAE', linewidth=2)
        if 'val_mae' in history.history:
            axes[1].plot(history.history['val_mae'], label='Val MAE', linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('MAE')
        axes[1].set_title('Mean Absolute Error')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'training_history.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved training history plot to {save_path}")
    
    def plot_federated_convergence(self, round_metrics, save_path=None):
        """Plot federated learning convergence over rounds"""
        rounds = range(1, len(round_metrics) + 1)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Loss convergence
        if 'loss' in round_metrics[0]:
            losses = [m['loss'] for m in round_metrics]
            axes[0].plot(rounds, losses, marker='o', linewidth=2, markersize=6)
            axes[0].set_xlabel('Communication Round')
            axes[0].set_ylabel('Loss (MSE)')
            axes[0].set_title('Federated Learning Loss Convergence')
            axes[0].grid(True, alpha=0.3)
        
        # MAE convergence
        if 'mae' in round_metrics[0]:
            maes = [m['mae'] for m in round_metrics]
            axes[1].plot(rounds, maes, marker='s', linewidth=2, markersize=6, color='orange')
            axes[1].set_xlabel('Communication Round')
            axes[1].set_ylabel('MAE')
            axes[1].set_title('Federated Learning MAE Convergence')
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'federated_convergence.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved federated convergence plot to {save_path}")
    
    def plot_prediction_comparison(self, y_true, y_pred, model_name="Model", save_path=None):
        """Plot predicted vs actual RUL"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Scatter plot
        axes[0].scatter(y_true, y_pred, alpha=0.5, s=20)
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        axes[0].set_xlabel('Actual RUL')
        axes[0].set_ylabel('Predicted RUL')
        axes[0].set_title(f'{model_name} - Predicted vs Actual RUL')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Residual plot
        residuals = y_true - y_pred
        axes[1].scatter(y_pred, residuals, alpha=0.5, s=20)
        axes[1].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[1].set_xlabel('Predicted RUL')
        axes[1].set_ylabel('Residuals (Actual - Predicted)')
        axes[1].set_title(f'{model_name} - Residual Plot')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, f'{model_name.lower().replace(" ", "_")}_predictions.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved prediction comparison plot to {save_path}")
    
    def plot_model_comparison(self, results_dict, save_path=None):
        """Compare performance of different models"""
        models = list(results_dict.keys())
        metrics = ['mae', 'rmse', 'r2']
        
        fig, axes = plt.subplots(1, len(metrics), figsize=(15, 5))
        
        for idx, metric in enumerate(metrics):
            values = [results_dict[model].get(metric, 0) for model in models]
            axes[idx].bar(models, values, alpha=0.7)
            axes[idx].set_ylabel(metric.upper())
            axes[idx].set_title(f'{metric.upper()} Comparison')
            axes[idx].tick_params(axis='x', rotation=45)
            axes[idx].grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path is None:
            save_path = os.path.join(self.output_dir, 'model_comparison.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved model comparison plot to {save_path}")
