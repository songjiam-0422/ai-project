"""
Visualization module for IDS results.
Creates plots for features, model performance, and fault injection analysis.
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import json
from pathlib import Path

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


class IDSVisualizer:
    """Creates visualizations for IDS analysis."""
    
    def __init__(self, output_dir: str = "plots"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
    
    def plot_feature_distributions(self, df: pd.DataFrame, feature_cols: List[str], 
                                   label_col: str = 'binary_label', n_features: int = 12):
        """Plot distributions of key features."""
        n_features = min(n_features, len(feature_cols))
        selected_features = feature_cols[:n_features]
        
        n_cols = 4
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 4 * n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else []
        
        for idx, feature in enumerate(selected_features):
            if feature not in df.columns:
                continue
            
            ax = axes[idx] if len(axes) > 0 else plt.gca()
            
            # Plot distributions by label
            if label_col in df.columns:
                for label in sorted(df[label_col].unique()):
                    mask = df[label_col] == label
                    ax.hist(df[mask][feature].dropna(), alpha=0.5, label=f'Label {label}', bins=30)
                ax.legend()
            else:
                ax.hist(df[feature].dropna(), bins=30)
            
            ax.set_title(feature)
            ax.set_xlabel('Value')
            ax.set_ylabel('Frequency')
        
        # Hide unused subplots
        for idx in range(len(selected_features), len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'feature_distributions.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                             labels: Optional[List] = None, title: str = "Confusion Matrix"):
        """Plot confusion matrix."""
        from sklearn.metrics import confusion_matrix
        
        # Ensure binary classification uses [0, 1] labels
        if labels is None:
            unique_labels = sorted(set(y_true) | set(y_pred))
            if len(unique_labels) == 2 and all(l in [0, 1] for l in unique_labels):
                labels = [0, 1]
            else:
                labels = unique_labels
        
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        
        # Create descriptive labels for binary classification
        if len(labels) == 2 and labels == [0, 1]:
            label_names = ['Normal', 'Attack']
        else:
            label_names = [str(l) for l in labels]
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=label_names,
                   yticklabels=label_names,
                   cbar_kws={'label': 'Count'})
        plt.title(title, fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig(self.output_dir / f'confusion_matrix_{title.lower().replace(" ", "_")}.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_model_comparison(self, results: Dict[str, Dict], metric: str = 'f1'):
        """Plot comparison of models."""
        models = list(results.keys())
        metrics_values = [results[m].get(metric, 0) for m in models]
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(models, metrics_values, color='steelblue')
        plt.title(f'Model Comparison: {metric.upper()}')
        plt.ylabel(metric.upper())
        plt.xlabel('Model')
        plt.xticks(rotation=45, ha='right')
        
        # Add value labels on bars
        for bar, val in zip(bars, metrics_values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / f'model_comparison_{metric}.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_fault_injection_results(self, fault_results: Dict[str, Dict]):
        """Plot fault injection robustness results."""
        fault_levels = sorted(fault_results.keys())
        models = list(fault_results[fault_levels[0]].keys())
        
        metrics = ['precision', 'recall', 'f1']
        
        fig, axes = plt.subplots(1, len(metrics), figsize=(15, 5))
        
        for idx, metric in enumerate(metrics):
            ax = axes[idx]
            
            for model in models:
                values = [fault_results[level][model].get(metric, 0) for level in fault_levels]
                ax.plot(fault_levels, values, marker='o', label=model)
            
            ax.set_title(f'{metric.upper()} vs Fault Level')
            ax.set_xlabel('Fault Level (%)')
            ax.set_ylabel(metric.upper())
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'fault_injection_results.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_feature_importance(self, feature_names: List[str], importances: np.ndarray,
                                top_n: int = 20, title: str = "Feature Importance"):
        """Plot feature importance."""
        # Sort by importance
        indices = np.argsort(importances)[::-1][:top_n]
        
        top_features = [feature_names[i] for i in indices]
        top_importances = importances[indices]
        
        plt.figure(figsize=(10, 8))
        plt.barh(range(len(top_features)), top_importances, color='steelblue')
        plt.yticks(range(len(top_features)), top_features)
        plt.xlabel('Importance')
        plt.title(title)
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(self.output_dir / f'feature_importance_{title.lower().replace(" ", "_")}.png',
                   dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_attack_type_performance(self, per_class_metrics: Dict):
        """Plot performance per attack type."""
        attack_types = list(per_class_metrics.keys())
        metrics = ['precision', 'recall', 'f1']
        
        x = np.arange(len(attack_types))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for idx, metric in enumerate(metrics):
            values = [per_class_metrics[at].get(metric, 0) for at in attack_types]
            ax.bar(x + idx * width, values, width, label=metric.upper())
        
        ax.set_xlabel('Attack Type')
        ax.set_ylabel('Score')
        ax.set_title('Performance per Attack Type')
        ax.set_xticks(x + width)
        ax.set_xticklabels(attack_types, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'attack_type_performance.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_summary_dashboard(self, results: Dict):
        """Create a comprehensive summary dashboard."""
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Model comparison (F1)
        ax1 = fig.add_subplot(gs[0, 0])
        models = list(results.get('model_metrics', {}).keys())
        f1_scores = [results['model_metrics'][m].get('f1', 0) for m in models]
        ax1.bar(models, f1_scores, color='steelblue')
        ax1.set_title('Model F1 Scores')
        ax1.set_ylabel('F1 Score')
        ax1.tick_params(axis='x', rotation=45)
        
        # Precision-Recall comparison
        ax2 = fig.add_subplot(gs[0, 1])
        precision = [results['model_metrics'][m].get('precision', 0) for m in models]
        recall = [results['model_metrics'][m].get('recall', 0) for m in models]
        ax2.scatter(recall, precision, s=100, alpha=0.6)
        for i, m in enumerate(models):
            ax2.annotate(m, (recall[i], precision[i]))
        ax2.set_xlabel('Recall')
        ax2.set_ylabel('Precision')
        ax2.set_title('Precision vs Recall')
        ax2.grid(True, alpha=0.3)
        
        # Fault injection robustness
        if 'fault_injection' in results:
            ax3 = fig.add_subplot(gs[0, 2])
            fault_levels = sorted(results['fault_injection'].keys())
            model_f1 = {}
            for model in models:
                model_f1[model] = [results['fault_injection'][level][model].get('f1', 0) 
                                  for level in fault_levels]
            for model in models:
                ax3.plot(fault_levels, model_f1[model], marker='o', label=model)
            ax3.set_xlabel('Fault Level (%)')
            ax3.set_ylabel('F1 Score')
            ax3.set_title('Fault Injection Robustness')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # Feature importance (if available)
        if 'feature_importance' in results:
            ax4 = fig.add_subplot(gs[1, :])
            top_features = results['feature_importance']['features'][:15]
            top_importances = results['feature_importance']['importances'][:15]
            ax4.barh(range(len(top_features)), top_importances, color='steelblue')
            ax4.set_yticks(range(len(top_features)))
            ax4.set_yticklabels(top_features)
            ax4.set_xlabel('Importance')
            ax4.set_title('Top 15 Feature Importances')
            ax4.invert_yaxis()
        
        plt.suptitle('IDS Analysis Summary Dashboard', fontsize=16, y=0.995)
        plt.savefig(self.output_dir / 'summary_dashboard.png', dpi=300, bbox_inches='tight')
        plt.close()

