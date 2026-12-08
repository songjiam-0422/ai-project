"""
Model evaluation utilities.
Computes metrics and generates reports.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score, recall_score, f1_score, accuracy_score,
    confusion_matrix, roc_auc_score, average_precision_score,
    classification_report
)
from typing import Dict, Tuple, Optional


class IDSEvaluator:
    """Evaluates IDS models and generates metrics."""
    
    def __init__(self):
        self.results = {}
    
    def evaluate_binary(self, y_true: np.ndarray, y_pred: np.ndarray, 
                       y_proba: Optional[np.ndarray] = None) -> Dict:
        y_true = np.asarray(y_true).astype(int)
        y_pred = np.asarray(y_pred).astype(int)
        
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        
        if cm.shape != (2, 2):
            full_cm = np.zeros((2, 2), dtype=int)
            for i, true_label in enumerate([0, 1]):
                for j, pred_label in enumerate([0, 1]):
                    true_mask = (y_true == true_label)
                    pred_mask = (y_pred == pred_label)
                    full_cm[i, j] = np.sum(true_mask & pred_mask)
            cm = full_cm
        
        tn, fp, fn, tp = cm.ravel()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        
        metrics = {
            'accuracy': float(accuracy_score(y_true, y_pred)),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'confusion_matrix': cm.tolist(),
            'false_positive_rate': float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0,
            'false_negative_rate': float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
        }
        
        if y_proba is not None:
            try:
                if y_proba.ndim > 1:
                    y_proba = y_proba[:, 1] if y_proba.shape[1] > 1 else y_proba.flatten()
                
                unique_true = np.unique(y_true)
                unique_proba = np.unique(y_proba)
                if len(unique_true) > 1 and len(unique_proba) > 1:
                    roc_auc = roc_auc_score(y_true, y_proba)
                    pr_auc = average_precision_score(y_true, y_proba)
                    metrics['roc_auc'] = float(roc_auc) if not np.isnan(roc_auc) else None
                    metrics['pr_auc'] = float(pr_auc) if not np.isnan(pr_auc) else None
                else:
                    metrics['roc_auc'] = None
                    metrics['pr_auc'] = None
            except Exception:
                metrics['roc_auc'] = None
                metrics['pr_auc'] = None
        else:
            metrics['roc_auc'] = None
            metrics['pr_auc'] = None
        
        return metrics
    
    def evaluate_multiclass(self, y_true: np.ndarray, y_pred: np.ndarray,
                           y_proba: Optional[np.ndarray] = None,
                           labels: Optional[list] = None) -> Dict:
        """
        Evaluate multiclass classification performance.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (optional)
            labels: List of class labels
            
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'confusion_matrix': confusion_matrix(y_true, y_pred, labels=labels).tolist()
        }
        
        # Per-class metrics
        if labels is None:
            labels = sorted(list(set(y_true) | set(y_pred)))
        
        per_class_metrics = {}
        for label in labels:
            mask_true = (y_true == label)
            mask_pred = (y_pred == label)
            
            if mask_true.sum() > 0:
                precision = precision_score(y_true == label, y_pred == label, zero_division=0)
                recall = recall_score(y_true == label, y_pred == label, zero_division=0)
                f1 = f1_score(y_true == label, y_pred == label, zero_division=0)
                
                per_class_metrics[f'class_{label}'] = {
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'support': int(mask_true.sum())
                }
        
        metrics['per_class'] = per_class_metrics
        
        # ROC-AUC for multiclass
        if y_proba is not None:
            try:
                metrics['roc_auc_macro'] = roc_auc_score(y_true, y_proba, average='macro', multi_class='ovr')
            except:
                pass
        
        return metrics
    
    def generate_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                       labels: Optional[list] = None) -> str:
        """
        Generate classification report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: List of class labels
            
        Returns:
            Classification report string
        """
        return classification_report(y_true, y_pred, labels=labels, zero_division=0)
    
    def compare_models(self, results: Dict[str, Dict]) -> pd.DataFrame:
        """
        Compare multiple models' results.
        
        Args:
            results: Dictionary mapping model names to metric dictionaries
            
        Returns:
            DataFrame comparing models
        """
        rows = []
        for model_name, metrics in results.items():
            row = {'model': model_name}
            row.update(metrics)
            rows.append(row)
        
        return pd.DataFrame(rows)

