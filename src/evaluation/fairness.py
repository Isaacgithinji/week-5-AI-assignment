"""
Fairness evaluation module
PRODUCTION READY - DO NOT MODIFY
"""
from sklearn.metrics import roc_auc_score
import pandas as pd
import numpy as np


def evaluate_fairness(model, X_test, y_test, df_test, sensitive_attr='race', threshold=0.3):
    """
    Evaluate model fairness across groups
    
    Args:
        model: Trained predictor
        X_test: Test features
        y_test: Test labels
        df_test: Original dataframe with demographic info
        sensitive_attr: Attribute to check fairness for
        threshold: Classification threshold
    
    Returns:
        DataFrame with fairness metrics
    """
    print(f"\n{'='*70}")
    print(f"FAIRNESS EVALUATION: {sensitive_attr.upper()}")
    print(f"{'='*70}\n")
    
    # Get predictions
    y_pred_proba = model.predict_proba(X_test)
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    # Align data
    df_aligned = df_test.iloc[X_test.index].copy()
    df_aligned['y_true'] = y_test.values
    df_aligned['y_pred'] = y_pred
    df_aligned['y_pred_proba'] = y_pred_proba
    
    # Calculate metrics by group
    results = []
    
    for group in df_aligned[sensitive_attr].unique():
        mask = df_aligned[sensitive_attr] == group
        group_data = df_aligned[mask]
        
        if len(group_data) < 10:
            continue
        
        y_true_g = group_data['y_true']
        y_pred_g = group_data['y_pred']
        y_prob_g = group_data['y_pred_proba']
        
        # Confusion matrix
        tp = ((y_true_g == 1) & (y_pred_g == 1)).sum()
        fp = ((y_true_g == 0) & (y_pred_g == 1)).sum()
        tn = ((y_true_g == 0) & (y_pred_g == 0)).sum()
        fn = ((y_true_g == 1) & (y_pred_g == 0)).sum()
        
        # Metrics
        auc = roc_auc_score(y_true_g, y_prob_g)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        results.append({
            'group': group,
            'n_samples': len(group_data),
            'base_rate': f"{y_true_g.mean():.1%}",
            'auc': f"{auc:.3f}",
            'recall': f"{recall:.3f}",
            'precision': f"{precision:.3f}",
            'fpr': f"{fpr:.3f}"
        })
    
    fairness_df = pd.DataFrame(results)
    print(fairness_df.to_string(index=False))
    
    # Disparity analysis
    if len(results) > 1:
        print(f"\n{'='*70}")
        print("DISPARITY ANALYSIS")
        print(f"{'='*70}")
        
        auc_vals = [float(r['auc']) for r in results]
        recall_vals = [float(r['recall']) for r in results]
        fpr_vals = [float(r['fpr']) for r in results]
        
        auc_range = max(auc_vals) - min(auc_vals)
        recall_range = max(recall_vals) - min(recall_vals)
        fpr_range = max(fpr_vals) - min(fpr_vals)
        
        print(f"AUC range: {auc_range:.3f}")
        print(f"Recall range: {recall_range:.3f}")
        print(f"FPR range: {fpr_range:.3f}")
        
        # Warnings
        if auc_range > 0.05:
            print("\n⚠️  WARNING: AUC disparity >5%")
        if recall_range > 0.10:
            print("⚠️  WARNING: Recall disparity >10%")
        if fpr_range > 0.10:
            print("⚠️  WARNING: FPR disparity >10%")
        
        if auc_range <= 0.05 and recall_range <= 0.10 and fpr_range <= 0.10:
            print("\n✅ Fairness metrics acceptable")
    
    print(f"{'='*70}\n")
    return fairness_df