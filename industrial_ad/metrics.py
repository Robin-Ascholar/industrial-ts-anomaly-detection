import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def detection_metrics(y, score, threshold):
    y, score = np.asarray(y), np.asarray(score)
    if y.shape != score.shape or not np.isfinite(score).all():
        raise ValueError('Invalid scores')
    pred = score > threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return dict(accuracy=float(accuracy_score(y, pred)),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred, zero_division=0)),
                f1=float(f1_score(y, pred, zero_division=0)),
                fpr=float(fp/(tn+fp)) if tn+fp else None,
                roc_auc=float(roc_auc_score(y, score)) if both else None,
                average_precision=float(average_precision_score(y, score)) if both else None,
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), n=len(y), threshold=float(threshold))


def normal_threshold(scores, quantile=0.99):
    scores = np.asarray(scores)
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError('Invalid calibration scores')
    return float(np.quantile(scores, quantile, method='higher'))
