# evaluation.py
import numpy as np

def precision_at_k(recommended_idx_list, actual_idx_set, k):
    topk = recommended_idx_list[:k]
    if not topk:
        return 0.0
    hit = sum(1 for i in topk if i in actual_idx_set)
    return hit / k

def recall_at_k(recommended_idx_list, actual_idx_set, k):
    topk = recommended_idx_list[:k]
    if not actual_idx_set:
        return 0.0
    hit = sum(1 for i in topk if i in actual_idx_set)
    return hit / len(actual_idx_set)

def f1_at_k(recommended_idx_list, actual_idx_set, k):
    p = precision_at_k(recommended_idx_list, actual_idx_set, k)
    r = recall_at_k(recommended_idx_list, actual_idx_set, k)
    if p + r == 0:
        return 0.0
    return 2*p*r/(p+r)
