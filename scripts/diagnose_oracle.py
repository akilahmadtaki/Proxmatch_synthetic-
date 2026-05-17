"""Diagnose oracle posterior distribution shape."""
from pathlib import Path
import numpy as np

oracle_q = np.load("outputs/oracle/oracle_q.npy")
max_probs = oracle_q.max(axis=1)
entropies = -(oracle_q * np.log(np.clip(oracle_q, 1e-12, 1))).sum(axis=1)
n = len(max_probs)

print(f"Total samples: {n}\n")

print("=== Percentiles ===")
print(f"{'pct':>6} | {'max_prob':>10} | {'entropy':>10}")
print("-" * 34)
for p in [1, 5, 10, 25, 50, 75, 90, 95, 99]:
    print(f"{p:>5}% | {np.percentile(max_probs, p):>10.4f} | {np.percentile(entropies, p):>10.4f}")

print("\n=== Max-prob buckets ===")
buckets = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8),
           (0.8, 0.9), (0.9, 0.95), (0.95, 0.99), (0.99, 1.01)]
for lo, hi in buckets:
    cnt = ((max_probs >= lo) & (max_probs < hi)).sum()
    pct = 100 * cnt / n
    bar = "#" * int(pct * 0.8)

    print(f"  [{lo:.2f}, {hi:.2f}): {cnt:>6} ({pct:5.1f}%) {bar}")


frac_degenerate = (max_probs > 0.99).mean() * 100
frac_useful = ((max_probs > 0.3) & (max_probs < 0.9)).mean() * 100
print(f"\nEffectively one-hot (max_prob > 0.99):       {frac_degenerate:.1f}%")
print(f"In useful calibration range (0.3-0.9):        {frac_useful:.1f}%")
print(f"Below useful range (max_prob < 0.3):          {(max_probs < 0.3).mean()*100:.1f}%")

