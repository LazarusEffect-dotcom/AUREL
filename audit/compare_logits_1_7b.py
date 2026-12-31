import numpy as np
from pathlib import Path

AUREL = Path("audit/aurel_full_logits_1_7b.npz")
HF = Path("audit/hf_full_logits_1_7b.npz")

a = np.load(AUREL)
h = np.load(HF)

x = a["logits"].astype(np.float64)
y = h["logits"].astype(np.float64)

ids_a = a["input_token_ids"]
ids_h = h["input_token_ids"]

print("=" * 68)
print("AUREL vs HUGGING FACE — SMOLLM2-1.7B LOGIT COMPARISON")
print("=" * 68)

if not np.array_equal(ids_a, ids_h):
    raise RuntimeError("Input token IDs do not match!")

if x.shape != y.shape:
    raise RuntimeError(f"Logit shape mismatch: {x.shape} vs {y.shape}")

if not np.isfinite(x).all() or not np.isfinite(y).all():
    raise RuntimeError("Non-finite logits detected!")

print("\nInput IDs identical:", True)
print("Logit shapes:", x.shape, y.shape)
print("Vocabulary size:", x.size)

# Numerical error
diff = x - y
abs_diff = np.abs(diff)

max_error = np.max(abs_diff)
mean_error = np.mean(abs_diff)
rmse = np.sqrt(np.mean(diff ** 2))

# Cosine similarity
cosine = np.dot(x, y) / (
    np.linalg.norm(x) * np.linalg.norm(y)
)

# Prediction rankings
top10_a = np.argsort(x)[-10:][::-1]
top10_h = np.argsort(y)[-10:][::-1]

top1_match = int(top10_a[0] == top10_h[0])
top10_overlap = len(set(top10_a) & set(top10_h))

# Full-vocabulary argmax agreement
argmax_match = int(np.argmax(x) == np.argmax(y))

# Pearson correlation
correlation = np.corrcoef(x, y)[0, 1]

print("\nNUMERICAL COMPARISON")
print("-" * 68)
print(f"Maximum absolute error : {max_error:.10f}")
print(f"Mean absolute error    : {mean_error:.10f}")
print(f"RMSE                  : {rmse:.10f}")
print(f"Cosine similarity     : {cosine:.12f}")
print(f"Pearson correlation   : {correlation:.12f}")

print("\nPREDICTION AGREEMENT")
print("-" * 68)
print("Top-1 agreement       :", bool(top1_match))
print("Full argmax agreement :", bool(argmax_match))
print(f"Top-10 overlap        : {top10_overlap}/10")

print("\nTOP-10 SIDE-BY-SIDE")
print("-" * 68)

for rank, (ia, ih) in enumerate(zip(top10_a, top10_h), start=1):
    print(
        f"{rank:2}. "
        f"AUREL ID={ia:6} logit={x[ia]:12.6f} | "
        f"HF ID={ih:6} logit={y[ih]:12.6f}"
    )

print("\nERROR DISTRIBUTION")
print("-" * 68)
for percentile in [50, 90, 95, 99, 99.9]:
    print(
        f"P{percentile:<5}: "
        f"{np.percentile(abs_diff, percentile):.10f}"
    )

print("\n" + "=" * 68)
print("COMPARISON COMPLETED")
print("=" * 68)
