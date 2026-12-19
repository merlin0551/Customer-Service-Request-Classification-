import pandas as pd
import numpy as np
import torch

from sklearn.utils.class_weight import compute_class_weight


# ============================================================
# CONFIGURATION
# ============================================================

TRAIN_PATH = "../data/train.csv"


print("=" * 60)
print("CALCULATING CLASS WEIGHTS")
print("=" * 60)


# ============================================================
# LOAD TRAINING DATA
# ============================================================

train_df = pd.read_csv(TRAIN_PATH)

labels = train_df["label"].values

classes = np.array(
    sorted(train_df["label"].unique())
)


print("\nNumber of classes:")
print(len(classes))


# ============================================================
# CALCULATE BALANCED WEIGHTS
# ============================================================

balanced_weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=labels
)


# ============================================================
# SMOOTH CLASS WEIGHTS
# ============================================================

# Square-root transformation reduces the effect
# of extremely large weights.

class_weights = np.sqrt(
    balanced_weights
)


# ============================================================
# CREATE WEIGHT TENSOR
# ============================================================

class_weights_tensor = torch.tensor(
    class_weights,
    dtype=torch.float32
)


# ============================================================
# DISPLAY WEIGHTS
# ============================================================

print("\nSmoothed class weights:")

for class_id, weight in zip(
    classes,
    class_weights
):

    print(
        f"Class {class_id:2d}: "
        f"{weight:.4f}"
    )


print("\nWeight tensor:")

print(class_weights_tensor)


print("\nMinimum weight:")
print(class_weights_tensor.min().item())


print("\nMaximum weight:")
print(class_weights_tensor.max().item())


print("\nClass weights tensor shape:")
print(class_weights_tensor.shape)


print("\n" + "=" * 60)
print("CLASS WEIGHTS CALCULATION COMPLETE")
print("=" * 60)