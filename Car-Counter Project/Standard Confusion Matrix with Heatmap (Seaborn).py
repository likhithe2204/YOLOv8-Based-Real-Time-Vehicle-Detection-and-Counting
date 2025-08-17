import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# Given values
actual = [1] * 71  # Ground truth (71 actual vehicles)
predicted = [1] * 56 + [0] * 15  # 56 correctly detected, 15 missed (FN)
predicted += [1] * 15  # 15 false positives

# Compute confusion matrix
cm = confusion_matrix(actual + [0] * 15, predicted)

# Plot confusion matrix
plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap="Blues", xticklabels=["Non-Vehicle", "Vehicle"], yticklabels=["Non-Vehicle", "Vehicle"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix Heatmap")
plt.show()