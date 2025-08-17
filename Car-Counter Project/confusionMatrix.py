import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

# Given values
TP = 56  # True Positives
FP = 15  # False Positives
FN = 0   # False Negatives
TN = 0   # True Negatives (not provided, assuming 0)

# Confusion matrix format
cm = np.array([[TP, FN], [FP, TN]])

# Class labels
labels = ["Actual Positive", "Actual Negative"]

# Plot confusion matrix
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()