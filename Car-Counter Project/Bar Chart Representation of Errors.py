import matplotlib.pyplot as plt

categories = ["Correct Detections", "False Positives", "False Negatives"]
values = [56, 15, 0]  # Adjust based on your data

plt.figure(figsize=(8,5))
plt.bar(categories, values, color=["green", "red", "orange"])
plt.xlabel("Detection Type")
plt.ylabel("Count")
plt.title("Detection Performance Metrics")
plt.show()