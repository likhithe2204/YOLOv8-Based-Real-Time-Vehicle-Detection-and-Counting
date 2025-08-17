import matplotlib.pyplot as plt

labels = ["Correct Detections", "False Positives", "False Negatives"]
sizes = [56, 15, 0]
colors = ["green", "red", "orange"]

plt.figure(figsize=(6,6))
plt.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=140)
plt.title("Proportion of Detection Outcomes")
plt.show()
