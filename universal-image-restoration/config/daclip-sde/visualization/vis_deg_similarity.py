import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]

# Define the matrix as a nested list
data = [
    [1.0000, 0.2165, 0.1772, 0.2263, 0.1259],
    [0.2165, 1.0000, 0.3194, 0.1654, 0.1165],
    [0.1772, 0.3194, 1.0000, 0.1025, 0.1355],
    [0.2263, 0.1654, 0.1025, 1.0000, 0.0028],
    [0.1259, 0.1165, 0.1355, 0.0028, 1.0000]
]
labels = ["motion-blurry", "hazy", "low-light", "noisy", "rainy"]

matrix = np.array(data)

plt.figure(figsize=(10, 8))
ax = sns.heatmap(
    matrix, 
    annot=True, 
    cmap='RdBu_r',       # [RdBu_r, viridis, coolwarm]
    fmt=".4f",
    xticklabels=labels,  # Sets X-axis names
    yticklabels=labels   # Sets Y-axis names
)

ax.xaxis.tick_top() # Moves the ticks/labels to the top
ax.xaxis.set_label_position('top') # Moves the 'X-axis title' to the top if you add one

# Save and display
plt.savefig('heatmap.png', bbox_inches='tight')