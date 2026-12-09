import matplotlib.pyplot as plt
import numpy as np

# Data
tasks = ["Dehazing", "Deraining", "Denoising", "Deblurring", "Low-light Enh.", "Average"]
wo_emb = [29.34, 36.12, 29.06, 29.18, 23.36, 29.41]
one_d_emb = [34.25, 36.53, 29.01, 29.21, 27.00, 31.20]
two_d_emb = [41.67, 55.63, 34.43, 42.34, 32.43, 41.30]

num_vars = len(tasks)
angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()

# Close the loop
angles += angles[:1]
wo_emb += wo_emb[:1]
one_d_emb += one_d_emb[:1]
two_d_emb += two_d_emb[:1]

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

# Fix the grid to be hexagonal
# 1. Hide the default circular grid
ax.grid(False)

# 2. Draw manual hexagonal grid lines (the "rings")
grid_values = [10, 20, 30, 40, 50, 60]
for g in grid_values:
    ax.plot(angles, [g] * len(angles), color='grey', linewidth=0.5, linestyle='--')

# 3. Draw the spokes (axes)
for angle in angles[:-1]:
    ax.plot([angle, angle], [0, 60], color='grey', linewidth=0.5)

# Add task labels
plt.xticks(angles[:-1], tasks, color='black', size=11)

# Add y-axis labels (PSNR values)
for g in grid_values:
    ax.text(0, g, str(g), color="grey", size=8, ha='center', va='center', bbox=dict(facecolor='white', edgecolor='none', alpha=0.7))

plt.ylim(0, 65)

# Plot data
ax.plot(angles, wo_emb, linewidth=2, linestyle='solid', label='w/o emb', color='#1f77b4')
ax.fill(angles, wo_emb, color='#1f77b4', alpha=0.15)

ax.plot(angles, one_d_emb, linewidth=2, linestyle='solid', label='1D emb', color='#ff7f0e')
ax.fill(angles, one_d_emb, color='#ff7f0e', alpha=0.15)

ax.plot(angles, two_d_emb, linewidth=2, linestyle='solid', label='2D emb', color='#2ca02c')
ax.fill(angles, two_d_emb, color='#2ca02c', alpha=0.15)

# Make the outer spine hexagonal
# Note: Matplotlib's polar axes spine is a circle. To make it a polygon, 
# we can hide the spine and let our manual grid act as the boundary.
ax.spines['polar'].set_visible(False)
ax.set_yticklabels([]) # Hides the default circular labels
# plt.title('PSNR Comparison (Hexagonal Radar Chart)', size=15, pad=30)
plt.legend(loc='lower right', bbox_to_anchor=(1.2, 0.0))

plt.tight_layout()
plt.savefig('psnr_radar_chart.png', dpi=300)
print("Hexagonal radar chart saved as hex_radar_chart.png")