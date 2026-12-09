import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]

# 1. Define data
data = {
    "Model": ["Ours (Res.)", "IDR", "Restormer", "PromptIR", "DA-RCOT", "RCOT", "DFPIR"],
    "Params (M)": [21, 15, 26, 36, 50, 14, 94],
    "PSNR": [30.61, 28.33, 27.60, 29.15, 30.40, 29.81, 30.64],
    "SSIM": [0.921, 0.901, 0.881, 0.901, 0.904, 0.911, 0.912],
    "LPIPS": [0.073, 0.095, 0.098, 0.078, 0.064, 0.078, 0.060]
}

df = pd.DataFrame(data)

# 2. Set plot style
sns.set_theme(style="whitegrid")
plt.figure(figsize=(10, 8))

# 3. Create scatter plot (x = SSIM)
scatter = sns.scatterplot(
    data=df, 
    x="SSIM", 
    y="PSNR", 
    size="Params (M)", 
    hue="Model", 
    sizes=(800, 12000), 
    alpha=0.6,
    palette="viridis",
    legend=False 
)

# 4. Add labels
for i in range(df.shape[0]):
    # A. Model name (x-axis = SSIM)
    plt.text(
        x=df["SSIM"][i], 
        y=df["PSNR"][i] + 0.25, 
        s=df["Model"][i], 
        fontsize=14,
        ha='center',
        fontweight='bold' if "Ours" in df["Model"][i] else 'normal'
    )
    
    # B. Parameter count (x-axis = SSIM)
    plt.text(
        x=df["SSIM"][i], 
        y=df["PSNR"][i], 
        s=f'{df["Params (M)"][i]}M', 
        fontsize=10,
        ha='center',
        va='center',
        fontweight='bold',
        color='black' 
    )

# 5. Customize chart labels
plt.xlabel("SSIM", fontsize=14)
plt.ylabel("PSNR", fontsize=14)

# 6. Set axis range and ticks
# SSIM is roughly 0.88-0.92, so set 0.87-0.93
plt.xlim(0.87, 0.93) 
plt.ylim(27.0, 31.5)
plt.yticks([27, 28, 29, 30, 31])

# 7. Save and display
plt.tight_layout()
plt.savefig("psnr_ssim_param.png", dpi=300, transparent=False)
plt.show()