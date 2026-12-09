import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Define Data using Lists/Numpy
reg_models = ["InstructIR", "PromptIR", "DA-RCOT", "DFPIR"]
reg_psnr = [29.55, 29.72, 30.40, 30.64]
reg_ssim = [0.907, 0.901, 0.904, 0.912]
reg_type = ["Regression-based"] * len(reg_models)

diff_models = ["Ours", "DA-CLIP", "DiffRes"]
diff_psnr = [30.58, 29.07, 29.80]
diff_ssim = [0.916, 0.896, 0.911]
diff_type = ["Diffusion-based"] * len(diff_models)

# 2. Use Numpy to concatenate data into flat arrays
all_models = np.concatenate([reg_models, diff_models])
all_psnr = np.concatenate([reg_psnr, diff_psnr])
all_ssim = np.concatenate([reg_ssim, diff_ssim])
all_types = np.concatenate([reg_type, diff_type])

# 3. Set Plotting Style
sns.set_theme(style="whitegrid")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.figure(figsize=(11, 8))

# 4. Create Scatter Plot (Removed 'size' and 'sizes')
scatter = sns.scatterplot(
    x=all_ssim, 
    y=all_psnr, 
    hue=all_types, 
    style=all_types,
    s=200, # Fixed size for all points
    alpha=0.8,
    palette={"Regression-based": "#1f77b4", "Diffusion-based": "#ff7f0e"},
    markers={"Regression-based": "o", "Diffusion-based": "s"},
)

# 5. Annotate Models (Removed Parameter text block)
for i in range(len(all_models)):
    model_name = all_models[i]
    is_ours = "Ours" in model_name
    
    # Model Name Label
    plt.text(
        x=all_ssim[i], 
        y=all_psnr[i] + 0.05, # Adjusted offset slightly for cleaner look
        s=model_name, 
        fontsize=11,
        ha='center',
        fontweight='bold' if is_ours else 'normal',
        color='darkred' if is_ours else 'black'
    )

# 6. Labels and Axes
plt.xlabel("SSIM", fontsize=13, fontweight='bold')
plt.ylabel("PSNR (dB)", fontsize=13, fontweight='bold')
plt.title("Comparison: Regression vs. Diffusion-based", fontsize=15, pad=15)

# Axis Configuration
plt.xlim(0.895, 0.92) 
plt.ylim(29.0, 31.0)
plt.yticks([29, 29.5, 30, 30.5, 31])

# Legend Positioning
plt.legend(title="Method Category", bbox_to_anchor=(1.02, 1), loc='upper left')

plt.tight_layout()
plt.savefig("diff_reg_psnr_ssim_comparison.png", dpi=300)
# plt.show()