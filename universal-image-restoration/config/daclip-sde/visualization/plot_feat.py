import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def plot_features(all_deg_feats, deg_labels=None, max_samples=5000, target_stage="enc_0", save_path="img.png"):
    """
    all_deg_feats: dict
        { key : [torch.Tensor, torch.Tensor, ...] }

    deg_labels: dict or None
        { key : "degradation_name" }
        If None, key itself is used as label.

    max_samples: int
        Subsample to avoid huge PCA
    """

    def pool_feat(feat):
        # Convert feature to (N, D)
        if feat.dim() == 4:        # (B, C, H, W)
            feat = feat.mean(dim=[2, 3])
        elif feat.dim() == 3:      # (B, T, D)
            feat = feat.mean(dim=1)
        elif feat.dim() == 2:      # (B, D)
            pass
        else:
            raise ValueError(f"Unsupported feature shape: {feat.shape}")
        return feat

    X = []
    y = []

    for key, stages_dict in all_deg_feats.items():
        label = deg_labels[key] if deg_labels is not None else key
        if isinstance(stages_dict, dict):
            feat_list = stages_dict[target_stage]
        else:
            feat_list = stages_dict
        for feat in feat_list:
            feat = feat.detach().cpu()
            feat = pool_feat(feat)         # (B, D)

            X.append(feat.float().numpy())
            y.extend([label] * feat.shape[0])

    X = np.concatenate(X, axis=0)
    y = np.array(y)

    # Subsample if too large
    if len(X) > max_samples:
        idx = np.random.choice(len(X), max_samples, replace=False)
        X = X[idx]
        y = y[idx]

    # PCA
    # X = StandardScaler().fit_transform(X)
    X = PCA(n_components=2).fit_transform(X)
    # X = TSNE(
    #     n_components=2,
    #     perplexity=30,        # typically 5-50
    #     learning_rate=200,    # auto also works
    #     n_iter=1000,
    #     init="pca",           # more stable than random
    #     random_state=0
    # ).fit_transform(X)
    # X_reduced = PCA(n_components=50).fit_transform(X)
    # X = TSNE(n_components=2, perplexity=30, learning_rate=200, n_iter=1000, init="pca", random_state=0).fit_transform(X)

    # Plot
    # labels = np.unique(y)
    labels = list(dict.fromkeys(y))
    label2id = {l: i for i, l in enumerate(labels)}
    color_map = {
        labels[0]: "#1f77b4",
        labels[1]: "#ff7f0e",
        labels[2]: "#2ca02c",
        labels[3]: "#d62728",
        labels[4]: "#9467bd",
    }
    colors = [color_map[l] for l in y]

    plt.figure(figsize=(7, 6))
    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=colors,
        # cmap="tab10",
        s=50,
        alpha=1.0,
        edgecolors='white',
        linewidths=1.0
    )

    plt.xticks([])
    plt.yticks([])
    ax = plt.gca()

    for spine in ax.spines.values():
        spine.set_edgecolor('black')
        spine.set_linewidth(1.5)  # increase line width (default ~0.8)

    # plt.legend(handles=handles, title="Degradation")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
