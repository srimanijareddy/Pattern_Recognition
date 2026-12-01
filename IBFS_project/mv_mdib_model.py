import torch
import torch.nn as nn
import torch.nn.functional as F


def renyi_entropy_matrix(x, alpha=1.01, sigma=None, k=10, eps=1e-12):
    """Matrix-based Renyi entropy of a minibatch representation."""
    x = x.float()
    n = x.shape[0]
    if n < 2:
        return x.new_tensor(0.0)

    with torch.no_grad():
        distances = torch.cdist(x.detach(), x.detach(), p=2)
        distances.fill_diagonal_(float("inf"))
        kk = min(k, n - 1)
        knn = distances.topk(kk, largest=False).values
        estimated_sigma = knn.mean().clamp_min(1e-6)
    if sigma is None:
        sigma = estimated_sigma

    sq = torch.cdist(x, x, p=2).pow(2)
    gram = torch.exp(-sq / (2.0 * sigma.pow(2)))
    gram = (gram + gram.T) / 2
    gram = gram / torch.trace(gram).clamp_min(eps)
    eigenvalues = torch.linalg.eigvalsh(gram).clamp_min(eps)
    return torch.log2(eigenvalues.pow(alpha).sum()) / (1.0 - alpha)


class ViewEncoder(nn.Module):
    """Independent trainable feature mask and feature extractor for one view."""
    def __init__(self, input_dim, hidden_dim=32, output_dim=16):
        super().__init__()
        self.mask_logits = nn.Parameter(torch.zeros(input_dim))
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU()
        )

    def forward(self, x, temperature=0.2):
        keep_prob = torch.sigmoid(self.mask_logits)
        if self.training:
            u = torch.rand_like(keep_prob).clamp_(1e-6, 1 - 1e-6)
            logistic_noise = torch.log(u) - torch.log1p(-u)
            mask = torch.sigmoid((self.mask_logits + logistic_noise) / temperature)
        else:
            mask = keep_prob
        # Eq. (7)-style rescaling using the sum of keep probabilities.
        scale = x.shape[1] / keep_prob.sum().clamp_min(1e-6)
        masked_x = x * mask * scale
        return self.encoder(masked_x), keep_prob


class MvMDIB(nn.Module):
    """Multi-view MDIB: independent view encoders, weighted fusion, shared classifier."""
    def __init__(self, view_dims, num_classes, hidden_dim=32, latent_dim=16):
        super().__init__()
        self.views = nn.ModuleList([
            ViewEncoder(d, hidden_dim, latent_dim) for d in view_dims
        ])
        self.view_weight_logits = nn.Parameter(torch.zeros(len(view_dims)))
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, num_classes)
        )

    def forward(self, views):
        representations, keep_probs = [], []
        for encoder, x in zip(self.views, views):
            z, q = encoder(x)
            representations.append(z)
            keep_probs.append(q)
        weights = torch.softmax(self.view_weight_logits, dim=0)
        fused = sum(w * z for w, z in zip(weights, representations))
        logits = self.classifier(fused)
        return logits, keep_probs, weights, representations


def train_mv_mdib(
    X_train,
    y_train,
    X_test,
    feature_names,
    random_state: int = 42,
) -> dict:
    """Dashboard integration entry point delegating to train_mv_mdib.train_mv_mdib."""
    from train_mv_mdib import train_mv_mdib as _train_mv_mdib

    return _train_mv_mdib(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        feature_names=feature_names,
        random_state=random_state,
    )
