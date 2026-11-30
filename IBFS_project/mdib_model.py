"""
Single-view Masked Deterministic Information Bottleneck (MDIB) model.

Reference:
    Q. Zhang, M. Lu, S. Yu, J. Xin, B. Chen,
    "An information bottleneck approach for feature selection,"
    Pattern Recognition 164 (2025) 111564.

Implements Section 4 (MDIB architecture, Concrete relaxation, Eq. 7-10)
and Section 4.4 (matrix-based Renyi's alpha-order entropy H(Z), Eq. 13).
"""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureSelector(nn.Module):
    """Trainable feature-wise Bernoulli mask with Concrete relaxation (Section 4.2).

    Following Eq. (7) and Fig. 1 of the paper, each feature x_i has a learnable
    dropout probability p_i in (0, 1). The keep probability is q_i = 1 - p_i:
        x_tilde_i = c * Bernoulli(1 - p_i) * x_i
        c = d / (d - sum_i p_i)

    During training, Bernoulli(1 - p_i) is approximated via the Concrete
    relaxation (Eq. 8) so gradients flow back to p_i.
    """

    def __init__(
        self,
        num_features: int,
        temperature: float = 0.2,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.temperature = temperature
        self.eps = eps

        # Algorithm 1, line 3: initialize p ~ U(0, 1).
        # Parameterize via unconstrained logits so sigmoid(logits) stays in (0, 1).
        init_p = torch.empty(num_features).uniform_(0.05, 0.95)
        init_logits = torch.log(init_p / (1.0 - init_p))
        self.mask_logits = nn.Parameter(init_logits)

    def get_dropout_probs(self) -> torch.Tensor:
        """Return dropout probabilities p = [p_1, ..., p_d] in (0, 1)."""
        return torch.sigmoid(self.mask_logits)

    def get_keep_probs(self) -> torch.Tensor:
        """Return feature keep probabilities 1 - p_i in (0, 1)."""
        return 1.0 - self.get_dropout_probs()

    def forward(
        self,
        x: torch.Tensor,
        hard_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply feature selection mask to input batch x of shape (B, d).

        Args:
            x: Input tensor of shape (batch_size, num_features).
            hard_mask: Optional binary tensor of shape (num_features,) used at
                evaluation time to test a fixed subset of selected features.

        Returns:
            x_tilde: Masked and rescaled features of shape (batch_size, num_features).
            keep_probs: Current keep probabilities (1 - p) of shape (num_features,).
        """
        dropout_probs = self.get_dropout_probs()
        keep_probs = 1.0 - dropout_probs
        d = float(self.num_features)

        if hard_mask is not None:
            mask = hard_mask.to(device=x.device, dtype=x.dtype)
            active_count = torch.clamp(mask.sum(), min=1.0)
            scale = d / active_count
            return scale * mask * x, keep_probs

        # Eq. (7): c = d / (d - sum_i p_i) preserves relative feature scales.
        scale = d / torch.clamp(d - dropout_probs.sum(), min=self.eps)

        if self.training:
            # Eq. (8): Concrete relaxation of Bernoulli(q), where q = 1 - p.
            q = torch.clamp(keep_probs, min=self.eps, max=1.0 - self.eps)
            u = torch.empty_like(x).uniform_(self.eps, 1.0 - self.eps)

            log_odds_q = torch.log(q) - torch.log(1.0 - q)
            log_odds_u = torch.log(u) - torch.log(1.0 - u)
            concrete_mask = torch.sigmoid((log_odds_q + log_odds_u) / self.temperature)
            x_tilde = scale * concrete_mask * x
        else:
            # Deterministic masking at inference using learned keep probabilities.
            x_tilde = scale * keep_probs * x

        return x_tilde, keep_probs


class FeatureExtractor(nn.Module):
    """Three-layer MLP feature extractor f_theta (Section 5.1.2).

    Architecture follows the paper's a-b-c-d specification with ReLU activations:
        a = input_dim
        b = round(5.5 * a)
        c = round(4.2 * a)
        d_out = round(2.6 * a)
    """

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        h1 = max(1, round(5.5 * input_dim))
        h2 = max(1, round(4.2 * input_dim))
        out_dim = max(1, round(2.6 * input_dim))
        self.output_dim = out_dim

        self.net = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, out_dim),
            nn.ReLU(),
        )

    def forward(self, x_tilde: torch.Tensor) -> torch.Tensor:
        """Map masked input features X_tilde to latent representation Z."""
        return self.net(x_tilde)


class Classifier(nn.Module):
    """Linear classification head g_psi mapping Z to class logits Y_hat."""

    def __init__(self, latent_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(latent_dim, num_classes)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Predict unnormalized class logits from latent representation Z."""
        return self.fc(z)


class MDIB(nn.Module):
    """Single-view Masked Deterministic Information Bottleneck (Fig. 1).

    Combines:
        1. FeatureSelector M: learns feature-wise dropout probabilities p.
        2. FeatureExtractor f_theta: 3-layer ReLU MLP extracting Z = f_theta(X_tilde).
        3. Classifier g_psi: predicts Y_hat = g_psi(Z).
    """

    def __init__(
        self,
        num_features: int,
        num_classes: int,
        temperature: float = 0.2,
    ) -> None:
        super().__init__()
        self.feature_selector = FeatureSelector(
            num_features=num_features,
            temperature=temperature,
        )
        self.feature_extractor = FeatureExtractor(input_dim=num_features)
        self.classifier = Classifier(
            latent_dim=self.feature_extractor.output_dim,
            num_classes=num_classes,
        )

    def forward(
        self,
        x: torch.Tensor,
        hard_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run full MDIB forward pass.

        Returns:
            logits: Class logits of shape (batch_size, num_classes).
            z: Latent representation of shape (batch_size, latent_dim).
            keep_probs: Feature keep probabilities (1 - p) of shape (num_features,).
        """
        x_tilde, keep_probs = self.feature_selector(x, hard_mask=hard_mask)
        z = self.feature_extractor(x_tilde)
        logits = self.classifier(z)
        return logits, z, keep_probs

    @torch.no_grad()
    def get_dropout_probabilities(self) -> torch.Tensor:
        """Return detached dropout probabilities p_i."""
        return self.feature_selector.get_dropout_probs().detach()

    @torch.no_grad()
    def get_keep_probabilities(self) -> torch.Tensor:
        """Return detached keep probabilities 1 - p_i."""
        return self.feature_selector.get_keep_probs().detach()

    @torch.no_grad()
    def get_selected_mask(self, threshold: float = 0.5) -> torch.Tensor:
        """Return binary selection mask (1 = selected) where keep_prob > threshold."""
        return (self.get_keep_probabilities() > threshold).float()


def matrix_renyi_entropy(
    z: torch.Tensor,
    alpha: float = 1.01,
    k: int = 10,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute matrix-based Renyi's alpha-order entropy H_alpha(A_Z) (Eq. 13).

    Steps (Section 4.4):
        1. Compute pairwise squared Euclidean distances on mini-batch Z in R^{N x m}.
        2. Estimate Gaussian kernel width sigma as the average of each sample's
           k-nearest neighbor distances (k = 10, clamped to available neighbors N - 1).
        3. Construct Gaussian kernel Gram matrix K_Z(i, j) = exp(-||z_i - z_j||^2 / (2 * sigma^2)).
        4. Trace-normalize: A_Z = K_Z / tr(K_Z).
        5. Compute eigenvalues lambda_i(A_Z) via torch.linalg.eigvalsh and evaluate:
               H_alpha(A_Z) = (1 / (1 - alpha)) * log2(sum_i lambda_i(A_Z)^alpha).
    """
    batch_size = z.shape[0]
    if batch_size <= 1:
        return z.new_tensor(0.0)

    # Pairwise squared Euclidean distances: shape (N, N).
    diff = z.unsqueeze(1) - z.unsqueeze(0)
    dist_sq = torch.clamp(torch.sum(diff * diff, dim=-1), min=0.0)

    # Adaptive kernel width sigma from k-nearest non-self neighbor distances.
    with torch.no_grad():
        dists = torch.sqrt(dist_sq + eps)
        sorted_dists, _ = torch.sort(dists, dim=1)
        k_eff = min(k, batch_size - 1)
        knn_dists = sorted_dists[:, 1 : 1 + k_eff]
        sigma = torch.clamp(knn_dists.mean(), min=1e-6)

    # Gaussian kernel Gram matrix and trace normalization.
    k_z = torch.exp(-dist_sq / (2.0 * sigma * sigma))
    a_z = k_z / torch.clamp(torch.trace(k_z), min=eps)
    a_z = 0.5 * (a_z + a_z.T)

    # Symmetric eigendecomposition; clamp tiny numerical negatives before raising to alpha.
    eigvals = torch.linalg.eigvalsh(a_z)
    eigvals = torch.clamp(eigvals, min=eps)

    entropy = (1.0 / (1.0 - alpha)) * torch.log2(torch.sum(torch.pow(eigvals, alpha)))
    return entropy


def mdib_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    z: torch.Tensor,
    beta: float = 1e-2,
    alpha: float = 1.01,
    k: int = 10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the MDIB objective (Eq. 10): L_CE(Y_hat, Y) + beta * H(Z).

    Returns:
        total_loss: Combined objective for backpropagation.
        ce_loss: Supervised cross-entropy term.
        h_z: Matrix-based Renyi entropy H(Z).
    """
    ce_loss = F.cross_entropy(logits, targets)
    h_z = matrix_renyi_entropy(z, alpha=alpha, k=k)
    total_loss = ce_loss + beta * h_z
    return total_loss, ce_loss, h_z
