"""
Mean-Flow Bayesian Flow Networks from Scratch
=============================================

A minimal implementation of a 1-NFE (single network evaluation) mean-flow
formulation of the categorical Bayesian Flow Network (BFN).

tldr;

Categorical BFN (Graves et al. 2023, section 6): data x in {1..K}^D, schedule
beta(t) = beta1 t^2, Bayesian-flow logits y_t | x ~ N(beta(t)(K e_x - 1),
beta(t) K I), belief theta_t = softmax(y_t), theta_0 uniform. The posterior
given y is closed-form and time-free: p(x | y) ~ p(x) prod_d exp(y^d_{x_d}),
so the ideal BFN network output ehat is the posterior mean of e_x.

Chart. In w_t := y_t / t the flow is a straight-path, constant-noise Gaussian
flow, non-degenerate at t = 0 (where theta_0 is a constant and carries
nothing — the chart is what lets one network call see the sampler's noise):

    w_t | x ~ N(beta1 t (K e_x - 1), beta1 K I),      w_0 ~ N(0, beta1 K I).

Transport. The velocity field

    v(w, t) = beta1 (K ehat(w, t) - 1)

moves these marginals onto each other exactly. Proof in one line: each mixture
component of the w-marginal is a Gaussian translating rigidly at velocity
beta1 (K e_x - 1), so the mixture satisfies the continuity equation with the
posterior-averaged velocity, which is v; Lipschitz + bounded gives a unique
flow, and C^1 continuity-equation solutions are pushforwards. All sampling
randomness of the n-step BFN is thereby relocated into w_0 plus the final
categorical readout.

Objects. The network reads (w, r, t), r <= t, and outputs two simplex fields:

    ebar(w, r, t)  interval-averaged prediction, i.e. the average of ehat
                   along the transport trajectory through (w, r); the exact
                   flow jump is w_t = w_r + (t - r) beta1 (K ebar - 1)
    pi(w, r, t)    endpoint prediction: ehat at the trajectory endpoint — the
                   categorical readout the standard BFN pays one extra
                   network call for

Both reduce to the standard BFN prediction at r = t, and ebar satisfies the
exact identity  ebar(w,r,t) = ehat(w,r) + (t-r) [d_r + v(w,r).grad_w] ebar
(differentiate (t-r) ebar = integral of v along the trajectory in r), whose
unique bounded solution with the data-anchored diagonal is the true object.


    diagonal:  K beta1 t || ebar(w_t, t, t) - e_x ||^2      == BFN's L-infinity
    interval:  K beta1 t || ebar - sg[ e_x + (t-r) (d_r + v_c . grad_w) ebar ] ||^2
    endpoint:  K beta1 t || pi - sg[ ebar( w + (t-r) beta1 (K ebar - 1), t, t ) ] ||^2

Sampling ( k = 1 calls):

    w ~ N(0, beta1 K I);  for each leg (t_i, t_i+1): (ebar, pi) = net(w, t_i, t_i+1),
    w += (t_i+1 - t_i) beta1 (K ebar - 1);  read x_d ~ Cat(pi_d) from the LAST call.

In the loss-minimizing limit the 1-NFE sampler reproduces exactly the BFN's
n -> infinity generative law (transport exactness + endpoint readout), for
every k.

References: Graves et al., "Bayesian Flow Networks" (2023);
Geng et al., "Mean Flows for One-step Generative Modeling" (2025).
"""

import gzip
import math
import struct
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from tqdm import trange

# =============================================================================
# Device Configuration
# =============================================================================


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


DEVICE = get_device()

# =============================================================================
# Data: MNIST, no torchvision (IDX download + parse), dynamic binarization
# =============================================================================

MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz"
K = 2          # classes per pixel (binarized); the code is K-generic
D = 28 * 28    # positions
BETA1 = 3.0    # terminal accuracy beta(1); BFN paper's binarized-MNIST scale


def load_mnist(path: str = "mnist_train_images.gz") -> Tensor:
    """(60000, 784) float32 pixel intensities in [0, 1], resident on DEVICE."""
    f = Path(path)
    if not f.exists():
        print(f"downloading MNIST -> {f}")
        urllib.request.urlretrieve(MNIST_URL, f)
    with gzip.open(f, "rb") as fh:
        magic, n, rows, cols = struct.unpack(">IIII", fh.read(16))
        assert magic == 2051, "not an IDX image file"
        images = np.frombuffer(fh.read(), dtype=np.uint8).reshape(n, rows * cols)
    return torch.from_numpy(images.copy()).float().div_(255.0).to(DEVICE)


def sample_batch(images: Tensor, n: int) -> Tensor:
    """Dynamically binarized batch of class indices, shape (n, D) in {0..K-1}."""
    idx = torch.randint(images.shape[0], (n,), device=images.device)
    p = images[idx]
    if K == 2:
        return torch.bernoulli(p).long()
    return (p * (K - 1)).round().long()  # K-level quantization variant

# =============================================================================
# Network: dense trunk, two simplex heads over (w, r, t)
# =============================================================================


class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: Tensor) -> Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            torch.arange(half, device=t.device) * (-math.log(10000) / half))
        emb = t[:, None] * freqs[None, :]
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


class MLPBlock(nn.Module):
    """Pre-norm residual MLP block with FiLM conditioning."""

    def __init__(self, in_dim: int, out_dim: int, cond_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim * 4),
            nn.GELU(),
            nn.Linear(out_dim * 4, out_dim),
        )
        self.norm = nn.LayerNorm(in_dim)
        self.cond = nn.Linear(cond_dim, in_dim * 2)
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: Tensor, c: Tensor) -> Tensor:
        h = self.norm(x)
        scale, shift = self.cond(c).chunk(2, dim=-1)
        h = h * (1 + scale) + shift
        return self.skip(x) + self.net(h)


class MeanFlowNet(nn.Module):
    """(whitened w, r, t) -> (ebar_logits, pi_logits), each (B, D, K).

    U-Net-shaped MLP with sinusoidal (r, t) embeddings and FiLM conditioning.
    ``c`` is an optional class label (defaults to the null class), kept as the
    guidance hook; unconditional MNIST ignores it.
    """

    def __init__(self, num_classes: int = 10, hidden: int = 512,
                 time_dim: int = 128):
        super().__init__()
        self.num_classes = num_classes
        cond_dim = time_dim * 3
        h1, h2, h3 = hidden, hidden // 2, hidden // 4

        def time_mlp() -> nn.Sequential:
            return nn.Sequential(
                SinusoidalEmbedding(time_dim),
                nn.Linear(time_dim, time_dim * 2), nn.SiLU(),
                nn.Linear(time_dim * 2, time_dim),
            )

        self.t_emb = time_mlp()
        self.r_emb = time_mlp()
        self.c_emb = nn.Embedding(num_classes + 1, time_dim)

        self.in_proj = nn.Linear(D * K, h1)
        self.down1 = MLPBlock(h1, h1, cond_dim)
        self.down2 = MLPBlock(h1, h2, cond_dim)
        self.down3 = MLPBlock(h2, h2, cond_dim)
        self.down4 = MLPBlock(h2, h3, cond_dim)
        self.mid1 = MLPBlock(h3, h3, cond_dim)
        self.mid2 = MLPBlock(h3, h3, cond_dim)
        self.up1 = MLPBlock(h3 * 2, h2, cond_dim)
        self.up2 = MLPBlock(h2 * 2, h2, cond_dim)
        self.up3 = MLPBlock(h2 * 2, h1, cond_dim)
        self.up4 = MLPBlock(h1 * 2, h1, cond_dim)
        self.out_norm = nn.LayerNorm(h1)
        self.out_proj = nn.Linear(h1, 2 * D * K)

    def forward(self, w: Tensor, r: Tensor, t: Tensor,
                c: Tensor | None = None) -> tuple[Tensor, Tensor]:
        b = w.shape[0]
        if c is None:
            c = torch.full((b,), self.num_classes, device=w.device,
                           dtype=torch.long)
        cond = torch.cat([self.t_emb(t), self.r_emb(r), self.c_emb(c)], dim=-1)

        h = self.in_proj(w.reshape(b, -1))
        s1 = self.down1(h, cond)
        s2 = self.down2(s1, cond)
        s3 = self.down3(s2, cond)
        h = self.down4(s3, cond)
        h = self.mid2(self.mid1(h, cond), cond)
        h = self.up1(torch.cat([h, h], -1), cond)
        h = self.up2(torch.cat([h, s3], -1), cond)
        h = self.up3(torch.cat([h, s2], -1), cond)
        h = self.up4(torch.cat([h, s1], -1), cond)

        out = self.out_proj(self.out_norm(h)).reshape(b, D, 2 * K)
        return out[..., :K], out[..., K:]

# =============================================================================
# Mean-Flow BFN: chart, losses, sampler
# =============================================================================


def softmax_jvp(probs: Tensor, logits_dot: Tensor) -> Tensor:
    """Tangent of softmax given its output probs and the logits tangent."""
    return probs * (logits_dot - (probs * logits_dot).sum(-1, keepdim=True))


class MeanFlowBFN(nn.Module):
    """p_diagonal defaults to 0.75: MeanFlow's own finding (~25% off-diagonal
    is the stable regime); adaptive_p is their loss-weighting stabilizer
    w = 1 / (sg||err||^2 + c)^p, applied to the interval term."""

    def __init__(self, net: MeanFlowNet, p_diagonal: float = 0.75,
                 p_full: float = 0.05, adaptive_p: float = 1.0):
        super().__init__()
        self.net = net
        self.p_diagonal = p_diagonal
        self.p_full = p_full
        self.adaptive_p = adaptive_p
        self.w_scale = math.sqrt(BETA1 * K)  # marginal std of the chart state

    # -- chart -----------------------------------------------------------
    def whiten(self, w: Tensor) -> Tensor:
        """Center the inert shift gauge, scale to unit variance."""
        return (w - w.mean(-1, keepdim=True)) / self.w_scale

    def chart_sample(self, x: Tensor, r: Tensor) -> tuple[Tensor, Tensor]:
        """w_r ~ exact flow marginal; v_c = conditional velocity (the tangent)."""
        one_hot = F.one_hot(x, K).float()
        v_c = BETA1 * (K * one_hot - 1)
        w = r[:, None, None] * v_c + self.w_scale * torch.randn_like(v_c)
        return w, v_c

    def sample_times(self, n: int) -> tuple[Tensor, Tensor]:
        """r = t w.p. p_diagonal; (r,t) = (0,1) w.p. p_full; else r ~ U[0,t)."""
        t = torch.rand(n, device=DEVICE)
        r = t * torch.rand(n, device=DEVICE)
        gate = torch.rand(n, device=DEVICE)
        r = torch.where(gate < self.p_diagonal, t, r)
        full = gate >= 1 - self.p_full
        return torch.where(full, torch.zeros_like(r), r), \
            torch.where(full, torch.ones_like(t), t)

    # -- loss --------------------------------------------------------------
    def loss(self, x: Tensor) -> dict[str, Tensor]:
        n = x.shape[0]
        r, t = self.sample_times(n)
        w, v_c = self.chart_sample(x, r)
        one_hot = F.one_hot(x, K).float()
        span = (t - r)[:, None, None]

        # one exact JVP in direction (v_c, 1, 0): d/dr along the identity;
        # the whitening tangent is v_c / w_scale because mean_K(v_c) = 0 exactly
        (ebar_logits, pi_logits), (ebar_logits_dot, _) = torch.func.jvp(
            lambda w_in, r_in: self.net(w_in, r_in, t),
            (self.whiten(w), r),
            (v_c / self.w_scale, torch.ones_like(r)),
        )
        ebar = F.softmax(ebar_logits, dim=-1)
        pi = F.softmax(pi_logits, dim=-1)
        ebar_dot = softmax_jvp(ebar, ebar_logits_dot)

        # interval identity target (diagonal rows reduce to the BFN target e_x)
        interval_target = (one_hot + span * ebar_dot).detach()

        # endpoint composition target: one no-grad forward at (w_end, t, t)
        with torch.no_grad():
            w_end = w + span * BETA1 * (K * ebar - 1)
            end_logits, _ = self.net(self.whiten(w_end), t, t)
            endpoint_target = F.softmax(end_logits, dim=-1)

        weight = (K * BETA1) * t[:, None]
        interval_se = weight * (ebar - interval_target).square().sum(-1)
        if self.adaptive_p > 0:  # MeanFlow adaptive weighting, per sample
            scale = (interval_se.mean(-1).detach() + 1e-3) ** -self.adaptive_p
            interval_se = interval_se * scale[:, None]
        loss_interval = interval_se.mean()
        loss_endpoint = (weight * (pi - endpoint_target).square().sum(-1)).mean()
        return {
            "loss": loss_interval + loss_endpoint,
            "interval": loss_interval,
            "endpoint": loss_endpoint,
        }

    # -- sampler -------------------------------------------------------------
    @torch.no_grad()
    def sample(self, n: int, n_steps: int = 1) -> Tensor:
        """k-NFE sampler: exactly n_steps network calls; theta starts at the
        uniform prior; the categorical readout comes from the LAST call."""
        w = self.w_scale * torch.randn(n, D, K, device=DEVICE)
        w = w - w.mean(-1, keepdim=True)
        times = torch.linspace(0, 1, n_steps + 1, device=DEVICE)
        pi = None
        for i in range(n_steps):
            r = times[i].expand(n)
            t = times[i + 1].expand(n)
            ebar_logits, pi_logits = self.net(self.whiten(w), r, t)
            pi = F.softmax(pi_logits, dim=-1)
            w = w + (times[i + 1] - times[i]) * BETA1 * (
                K * F.softmax(ebar_logits, dim=-1) - 1)
        return torch.multinomial(pi.reshape(-1, K), 1).reshape(n, D)

# =============================================================================
# Sanity checks (diagonal reduction; NFE accounting; tangent exactness)
# =============================================================================


def sanity(model: MeanFlowBFN) -> None:
    # NFE accounting: n_steps calls, no hidden evaluation in the readout
    calls = []
    fwd = model.net.forward
    model.net.forward = lambda *a: (calls.append(1), fwd(*a))[1]
    for k in (1, 4):
        calls.clear()
        model.sample(2, n_steps=k)
        assert len(calls) == k, (k, len(calls))
    model.net.forward = fwd

    # JVP exactness: forward-mode tangent == finite differences
    x = torch.randint(K, (4, D), device=DEVICE)
    r = 0.3 * torch.ones(4, device=DEVICE)
    t = 0.9 * torch.ones(4, device=DEVICE)
    w, v_c = model.chart_sample(x, r)
    win, wdot = model.whiten(w), v_c / model.w_scale
    _, (jdot, _) = torch.func.jvp(
        lambda a, b: model.net(a, b, t), (win, r), (wdot, torch.ones_like(r)))
    h = 1e-3
    fd = (model.net(win + h * wdot, r + h, t)[0]
          - model.net(win - h * wdot, r - h, t)[0]) / (2 * h)
    err = (jdot - fd).abs().max().item()
    assert err < 1e-2, err

    # chart marginal: std of w matches sqrt(beta1 K)
    w0, _ = model.chart_sample(torch.randint(K, (2048, D), device=DEVICE),
                               torch.zeros(2048, device=DEVICE))
    assert abs(w0.std().item() - model.w_scale) / model.w_scale < 0.02
    print(f"[sanity] NFE accounting, jvp exactness (fd err {err:.1e}), "
          "chart marginal all pass")

# =============================================================================
# Visualization
# =============================================================================


def viz_samples(model: MeanFlowBFN, filename: str) -> None:
    fig, axes = plt.subplots(3, 8, figsize=(8, 3.2))
    for row, k in enumerate((1, 2, 4)):
        imgs = model.sample(8, n_steps=k).reshape(8, 28, 28).float() / (K - 1)
        for col in range(8):
            ax = axes[row, col]
            ax.imshow(imgs[col].cpu(), cmap="gray", vmin=0, vmax=1)
            ax.set_axis_off()
            if col == 0:
                ax.set_title(f"{k}-NFE", loc="left", fontsize=8)
    fig.tight_layout()
    fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.close(fig)

# =============================================================================
# Training
# =============================================================================


def train(
    model: MeanFlowBFN,
    images: Tensor,
    n_iter: int = 30_000,
    batch_size: int = 256,
    lr: float = 3e-4,
    sample_every: int = 2_000,
) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    pbar = trange(n_iter)
    for i in pbar:
        x = sample_batch(images, batch_size)
        terms = model.loss(x)
        optimizer.zero_grad(set_to_none=True)
        terms["loss"].backward()
        optimizer.step()
        if (i + 1) % 100 == 0:
            pbar.set_description(
                f"int {terms['interval'].item():.3f} | "
                f"end {terms['endpoint'].item():.3f}")
        if (i + 1) % sample_every == 0:
            model.eval()
            viz_samples(model, "mbfn_samples.jpg")
            model.train()

# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    torch.manual_seed(0)
    images = load_mnist()
    model = MeanFlowBFN(MeanFlowNet().to(DEVICE))
    sanity(model)
    train(model, images)
    model.eval()
    viz_samples(model, "mbfn_samples_final.jpg")
    print("done: samples in mbfn_samples_final.jpg (rows: 1, 2, 4 NFE)")
