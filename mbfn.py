"""
Minimal MeanFlow BFN on MNIST 
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import math
from tqdm import tqdm

class SinusoidalEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
    
    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(torch.arange(half, device=t.device) * (-math.log(10000) / half))
        emb = t[:, None] * freqs[None, :]
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


class MLPBlock(nn.Module):
    def __init__(self, in_dim, out_dim, cond_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim * 4),
            nn.GELU(),
            nn.Linear(out_dim * 4, out_dim),
        )
        self.norm = nn.LayerNorm(in_dim)
        self.cond = nn.Linear(cond_dim, in_dim * 2)
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
    
    def forward(self, x, c):
        h = self.norm(x)
        scale, shift = self.cond(c).chunk(2, dim=-1)
        h = h * (1 + scale) + shift
        return self.skip(x) + self.net(h)


class BFNNet(nn.Module):
    def __init__(self, D=784, K=2, num_classes=10, hidden=512, time_dim=128):
        super().__init__()
        self.D, self.K, self.num_classes = D, K, num_classes
        cond_dim = time_dim * 3
        h1, h2, h3 = hidden, hidden // 2, hidden // 4
        
        self.t_emb = nn.Sequential(SinusoidalEmbedding(time_dim), nn.Linear(time_dim, time_dim * 2), nn.SiLU(), nn.Linear(time_dim * 2, time_dim))
        self.r_emb = nn.Sequential(SinusoidalEmbedding(time_dim), nn.Linear(time_dim, time_dim * 2), nn.SiLU(), nn.Linear(time_dim * 2, time_dim))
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
        self.out_proj = nn.Linear(h1, D * K)
    
    def forward(self, theta, t, r, c=None):
        B = theta.shape[0]
        if c is None:
            c = torch.full((B,), self.num_classes, device=theta.device, dtype=torch.long)
        
        cond = torch.cat([self.t_emb(t), self.r_emb(r), self.c_emb(c)], dim=-1)
        
        h = self.in_proj(theta.reshape(B, -1))
        s1 = self.down1(h, cond)
        s2 = self.down2(s1, cond)
        s3 = self.down3(s2, cond)
        h = self.down4(s3, cond)
        h = self.mid2(self.mid1(h, cond), cond)
        h = self.up1(torch.cat([h, h], -1), cond)
        h = self.up2(torch.cat([h, s3], -1), cond)
        h = self.up3(torch.cat([h, s2], -1), cond)
        h = self.up4(torch.cat([h, s1], -1), cond)
        
        return self.out_proj(self.out_norm(h)).reshape(B, self.D, self.K)


def get_belief(x, t, K, beta_1, base_noise=0.1):
    """Noisy belief at time t"""
    beta = beta_1 * t.pow(2)
    e_x = F.one_hot(x, K).float()
    mean = beta.view(-1, 1, 1) * (K * e_x - 1)
    std = (beta * K).sqrt().view(-1, 1, 1)
    y = mean + std * torch.randn_like(mean) + torch.randn_like(mean) * base_noise
    return F.softmax(y, dim=-1)


def sample_t_r(B, device, flow_ratio=0.5):
    """Sample (t, r) pairs for MeanFlow"""
    normal = torch.randn(B, 2, device=device) * 1.0 - 0.4
    samples = torch.sigmoid(normal)
    t, r = samples.min(dim=1).values, samples.max(dim=1).values
    mask = torch.rand(B, device=device) < flow_ratio
    return t, torch.where(mask, t, r)


def loss_fn(net, x, c, K=2, beta_1=3.0, cfg_dropout=0.5):
    """MeanFlow BFN loss with CFG dropout"""
    B, D = x.shape
    device = x.device
    
    t, r = sample_t_r(B, device)
    theta = get_belief(x, t, K, beta_1)
    e_x = F.one_hot(x, K).float()
    
    # CFG dropout
    c_in = c.clone()
    c_in[torch.rand(B, device=device) < cfg_dropout] = net.num_classes
    
    t_, r_ = t.view(-1, 1, 1), r.view(-1, 1, 1)
    
    with torch.no_grad():
        p_tt = F.softmax(net(theta, t, t, c_in), dim=-1)
        v = e_x - p_tt
    
    def net_fn(theta, t, r):
        return net(theta, t, r, c_in)
    
    logits, d_logits_dt = torch.autograd.functional.jvp(
        net_fn, (theta, t, r),
        (torch.zeros_like(theta), torch.ones_like(t), torch.zeros_like(r)),
        create_graph=True
    )
    p = F.softmax(logits, dim=-1)
    
    p_target = (p_tt + (r_ - t_) * v).clamp(1e-8, 1)
    p_target = p_target / p_target.sum(dim=-1, keepdim=True)
    
    bfn_loss = K * beta_1 * t_ * (e_x - p).pow(2)
    consistency_loss = (p - p_target.detach()).pow(2)
    
    return (bfn_loss + consistency_loss).sum(dim=(1, 2)).mean()


@torch.no_grad()
def sample(net, n, D=784, K=2, beta_1=3.0, c=None, n_steps=1, cfg_scale=2.0, device='cuda', base_noise=0.1):
    """Sample with CFG"""
    net.eval()
    
    if c is None:
        c = torch.randint(0, net.num_classes, (n,), device=device)
    
    theta = F.softmax(torch.randn(n, D, K, device=device) * base_noise, dim=-1)
    
    if n_steps == 1:
        t = torch.zeros(n, device=device)
        r = torch.ones(n, device=device)
        logits = net(theta, t, r, c)
        if cfg_scale != 1.0:
            logits_uncond = net(theta, t, r, None)
            logits = logits_uncond + cfg_scale * (logits - logits_uncond)
        return F.softmax(logits, dim=-1).argmax(dim=-1), c
    
    t_vals = torch.linspace(0, 1, n_steps + 1, device=device)
    for i in range(n_steps):
        t = torch.full((n,), t_vals[i], device=device)
        r = torch.full((n,), t_vals[i + 1], device=device)
        
        logits = net(theta, t, r, c)
        if cfg_scale != 1.0:
            logits_uncond = net(theta, t, r, None)
            logits = logits_uncond + cfg_scale * (logits - logits_uncond)
        
        k = F.softmax(logits, dim=-1).argmax(dim=-1)
        e_k = F.one_hot(k, K).float()
        alpha = beta_1 * (t_vals[i + 1]**2 - t_vals[i]**2)
        theta = F.softmax(theta.log() + alpha * (K * e_k - 1), dim=-1)
    
    logits = net(theta, torch.ones(n, device=device), torch.ones(n, device=device), c)
    if cfg_scale != 1.0:
        logits_uncond = net(theta, torch.ones(n, device=device), torch.ones(n, device=device), None)
        logits = logits_uncond + cfg_scale * (logits - logits_uncond)
    
    net.train()
    return F.softmax(logits, dim=-1).argmax(dim=-1), c


# ============================================================================
# Main
# ============================================================================

if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: (x > 0.5).long().view(-1)),
    ])
    train_data = datasets.MNIST('./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_data, batch_size=128, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    
    net = BFNNet(D=784, K=2, num_classes=10, hidden=512, time_dim=128).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
    print(f"Parameters: {sum(p.numel() for p in net.parameters()):,}")
    
    # Training
    epochs = 30
    cfg_scale = 1.5
    history = []
    
    for epoch in range(1, epochs + 1):
        net.train()
        total_loss = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for x, c in pbar:
            x, c = x.to(device), c.to(device)
            
            opt.zero_grad()
            loss = loss_fn(net, x, c)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())
        
        avg_loss = total_loss / len(train_loader)
        history.append(avg_loss)
        
        # Sample & plot
        samples_1, _ = sample(net, 40, c=torch.arange(10, device=device).repeat(4), n_steps=1, cfg_scale=cfg_scale, device=device)
        samples_10, _ = sample(net, 40, c=torch.arange(10, device=device).repeat(4), n_steps=10, cfg_scale=cfg_scale, device=device)
        samples_1 = samples_1.reshape(4, 10, 28, 28).permute(1, 0, 2, 3)  # [10, 4, 28, 28]
        samples_10 = samples_10.reshape(4, 10, 28, 28).permute(1, 0, 2, 3)  # [10, 4, 28, 28]
        
        fig = plt.figure(figsize=(10, 12))
        
        ax_loss = fig.add_axes([0.1, 0.92, 0.8, 0.06])
        ax_loss.plot(history, 'b-', linewidth=1.5)
        ax_loss.set_xlim(0, epochs)
        ax_loss.set_ylabel('loss')
        ax_loss.set_title(f'Epoch {epoch} | Loss: {avg_loss:.4f} | CFG: {cfg_scale}')
        
        for row in range(10):
            for col in range(4):
                # 1-step samples
                ax = fig.add_axes([0.05 + col * 0.11, 0.82 - row * 0.085, 0.10, 0.075])
                ax.imshow(samples_1[row, col].cpu().float(), cmap='gray')
                ax.axis('off')
                if row == 0 and col == 0:
                    ax.set_title('1-step', fontsize=10)
                
                # 10-step samples
                ax = fig.add_axes([0.52 + col * 0.11, 0.82 - row * 0.085, 0.10, 0.075])
                ax.imshow(samples_10[row, col].cpu().float(), cmap='gray')
                ax.axis('off')
                if row == 0 and col == 0:
                    ax.set_title('10-step', fontsize=10)
        
        plt.savefig('samples.jpg', dpi=100)
        plt.close(fig)
    
    print("Done!")
