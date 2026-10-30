"""Loss functions (plan: Loss functions, sections 1-5).

Run the section-5 checks:
    python src/losses.py
"""
import torch
import torch.nn.functional as F


def distill_loss(z_s, z_t, y, alpha=0.7, T=2.0):
    """(1 - alpha) * BCE(labels) + alpha * T^2 * BCE(softened teacher). z_s, z_t, y: (batch, 5).

    The default mean over batch and classes gives the 1/(BC) factor. With alpha = 0 this is plain BCE.
    """
    hard = F.binary_cross_entropy_with_logits(z_s, y.to(z_s.dtype))
    soft = F.binary_cross_entropy_with_logits(z_s / T, torch.sigmoid(z_t.detach() / T))
    return (1 - alpha) * hard + alpha * T ** 2 * soft


def teacher_kl(z_s, z_t, T):
    """Teacher term minus the teacher's entropy = mean KL divergence. Log it to watch progress."""
    p_t = torch.sigmoid(z_t / T)
    return F.binary_cross_entropy_with_logits(z_s / T, p_t) - F.binary_cross_entropy_with_logits(z_t / T, p_t)


if __name__ == "__main__":
    torch.manual_seed(0)
    B, C = 6, 5
    z_s = torch.randn(B, C, dtype=torch.float64, requires_grad=True)
    z_t = torch.randn(B, C, dtype=torch.float64) * 3
    y = (torch.rand(B, C) < 0.3).double()
    # Check 1: alpha = 0 is plain BCE
    same = torch.allclose(distill_loss(z_s, z_t, y, alpha=0.0, T=4.0), F.binary_cross_entropy_with_logits(z_s, y))
    print(f"{'OK      ' if same else 'MISMATCH'} alpha = 0 equals plain BCE")
    # Check 4: gradcheck, and autograd against the section-4 formula
    for a, T in [(0.7, 2.0), (0.5, 4.0), (0.9, 1.0)]:
        ok = torch.autograd.gradcheck(lambda z: distill_loss(z, z_t, y, a, T), (z_s,))
        g, = torch.autograd.grad(distill_loss(z_s, z_t, y, a, T), z_s)
        formula = ((1 - a) * (torch.sigmoid(z_s) - y) + a * T * (torch.sigmoid(z_s / T) - torch.sigmoid(z_t / T))) / (B * C)
        err = (g - formula).abs().max().item()
        print(f"{'OK      ' if ok and err < 1e-10 else 'MISMATCH'} alpha={a} T={T}: gradcheck {ok}, "
              f"autograd vs formula {err:.1e}")
    # Check 2: the teacher term's floor is the teacher's entropy, so the KL is 0 when z_s = z_t
    kl = float(teacher_kl(z_t, z_t, 2.0))
    print(f"{'OK      ' if abs(kl) < 1e-12 else 'MISMATCH'} KL is 0 when the student matches the teacher ({kl:.1e})")
