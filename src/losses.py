import torch
import torch.nn.functional as F

IGNORE_INDEX = -100

def compute_weighted_ce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    answer_mask: torch.Tensor,
    think_mask: torch.Tensor,
    answer_w: float,
    think_w: float,
) -> torch.Tensor:
    """
    Compute weighted token-level CE loss with two scalar weights.
    Uses standard causal shift: predicts labels[:, 1:] from logits[:, :-1].
    """
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    shift_ans = answer_mask[:, 1:].contiguous()
    shift_thk = think_mask[:, 1:].contiguous()

    B, Tm1, V = shift_logits.shape

    per_tok = F.cross_entropy(
        shift_logits.view(B * Tm1, V),
        shift_labels.view(B * Tm1),
        reduction="none",
        ignore_index=IGNORE_INDEX,
    ).view(B, Tm1)

    valid = (shift_labels != IGNORE_INDEX)

    w = torch.zeros_like(per_tok)
    w = w + shift_ans.to(w.dtype) * float(answer_w)
    w = w + shift_thk.to(w.dtype) * float(think_w)

    uncovered = valid & (w == 0)
    if uncovered.any():
        w = w + uncovered.to(w.dtype) * float(answer_w)

    num = (per_tok * w * valid.to(w.dtype)).sum()
    den = (w * valid.to(w.dtype)).sum().clamp_min(1.0)
    return num / den
