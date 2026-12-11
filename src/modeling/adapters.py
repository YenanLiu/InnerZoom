import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

class PreMergeROIAdapter(nn.Module):
    """
    Gated residual injection: adds high-res ROI features to current hidden states.

    Interface:
        forward(x, hs_roi) -> enriched_hs_roi
          x       : (N, U, d_vis)  pre-merge ROI visual features
          hs_roi  : (N, d_lm)      current hidden states at ROI token positions
          returns : (N, d_lm)      enriched hidden states

    Mixing (residual injection):
        projected = proj(pool(x))
        alpha     = sigmoid(gate(hs_roi))
        output    = hs_roi + alpha * projected

    Transparency at Step 0 (double attenuation):
        - proj.weight : gain=0.02  → projected ≈ 0
        - ffn[-1].weight: gain=0.02 → ffn(projected) ≈ 0²  (product of two small gains)
        - gate.bias=0  → alpha=0.5, slope=0.25 (maximum gradient)
        - output ≈ hs_roi ✓

    Why ffn[-1] uses gain=0.02 instead of zeros_:
        zeros_ on ffn[-1] causes a gradient dead-lock:
          grad(ffn[0].weight) = ffn[-1].weight^T @ ... = 0 @ ... = 0
        → ffn[0] (the 4x expansion layer) NEVER receives any gradient and never learns.
        With gain=0.02 (near-zero but non-zero):
          - Output is still ≈ 0 (double attenuation: proj×0.02 and ffn[-1]×0.02)
          - Gradient flows through ffn[-1] to ffn[0] from step 1 ✓

    Training dynamics:
        Step 0    : projected≈0, output≈hs_roi (transparent). ✓
        Early     : CE loss backprops through alpha=0.5 → proj and ffn learn jointly.
        Mid/Late  : gate learns to open (alpha→1) where injection helps, close elsewhere.
    """

    uses_text_summary = False

    def __init__(self, d_vis: int, d_lm: int, dropout: float = 0.0, ffn_mult: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_vis)
        self.score = nn.Linear(d_vis, 1, bias=False)
        self.proj  = nn.Linear(d_vis, d_lm, bias=True)
        self.dropout = nn.Dropout(dropout)
        d_ffn = d_lm * ffn_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_lm, d_ffn),
            nn.GELU(),
            nn.Linear(d_ffn, d_lm),
        )
        self.gate = nn.Linear(d_lm, 1, bias=True)

        self.reset_special_inits()

    def reset_special_inits(self) -> None:
        """Restore near-zero / zero inits after HF _init_weights override."""
        nn.init.zeros_(self.score.weight)

        nn.init.xavier_normal_(self.proj.weight, gain=0.02)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

        nn.init.xavier_normal_(self.ffn[-1].weight, gain=0.02)
        if self.ffn[-1].bias is not None:
            nn.init.zeros_(self.ffn[-1].bias)

        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 0.0)

    def forward(self, x: torch.Tensor, hs_roi: torch.Tensor) -> torch.Tensor:
        """
        x      : (N, U, d_vis)
        hs_roi : (N, d_lm)
        returns: (N, d_lm)
        """
        x = self.norm1(x)
        scores = self.score(x).squeeze(-1)
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = torch.sum(weights * x, dim=1)
        projected = self.proj(pooled)
        projected = self.dropout(projected)
        projected = projected + self.ffn(projected)

        alpha = torch.sigmoid(self.gate(hs_roi))
        return hs_roi + alpha * projected

class ROITokenCrossAttnAdapter(nn.Module):
    """
    ROI token-level cross-attention injection.

    Replaces the attention-pooled summary (PreMergeROIAdapter) with full
    token-level cross-attention: each LM hidden state at an ROI position
    attends over all U pre-merge visual patches of that ROI group.

    Interface:
        forward(x, hs_roi) -> enriched_hs_roi
          x       : (N, U, d_vis)  pre-merge ROI visual features
          hs_roi  : (N, d_lm)      current hidden states at ROI token positions
          returns : (N, d_lm)      enriched hidden states

    Mechanism:
        Q = q_proj(hs_roi)
        K = k_proj(norm_vis(x))
        V = v_proj(norm_vis(x))
        attn_out = softmax(QK^T/√d) @ V
        attn_out = dropout(attn_out)
        projected = attn_out + ffn(attn_out)
        alpha     = sigmoid(gate(hs_roi))
        output    = hs_roi + alpha * projected

    Transparency at Step 0 (double attenuation):
        - v_proj.weight: gain=0.02 → V ≈ 0 → attn_out ≈ 0
        - ffn[-1].weight: gain=0.02 → ffn(attn_out) ≈ 0²
        - output ≈ hs_roi ✓

    vs. PriorCorrectedCrossAttnAdapter:
        This adapter queries with hs_roi only (no text anchor) and has no visual prior —
        it redistributes patch weights purely from the learned cross-attention pattern.
        Use this as the baseline before enabling prior-correction.
    """

    uses_text_summary = False

    def __init__(self, d_vis: int, d_lm: int, d_head: int = 512, dropout: float = 0.0):
        super().__init__()
        self.d_head = d_head

        self.norm_vis = nn.LayerNorm(d_vis)

        self.q_proj = nn.Linear(d_lm, d_head, bias=False)
        self.k_proj = nn.Linear(d_vis, d_head, bias=False)
        self.v_proj = nn.Linear(d_vis, d_lm,   bias=True)

        self.dropout = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_lm, d_lm * 4),
            nn.GELU(),
            nn.Linear(d_lm * 4, d_lm),
        )

        self.gate = nn.Linear(d_lm, 1, bias=True)

        self.reset_special_inits()

    def reset_special_inits(self) -> None:
        """Restore near-zero / zero inits after HF _init_weights override."""
        nn.init.xavier_normal_(self.q_proj.weight)
        nn.init.xavier_normal_(self.k_proj.weight)

        nn.init.xavier_normal_(self.v_proj.weight, gain=0.02)
        if self.v_proj.bias is not None:
            nn.init.zeros_(self.v_proj.bias)

        nn.init.xavier_normal_(self.ffn[-1].weight, gain=0.02)
        if self.ffn[-1].bias is not None:
            nn.init.zeros_(self.ffn[-1].bias)

        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 0.0)

    def forward(self, x: torch.Tensor, hs_roi: torch.Tensor) -> torch.Tensor:
        """
        x      : (N, U, d_vis)
        hs_roi : (N, d_lm)
        returns: (N, d_lm)
        """
        x = self.norm_vis(x)

        Q = self.q_proj(hs_roi).unsqueeze(1)
        K = self.k_proj(x)
        V = self.v_proj(x)

        scale = self.d_head ** -0.5
        attn_w = torch.bmm(Q, K.transpose(1, 2)) * scale
        attn_w = torch.softmax(attn_w, dim=-1)

        attn_out = torch.bmm(attn_w, V).squeeze(1)
        attn_out = self.dropout(attn_out)

        projected = attn_out + self.ffn(attn_out)

        alpha = torch.sigmoid(self.gate(hs_roi))
        return hs_roi + alpha * projected

class PriorCorrectedCrossAttnAdapter(nn.Module):
    """
    Prior-Corrected Cross-Attention Adapter.

    Implements the "query-conditioned prior redistribution" design:

    Step 1 – Dual-source query (hs_roi + text_summary)
        Q = W_h · LN(hs_roi) + W_t · LN(text_summary)
        - hs_roi    : current local context at this ROI token position
        - text_summary: mean-pooled user instruction hidden states at this inject layer
          → provides a clean semantic anchor not polluted by local visual bias
        - text_summary=None fallback: uses only hs_roi (e.g. decode step)

    Step 2 – Visual-only prior p^(0) (context-free)
        p^(0)_i = softmax(score(x_i))     for i in [0, U)
        - Captures patch-level visual saliency regardless of what the LM is asking
        - Initialised uniform (score.weight=0): no cold-start spatial bias

    Step 3 – Prior-corrected redistribution
        Δ_i = Q^T K_i / √d_head             (query-conditioned correction per patch)
        p_i = softmax(β · log p^(0)_i + Δ_i)
        - β = softplus(beta_raw) > 0, guaranteed positive (fix 1).
          Unconstrained β<0 would invert the prior ("penalize salient patches"),
          which is almost never the intended behavior; softplus removes this risk.
          β→0 (beta_raw→-∞): pure query-conditioned (prior fades out)
          β→∞ (beta_raw→+∞): pure visual prior (query contribution fades)
          beta_raw init=-0.4337 → β≈0.5: balanced start
        - log_prior computed via log_softmax for numerical stability
        - Bootstrap property of β: when score.weight=0 (init), prior is uniform,
          adding a constant shift to all logits is a softmax no-op, so the Jacobian
          sum-to-zero property gives ∂loss/∂β = const · Σ(∂p/∂logit) = 0.
          β gradient is exactly 0 until score produces non-uniform outputs — which
          happens naturally from step 1 (score.grad ≠ 0 via the Δ attention path).
          Desirable: β is inactive while prior is uninformative, adaptively activates
          once score has learned meaningful patch saliency.

    Step 4 – Aggregation & gated injection
        z   = Σ_i p_i · V_i      (weighted value aggregate in LM space)
        out = hs_roi + α · W_o · z
        α = sigmoid(gate(hs_roi))    (learnable per-token injection strength)

    Transparency at Step 0 (double attenuation):
        - v_proj.weight: gain=0.02  → V ≈ 0 → z ≈ 0
        - out_proj.weight: gain=0.02 → W_o·z ≈ 0²
        - output ≈ hs_roi ✓

    Gradient paths (all active from step 1):
        - v_proj   : grad_loss → α·W_o·z → z → v_proj  ✓
        - out_proj : grad_loss → α·out_proj → out_proj  ✓
        - k_proj   : grad_loss → p (through Δ) → k_proj ✓
        - q_proj_h : same path through Δ → Q            ✓
        - q_proj_t : same path when text_summary≠None   ✓
        - score    : grad_loss → p (through log_prior)  ✓
        - beta     : grad_loss → p (scale of log_prior) ✓
        - gate     : grad_loss → α → gate               ✓

    vs. ROITokenCrossAttnAdapter:
        ROITokenCrossAttnAdapter uses raw QK attention with no prior.
        This adapter adds: (a) text anchor in query, (b) visual prior,
        (c) prior-corrected redistribution via β weighting.
        These three changes address the core risk of "cross-attn inheriting old bias".

    Interface:
        forward(x, hs_roi, text_summary=None) -> enriched_hs_roi
          x           : (N, U, d_vis)   pre-merge ROI visual features
          hs_roi      : (N, d_lm)       LM hidden states at ROI positions
          text_summary: (N, d_lm)|None  mean-pooled instruction token embeddings
          returns     : (N, d_lm)
    """

    uses_text_summary = True

    def __init__(self, d_vis: int, d_lm: int, d_head: int = 512, dropout: float = 0.0,
                 use_hs_roi: bool = True):
        super().__init__()
        self.d_head = d_head
        self.use_hs_roi = use_hs_roi

        self.norm_vis = nn.LayerNorm(d_vis)
        self.score    = nn.Linear(d_vis, 1, bias=False)
        self.k_proj   = nn.Linear(d_vis, d_head, bias=False)
        self.v_proj   = nn.Linear(d_vis, d_lm,   bias=True)

        self.norm_hs  = nn.LayerNorm(d_lm)
        self.norm_txt = nn.LayerNorm(d_lm)
        self.q_proj_h = nn.Linear(d_lm, d_head, bias=False)
        self.q_proj_t = nn.Linear(d_lm, d_head, bias=False)

        self.beta_raw = nn.Parameter(torch.tensor([-0.4337]))

        self.out_proj = nn.Linear(d_lm, d_lm, bias=True)
        self.dropout  = nn.Dropout(dropout)

        self.gate = nn.Linear(d_lm, 1, bias=True)

        self.reset_special_inits()

    def reset_special_inits(self) -> None:
        """Restore near-zero / zero inits after HF _init_weights override."""
        nn.init.zeros_(self.score.weight)

        nn.init.xavier_normal_(self.k_proj.weight)

        nn.init.xavier_normal_(self.v_proj.weight, gain=0.02)
        if self.v_proj.bias is not None:
            nn.init.zeros_(self.v_proj.bias)

        nn.init.xavier_normal_(self.q_proj_h.weight)
        nn.init.xavier_normal_(self.q_proj_t.weight)

        nn.init.xavier_normal_(self.out_proj.weight, gain=0.02)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, 0.0)

        with torch.no_grad():
            self.beta_raw.fill_(-0.4337)

    def forward(
        self,
        x: torch.Tensor,
        hs_roi: torch.Tensor,
        text_summary: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        x           : (N, U, d_vis)
        hs_roi      : (N, d_lm)
        text_summary: (N, d_lm) or None  — mean-pooled instruction token embeddings
        returns     : (N, d_lm)
        """
        x = self.norm_vis(x)

        scores    = self.score(x).squeeze(-1)
        log_prior = F.log_softmax(scores, dim=-1)

        if self.use_hs_roi:
            Q = self.q_proj_h(self.norm_hs(hs_roi))
        else:
            Q = torch.zeros(hs_roi.shape[0], self.d_head,
                            device=hs_roi.device, dtype=hs_roi.dtype)
        if text_summary is not None:
            Q = Q + self.q_proj_t(self.norm_txt(text_summary))
        Q = Q.unsqueeze(1)

        K = self.k_proj(x)
        V = self.v_proj(x)

        scale = self.d_head ** -0.5
        beta  = F.softplus(self.beta_raw)
        delta = torch.bmm(Q, K.transpose(1, 2)).squeeze(1) * scale
        p     = torch.softmax(beta * log_prior + delta, dim=-1)

        z         = torch.bmm(p.unsqueeze(1), V).squeeze(1)
        z         = self.dropout(z)
        projected = self.out_proj(z)

        alpha = torch.sigmoid(self.gate(hs_roi))
        return hs_roi + alpha * projected

class PriorCorrectedDualSlotROIAdapter(nn.Module):
    """
    Prior-Corrected Dual-Slot ROI Adapter  (minimal implicit think-with-image).

    Upgrade over PriorCorrectedCrossAttnAdapter:
      - Keeps the visual-only prior (same bootstrap property).
      - Keeps the dual-source query (hs_roi + text_summary).
      - Replaces single-vector aggregation with TWO latent evidence slots:
            slot 0 – focus slot  : tends to capture decision-relevant local cues.
            slot 1 – context slot: absorbs remaining / weakly relevant patterns.
      - Adds a slot-aware decision readout so the decoder adaptively chooses
        how much to read from each slot before updating hs_roi.
      - Gated residual update conditions the gate on both hs_roi AND h_read,
        letting the model judge the quality of the injected visual evidence.

    Mathematical summary
    --------------------
    Visual prior:
        s_i^(0) = W_s LN(x_i)
        log_p_i = log_softmax(s^(0))_i          (uniform at init: score.weight=0)

    Slot queries  (k ∈ {focus=0, ctx=1}):
        q_base  = W_h LN(h) + W_t LN(t)         (dual-source base query)
        q_k     = q_base + e_k                   (learnable slot bias)

    Keys / Values:
        K_i = W_k LN(x_i)
        V_i = W_v LN(x_i)

    Dual-slot prior-corrected redistribution:
        Δ_{k,i}  = q_k^T K_i / √d_head
        l_{k,i}  = Δ_{k,i} + β_k · log_p_i      (β_k = softplus(beta_raw_k) > 0)
        a_{k,i}  = softmax_i(l_{k,i})

    Latent evidence slots:
        z_focus = Σ_i a_{0,i} V_i
        z_ctx   = Σ_i a_{1,i} V_i

    Slot-aware decision readout:
        q_d     = W_dh LN(h) + W_dt LN(t)
        r_k     = q_d^T W_r z_k / √d_lm
        γ       = softmax([r_focus, r_ctx])
        h_read  = γ_focus · z_focus + γ_ctx · z_ctx

    Gated residual update:
        g       = σ(W_g [h ; h_read])            (gate sees both h and h_read)
        h'      = h + g ⊙ W_o h_read

    Transparency at Step 0:
        - v_proj.weight  : gain=0.02  → V ≈ 0  → z_slots ≈ 0
        - out_proj.weight: gain=0.02  → W_o h_read ≈ 0²  (double attenuation)
        - gate.weight/bias: zeros_   → g=0.5, h'≈h ✓

    Interface
    ---------
    forward(x_roi, hs_roi, text_summary=None, return_aux=False)
        x_roi        : (N, U, d_vis)   pre-merge ROI patch features
        hs_roi       : (N, d_lm)       LM hidden states at ROI token positions
        text_summary : (N, d_lm)|None  mean-pooled instruction token embeddings
        return_aux   : bool            if True, returns (updated_hs_roi, aux_dict)
    Returns:
        updated_hs_roi : (N, d_lm)
        aux (optional) : dict with slot_attn, z_slots, z_focus, z_ctx,
                         read_attn, h_read, log_prior, scores_prior
    """

    uses_text_summary = True

    def __init__(
        self,
        d_vis: int,
        d_lm: int,
        d_head: int = 256,
        dropout: float = 0.0,
        use_hs_roi: bool = True,
    ) -> None:
        super().__init__()
        self.d_vis  = d_vis
        self.d_lm   = d_lm
        self.d_head = d_head
        self.use_hs_roi = use_hs_roi

        self.norm_vis = nn.LayerNorm(d_vis)
        self.score    = nn.Linear(d_vis, 1,     bias=False)
        self.k_proj   = nn.Linear(d_vis, d_head, bias=False)
        self.v_proj   = nn.Linear(d_vis, d_lm,  bias=True)

        self.norm_hs  = nn.LayerNorm(d_lm)
        self.norm_txt = nn.LayerNorm(d_lm)
        self.q_proj_h = nn.Linear(d_lm, d_head, bias=False)
        self.q_proj_t = nn.Linear(d_lm, d_head, bias=False)

        self.slot_embed   = nn.Parameter(torch.randn(2, d_head) * 0.02)
        self.slot_beta_raw = nn.Parameter(torch.full((2,), -0.4337))

        self.decision_q_h  = nn.Linear(d_lm, d_lm, bias=False)
        self.decision_q_t  = nn.Linear(d_lm, d_lm, bias=False)
        self.slot_read_proj = nn.Linear(d_lm, d_lm, bias=False)

        self.out_proj = nn.Linear(d_lm, d_lm, bias=True)
        self.gate     = nn.Linear(d_lm * 2, d_lm, bias=True)
        self.dropout  = nn.Dropout(dropout)

        self.reset_special_inits()

    def reset_special_inits(self) -> None:
        """Restore near-zero / zero inits after HF _init_weights override."""

        nn.init.zeros_(self.score.weight)

        nn.init.xavier_normal_(self.k_proj.weight)
        nn.init.xavier_normal_(self.q_proj_h.weight)
        nn.init.xavier_normal_(self.q_proj_t.weight)

        nn.init.xavier_normal_(self.decision_q_h.weight)
        nn.init.xavier_normal_(self.decision_q_t.weight)
        nn.init.xavier_normal_(self.slot_read_proj.weight)

        nn.init.xavier_normal_(self.v_proj.weight, gain=0.1)
        if self.v_proj.bias is not None:
            nn.init.zeros_(self.v_proj.bias)

        nn.init.xavier_normal_(self.out_proj.weight, gain=0.1)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

        nn.init.normal_(self.slot_embed, std=0.02)

        with torch.no_grad():
            self.slot_beta_raw.fill_(-0.4337)

    def _base_query(
        self,
        hs_roi: torch.Tensor,
        text_summary: Optional[torch.Tensor],
        q_h: nn.Linear,
        q_t: nn.Linear,
    ) -> torch.Tensor:
        """Shared dual-source query builder.
        use_hs_roi=True : q = W_h·LN(hs_roi) + W_t·LN(text_summary)
        use_hs_roi=False: q = W_t·LN(text_summary)  (ablation: text-only anchor)
        """
        if self.use_hs_roi:
            q = q_h(self.norm_hs(hs_roi))
        else:
            d_out = q_h.out_features
            q = torch.zeros(hs_roi.shape[0], d_out,
                            device=hs_roi.device, dtype=hs_roi.dtype)
        if text_summary is not None:
            q = q + q_t(self.norm_txt(text_summary))
        return q

    def forward(
        self,
        x: torch.Tensor,
        hs_roi: torch.Tensor,
        text_summary: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        """
        x           : (N, U, d_vis)
        hs_roi      : (N, d_lm)
        text_summary: (N, d_lm) or None
        return_aux  : if True returns (updated_hs_roi, aux_dict)
        """
        x_norm = self.norm_vis(x)

        scores    = self.score(x_norm).squeeze(-1)
        log_prior = F.log_softmax(scores, dim=-1)

        q_base = self._base_query(hs_roi, text_summary, self.q_proj_h, self.q_proj_t)

        q_slots = q_base.unsqueeze(1) + self.slot_embed.unsqueeze(0)

        K = self.k_proj(x_norm)
        V = self.v_proj(x_norm)

        scale       = self.d_head ** -0.5
        attn_logits = torch.einsum("nkd,nud->nku", q_slots, K) * scale

        beta        = F.softplus(self.slot_beta_raw).view(1, 2, 1)
        attn_logits = attn_logits + beta * log_prior.unsqueeze(1)

        slot_attn = F.softmax(attn_logits, dim=-1)

        z_slots = torch.einsum("nku,nud->nkd", slot_attn, V)
        z_focus = z_slots[:, 0, :]
        z_ctx   = z_slots[:, 1, :]

        q_dec = self._base_query(hs_roi, text_summary, self.decision_q_h, self.decision_q_t)

        slot_keys  = self.slot_read_proj(z_slots)
        read_scale = math.sqrt(self.d_lm)

        read_logits = torch.einsum("nd,nkd->nk", q_dec, slot_keys) / read_scale
        read_attn   = F.softmax(read_logits, dim=-1)

        h_read = torch.einsum("nk,nkd->nd", read_attn, z_slots)
        h_read = self.dropout(h_read)

        gate_in  = torch.cat([hs_roi, h_read], dim=-1)
        gate     = torch.sigmoid(self.gate(gate_in))
        projected = self.out_proj(h_read)
        updated_hs_roi = hs_roi + gate * projected

        if return_aux:
            aux: Dict[str, torch.Tensor] = {
                "slot_attn":    slot_attn,
                "z_slots":      z_slots,
                "z_focus":      z_focus,
                "z_ctx":        z_ctx,
                "read_attn":    read_attn,
                "h_read":       h_read,
                "log_prior":    log_prior,
                "scores_prior": scores,
            }
            return updated_hs_roi, aux

        return updated_hs_roi

def dual_slot_separation_loss(
    z_focus: torch.Tensor,
    z_ctx: torch.Tensor,
) -> torch.Tensor:
    """
    Encourage the two latent evidence slots to encode different information.

    Penalises the cosine similarity between the two slot vectors so that
    focus and context slots do not collapse onto the same representation.

    ── Why stop-gradient normalization? ────────────────────────────────────────
    The naive `(cos²).mean()` loss has ZERO gradient when slots are already
    collapsed (cos ≈ 1).  Proof:

        cos = (normalize(z_f) · normalize(z_c))
        ∂cos/∂z_focus = (I − z_fn z_fn^T) z_cn / |z_focus|
        At z_focus = z_ctx = u:  = (I − u u^T) u / |u| = 0

    This means the loss is completely ineffective at the worst-case scenario
    (full slot collapse), regardless of the loss weight.

    Fix: stop-gradient on the normalised target direction.  Each slot receives
    a gradient pointing AWAY from the other slot's current (fixed) direction:

        z_c_sg = normalize(z_ctx.detach())   ← fixed target, no grad
        ∂(z_focus · z_c_sg)/∂z_focus = z_c_sg  ← non-zero at cos=1 ✓

    The loss value is identical to the cosine similarity (≈ cos when vectors
    have unit magnitude), so the monitoring signal is unchanged.

    Args:
        z_focus : (N, D)  focus-slot vector (any magnitude)
        z_ctx   : (N, D)  context-slot vector (any magnitude)

    Returns:
        scalar loss (mean over batch); range ≈ [−1, 1]; minimise toward −1
        (orthogonal / anti-parallel slots).

    Recommended weight: λ_sep ≈ 0.05 – 0.2
    """
    z_c_sg = F.normalize(z_ctx.detach(),   dim=-1)
    z_f_sg = F.normalize(z_focus.detach(), dim=-1)

    sim_f = (z_focus * z_c_sg).sum(dim=-1)
    sim_c = (z_ctx   * z_f_sg).sum(dim=-1)
    return ((sim_f + sim_c) / 2).mean()

def dual_slot_attention_overlap_loss(slot_attn: torch.Tensor) -> torch.Tensor:
    """
    Penalise heavy overlap between focus and context attention distributions.

    Uses the inner product Σ_i a_focus,i · a_ctx,i  (≥0 since probabilities)
    as a patch-level overlap measure.

    Args:
        slot_attn : (N, 2, U)  softmax attention weights for the two slots

    Returns:
        scalar loss (mean over batch)

    Note:
        This is a softer constraint than dual_slot_separation_loss.
        The two losses capture different aspects: slot vector similarity vs.
        attention distribution overlap.  Use at most one in a first ablation.
    """
    a_focus = slot_attn[:, 0, :]
    a_ctx   = slot_attn[:, 1, :]
    return (a_focus * a_ctx).sum(dim=-1).mean()

@dataclass
class DualSlotState:
    """
    Cross-layer latent visual workspace carried between decoder insertion points.

    The IterativeDualSlotROIAdapter passes this object out and expects it back
    at the next insertion layer.  The caller (hook / model wrapper) owns the
    lifetime of this object for each forward pass.

    Fields
    ------
    z_slots  : (N, 2, d_slot)  — current dual-slot latent evidence.
    log_prior: (N, U)          — visual-only patch prior, computed once at
                                 step=0 and reused to avoid redundant work.
    step     : int             — number of completed refinement steps.

    Usage pattern
    -------------
        state: Optional[DualSlotState] = None
        for adapter in adapters:
            h_roi, state = adapter(x_roi, h_roi, state, text_summary)
    """
    z_slots  : torch.Tensor
    log_prior: torch.Tensor
    step     : int = 0

    def evolve(self, new_z_slots: torch.Tensor) -> "DualSlotState":
        """Return a new state with updated slots and incremented step."""
        return DualSlotState(
            z_slots=new_z_slots,
            log_prior=self.log_prior,
            step=self.step + 1,
        )

class IterativeDualSlotROIAdapter(nn.Module):
    """
    Iterative Dual-Slot ROI Adapter — the solid implicit think-with-images design.

    Architectural contract
    ----------------------
    Unlike PriorCorrectedDualSlotROIAdapter (single-shot), every insertion of
    this adapter receives a DualSlotState from the *previous* insertion and
    emits an updated one.  Across K decoder layers the slot state Z evolves:

        step 0  (h^l0,  X_roi, Z^0=z_init) → Z^1 → h^l0+1
        step 1  (h^l1,  X_roi, Z^1)        → Z^2 → h^l1+1
        step 2  (h^l2,  X_roi, Z^2)        → Z^3 → h^l2+1

    The same ROI patches are consulted K times, but the query changes because
    (a) the decoder hidden state has evolved and (b) the previous slot state
    tells each slot "what you already hold — what should you look for next?"

    Five solid design choices
    -------------------------
    1. Prev-slot-conditioned query
           q_k^(l) = W_h LN(h) + W_t LN(t) + W_z LN(z_k^(l-1)) + e_k
       The slot's own previous content steers what it attends to next.
       This is the mechanism that makes each step genuinely refine, not re-read.

    2. GRU-style gated slot update
           z_new_k = Σ_i a_{k,i} V_i
           g_k     = σ(W_g [z_prev_k ; z_new_k])      bias init → −2 (conservative)
           z_k^(l) = (1−g_k) ⊙ z_prev_k + g_k ⊙ z_new_k
       The gate decides how much new evidence to incorporate.
       Early training: g≈0.12 → slots barely update (safe).
       Later: gate opens as v_proj learns to produce meaningful content.

    3. Visual prior cached in DualSlotState
       Computed once at step 0, reused at all subsequent steps.
       Saves a norm+linear per layer; gradients still flow through the cached
       tensor back to score.weight.

    4. Cross-attention slot readout
           Q = W_rq LN(h)       : (N, 1, d_head)
           K = W_rk LN(z_slots) : (N, 2, d_head)
           V = W_rv LN(z_slots) : (N, 2, d_lm)
           h_read = softmax(QKᵀ/√d) @ V   : (N, d_lm)
       h attends over the 2-slot sequence; the attention weights reveal which
       slot the decoder currently considers more decision-relevant.

    5. Bottleneck gate conditioned on [h ; h_read]
           gate = σ( MLP([h ; h_read]) )   MLP: 2·d_lm → d_head → d_lm
       Gate can assess the quality of the incoming visual evidence and opens
       or closes per LM dimension.  Bottleneck keeps parameter count manageable.

    Transparency at Step 0 (triple path)
    ------------------------------------
        v_proj.weight    gain=0.02 → z_new ≈ 0
        update gate bias     = −2  → g ≈ 0.12 → z_updated ≈ 0 (z_init=0)
        read_v.weight    gain=0.02 → h_read ≈ 0
        gate_mlp[-1].weight  zeros → gate_out ≈ 0 → g ≈ 0.5
        → h' = h + 0.5 · out_proj(0) ≈ h  ✓

    Interface
    ---------
    forward(x, hs_roi, state=None, text_summary=None, return_aux=False)
        x           : (N, U, d_vis)
        hs_roi      : (N, d_lm)
        state       : DualSlotState | None  (None initialises a fresh state)
        text_summary: (N, d_lm) | None
        return_aux  : if True, returns a 3rd aux dict

    Returns
        (updated_hs_roi, new_state)
        or (updated_hs_roi, new_state, aux)  when return_aux=True

    Weight sharing
    --------------
    Use make_iterative_adapters(n_layers, ..., tie_weights=True) to create K
    adapter handles that share parameters — recurrent "visual thinking step".
    """

    uses_text_summary = True

    def __init__(
        self,
        d_vis: int,
        d_lm: int,
        d_slot: int = 512,
        d_head: int = 256,
        dropout: float = 0.0,
        use_hs_roi: bool = True,
    ) -> None:
        super().__init__()
        self.d_vis  = d_vis
        self.d_lm   = d_lm
        self.d_slot = d_slot
        self.d_head = d_head
        self.use_hs_roi = use_hs_roi

        self.norm_vis  = nn.LayerNorm(d_vis)
        self.score     = nn.Linear(d_vis, 1,     bias=False)
        self.k_proj    = nn.Linear(d_vis, d_head, bias=False)
        self.v_proj    = nn.Linear(d_vis, d_slot, bias=True)

        self.norm_hs   = nn.LayerNorm(d_lm)
        self.norm_txt  = nn.LayerNorm(d_lm)
        self.q_proj_h  = nn.Linear(d_lm,   d_head, bias=False)
        self.q_proj_t  = nn.Linear(d_lm,   d_head, bias=False)

        self.norm_slot = nn.LayerNorm(d_slot)
        self.q_proj_z  = nn.Linear(d_slot, d_head, bias=False)

        self.slot_embed    = nn.Parameter(torch.randn(2, d_head) * 0.02)
        self.slot_beta_raw = nn.Parameter(torch.full((2,), -0.4337))

        self.update_gate_proj = nn.Linear(d_slot * 2, d_slot, bias=True)

        self.z_init = nn.Parameter(torch.zeros(2, d_slot))

        self.read_q = nn.Linear(d_lm,   d_head, bias=False)
        self.read_k = nn.Linear(d_slot, d_head, bias=False)
        self.read_v = nn.Linear(d_slot, d_lm,   bias=True)

        self.gate_mlp = nn.Sequential(
            nn.Linear(d_lm * 2, d_head, bias=True),
            nn.SiLU(),
            nn.Linear(d_head, d_lm, bias=True),
        )
        self.out_proj = nn.Linear(d_lm, d_lm, bias=True)
        self.dropout  = nn.Dropout(dropout)

        self.reset_special_inits()

    def reset_special_inits(self) -> None:
        """Restore near-zero / zero inits after HF _init_weights override."""

        nn.init.zeros_(self.score.weight)

        for proj in (self.k_proj, self.q_proj_h, self.q_proj_t, self.q_proj_z,
                     self.read_q, self.read_k):
            nn.init.xavier_normal_(proj.weight)

        nn.init.xavier_normal_(self.v_proj.weight, gain=0.02)
        nn.init.zeros_(self.v_proj.bias)

        nn.init.zeros_(self.update_gate_proj.weight)
        nn.init.constant_(self.update_gate_proj.bias, -1.0)

        nn.init.xavier_normal_(self.read_v.weight, gain=0.02)
        nn.init.zeros_(self.read_v.bias)

        nn.init.xavier_normal_(self.out_proj.weight, gain=0.02)
        nn.init.zeros_(self.out_proj.bias)

        nn.init.xavier_normal_(self.gate_mlp[0].weight)
        nn.init.zeros_(self.gate_mlp[0].bias)
        nn.init.xavier_normal_(self.gate_mlp[-1].weight, gain=0.02)
        nn.init.zeros_(self.gate_mlp[-1].bias)

        with torch.no_grad():
            nn.init.orthogonal_(self.slot_embed)
            self.slot_embed.data.mul_(0.5)

        with torch.no_grad():
            self.slot_beta_raw.fill_(-0.4337)

        with torch.no_grad():
            nn.init.orthogonal_(self.z_init)
            self.z_init.data.mul_(0.01)

    def _build_init_state(self, x_norm: torch.Tensor) -> DualSlotState:
        """
        Build the initial DualSlotState when state=None is passed.
        Computes the visual prior (once) and expands z_init to batch size.
        """
        N = x_norm.shape[0]
        scores    = self.score(x_norm).squeeze(-1)
        log_prior = F.log_softmax(scores, dim=-1)
        z_slots   = self.z_init.unsqueeze(0).expand(N, -1, -1).contiguous()
        return DualSlotState(z_slots=z_slots, log_prior=log_prior, step=0)

    def forward(
        self,
        x: torch.Tensor,
        hs_roi: torch.Tensor,
        state: Optional[DualSlotState] = None,
        text_summary: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        """
        x           : (N, U, d_vis)
        hs_roi      : (N, d_lm)
        state       : DualSlotState | None  (None → first step, initialises state)
        text_summary: (N, d_lm) | None
        return_aux  : bool

        Returns
        -------
        (updated_hs_roi, new_state)
        or (updated_hs_roi, new_state, aux_dict)  when return_aux=True
        """
        x_norm = self.norm_vis(x)

        if state is None:
            state = self._build_init_state(x_norm)

        z_prev    = state.z_slots
        log_prior = state.log_prior

        h_norm = self.norm_hs(hs_roi)

        if self.use_hs_roi:
            q_base = self.q_proj_h(h_norm)
        else:
            q_base = torch.zeros(hs_roi.shape[0], self.d_head,
                                 device=hs_roi.device, dtype=hs_roi.dtype)
        if text_summary is not None:
            q_base = q_base + self.q_proj_t(self.norm_txt(text_summary))

        z_query  = self.q_proj_z(self.norm_slot(z_prev))

        q_slots = (q_base.unsqueeze(1)
                   + z_query
                   + self.slot_embed.unsqueeze(0))

        K = self.k_proj(x_norm)
        V = self.v_proj(x_norm)

        scale       = self.d_head ** -0.5
        attn_logits = torch.einsum("nkd,nud->nku", q_slots, K) * scale

        beta        = F.softplus(self.slot_beta_raw).view(1, 2, 1)
        attn_logits = attn_logits + beta * log_prior.unsqueeze(1)

        slot_attn = F.softmax(attn_logits, dim=-1)

        z_new = torch.einsum("nku,nud->nkd", slot_attn, V)

        gate_in     = torch.cat([z_prev, z_new], dim=-1)
        update_gate = torch.sigmoid(
            self.update_gate_proj(gate_in)
        )
        z_updated = (1.0 - update_gate) * z_prev + update_gate * z_new

        Q_r = self.read_q(h_norm).unsqueeze(1)

        z_norm  = self.norm_slot(z_updated)
        K_r     = self.read_k(z_norm)
        V_r     = self.read_v(z_norm)

        read_attn = F.softmax(
            torch.bmm(Q_r, K_r.transpose(1, 2)) * (self.d_head ** -0.5),
            dim=-1,
        )
        h_read = torch.bmm(read_attn, V_r).squeeze(1)
        h_read = self.dropout(h_read)

        gate_out  = torch.sigmoid(
            self.gate_mlp(torch.cat([hs_roi, h_read], dim=-1))
        )
        projected     = self.out_proj(h_read)
        updated_hs    = hs_roi + gate_out * projected

        new_state = state.evolve(z_updated)

        if return_aux:
            z_query_sep     = self.q_proj_z(self.norm_slot(z_prev.detach()))
            q_slots_sep     = (q_base.unsqueeze(1)
                               + z_query_sep
                               + self.slot_embed.unsqueeze(0))
            attn_logits_sep = torch.einsum("nkd,nud->nku", q_slots_sep, K) * scale
            attn_logits_sep = attn_logits_sep + beta * log_prior.unsqueeze(1)
            slot_attn_sep   = F.softmax(attn_logits_sep, dim=-1)

            aux: Dict[str, object] = {
                "slot_attn":     slot_attn,
                "slot_attn_sep": slot_attn_sep,
                "z_prev":        z_prev,
                "z_new":         z_new,
                "z_updated":     z_updated,
                "update_gate":   update_gate,
                "read_attn":     read_attn.squeeze(1),
                "h_read":        h_read,
                "log_prior":     log_prior,
                "step":          state.step,
            }
            return updated_hs, new_state, aux

        return updated_hs, new_state

def make_iterative_adapters(
    n_layers: int,
    d_vis: int,
    d_lm: int,
    d_slot: int = 512,
    d_head: int = 256,
    dropout: float = 0.0,
    tie_weights: bool = True,
) -> nn.ModuleList:
    """
    Create n_layers IterativeDualSlotROIAdapter handles for insertion at
    n_layers specific decoder layers.

    tie_weights=True  (recommended for first experiments)
    -------------------------------------------------------
    All n_layers handles point to the SAME underlying module.
    Parameters are shared — equivalent to running the same "visual thinking
    step" function K times with an evolving state.  This is the Universal
    Transformer / recurrent interpretation.
    Fewer parameters; stronger inductive bias toward iterative refinement.

    tie_weights=False
    -----------------
    Each insertion point gets its own independent adapter.
    Per-layer specialisation is possible (e.g. layer 16 → coarse ROI focus,
    layer 24 → fine-grained disambiguation).
    Recommended only when n_layers ≤ 3 and you have enough training data.

    Typical usage (tie_weights=True, n_layers=3)
    --------------------------------------------
        adapters = make_iterative_adapters(3, d_vis=1280, d_lm=4096)

        self.roi_adapters = adapters

        state: Optional[DualSlotState] = None
        for adapter in self.roi_adapters:
            h_roi, state = adapter(x_roi, h_roi, state, text_summary)
        hidden_states[roi_indices] = h_roi

    Args
    ----
    n_layers    : how many decoder layers to insert the adapter at
    d_vis       : visual patch feature dim  (e.g. 1280 for Qwen-VL)
    d_lm        : LM hidden dim             (e.g. 4096)
    d_slot      : slot bottleneck dim       (default 512)
    d_head      : attention head dim        (default 256)
    dropout     : dropout rate
    tie_weights : share parameters across all n_layers instances

    Returns
    -------
    nn.ModuleList of length n_layers
    """
    base = IterativeDualSlotROIAdapter(d_vis, d_lm, d_slot, d_head, dropout)
    if tie_weights:
        return nn.ModuleList([base] * n_layers)

    modules = [base]
    for _ in range(n_layers - 1):
        modules.append(
            IterativeDualSlotROIAdapter(d_vis, d_lm, d_slot, d_head, dropout)
        )
    return nn.ModuleList(modules)
