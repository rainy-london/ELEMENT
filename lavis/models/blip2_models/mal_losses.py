import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_robust_contrastive_loss(
    query_features,
    target_features,
    tau=0.07,
    reduction="mean",
    eps=1e-7,
):
    """Negative-sample-oriented Robust Contrastive Learning loss L_robust."""
    bs = query_features.size(0)
    device = query_features.device

    if query_features.ndim == 4 and target_features.ndim == 3:
        q_flat = query_features.squeeze(1).squeeze(1).float()
        t_fp32 = target_features.float()
        sim_all = torch.einsum("id,jdq->ijq", q_flat, t_fp32)
        sim_matrix, _ = sim_all.max(dim=-1)
    else:
        q_norm = F.normalize(query_features.float(), dim=-1)
        t_norm = F.normalize(target_features.float(), dim=-1)
        sim_matrix = torch.matmul(q_norm, t_norm.T)

    probs = F.softmax(sim_matrix / tau, dim=1)
    probs = torch.clamp(probs, min=eps, max=1.0 - eps)

    mask = torch.ones((bs, bs), dtype=probs.dtype, device=device)
    mask.fill_diagonal_(0.0)

    per_triplet_loss = -((1.0 - probs).log() * mask).sum(dim=1)

    if reduction == "none":
        return per_triplet_loss
    if reduction == "mean":
        return per_triplet_loss.mean()
    if reduction == "sum":
        return per_triplet_loss.sum()
    raise ValueError(f"Unsupported reduction: {reduction}")


def compute_robust_centroid_triplet_loss(
    query_features,
    target_features,
    reference_features,
    chn_features_list,
    context_prototypes,
    clean_mask,
    omega=0.3,
    margin=0.2,
):
    """Robust Centroid Triplet Loss L_hard using synthetic negatives on clean triplets."""
    device = query_features.device
    batch_size = query_features.shape[0]

    if not clean_mask.any():
        return torch.tensor(0.0, device=device, dtype=torch.float32)

    q_norm = F.normalize(query_features.float(), dim=-1)
    t_norm = F.normalize(target_features.float(), dim=-1)
    ref_norm = F.normalize(reference_features.float(), dim=-1)
    prototypes_norm = F.normalize(context_prototypes.float(), dim=-1)

    total_loss = torch.tensor(0.0, device=device, dtype=torch.float32)
    valid_count = 0

    for i in range(batch_size):
        if not clean_mask[i]:
            continue
        if i >= len(chn_features_list) or chn_features_list[i].numel() == 0:
            continue

        chn_centroid = chn_features_list[i].to(device=device, dtype=torch.float32).mean(dim=0)
        chn_centroid_norm = F.normalize(chn_centroid, dim=-1)

        with torch.no_grad():
            proto_sims = torch.matmul(ref_norm[i : i + 1], prototypes_norm.T).squeeze(0)
            nearest_idx = int(proto_sims.argmax().item())

        c_ctx_norm = prototypes_norm[nearest_idx]
        f_syn = F.normalize(c_ctx_norm + omega * (chn_centroid_norm - c_ctx_norm), dim=-1)

        pos_sim = torch.dot(q_norm[i], t_norm[i])
        neg_sim = torch.dot(q_norm[i], f_syn)
        loss_i = F.relu(margin + neg_sim - pos_sim)

        total_loss = total_loss + loss_i
        valid_count += 1

    if valid_count == 0:
        return torch.tensor(0.0, device=device, dtype=torch.float32)

    return total_loss / float(valid_count)


def compute_semantic_alignment_loss(delta_m, delta_v, mfp_mask, clean_mask):
    """MFP-gated semantic trajectory alignment loss L_align."""
    device = delta_m.device
    valid_mask = clean_mask.bool().to(device) & mfp_mask.bool().to(device)
    if not valid_mask.any():
        return torch.tensor(0.0, device=device, dtype=torch.float32)

    cos_sim = F.cosine_similarity(
        delta_m[valid_mask].float(), delta_v[valid_mask].float(), dim=-1
    )
    return (1.0 - cos_sim).mean()


class MALLoss(nn.Module):
    """Multi-objective Adaptive Learning loss: L_robust + alpha * L_hard + beta * L_align."""

    def __init__(self, alpha=0.5, beta=0.5, omega=0.3, margin=0.2, tau=0.07):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.omega = omega
        self.margin = margin
        self.tau = tau

    def forward(
        self,
        query_features,
        target_features_tokens,
        target_features_pooled,
        reference_features=None,
        chn_features_list=None,
        context_prototypes=None,
        delta_m=None,
        delta_v=None,
        clean_mask=None,
        mfp_mask=None,
    ):
        device = query_features.device
        loss_robust = compute_robust_contrastive_loss(
            query_features=query_features.unsqueeze(1).unsqueeze(1),
            target_features=target_features_tokens,
            tau=self.tau,
            reduction="mean",
        )

        if (
            clean_mask is not None
            and reference_features is not None
            and chn_features_list is not None
            and context_prototypes is not None
        ):
            loss_hard = compute_robust_centroid_triplet_loss(
                query_features=query_features,
                target_features=target_features_pooled,
                reference_features=reference_features,
                chn_features_list=chn_features_list,
                context_prototypes=context_prototypes,
                clean_mask=clean_mask,
                omega=self.omega,
                margin=self.margin,
            )
        else:
            loss_hard = torch.tensor(0.0, device=device, dtype=torch.float32)

        if (
            clean_mask is not None
            and mfp_mask is not None
            and delta_m is not None
            and delta_v is not None
        ):
            loss_align = compute_semantic_alignment_loss(
                delta_m=delta_m,
                delta_v=delta_v,
                mfp_mask=mfp_mask,
                clean_mask=clean_mask,
            )
        else:
            loss_align = torch.tensor(0.0, device=device, dtype=torch.float32)

        loss_total = loss_robust + self.alpha * loss_hard + self.beta * loss_align
        return {
            "loss_robust": loss_robust,
            "loss_hard": loss_hard,
            "loss_align": loss_align,
            "loss_total": loss_total,
        }
