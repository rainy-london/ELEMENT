import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.mixture import GaussianMixture

logger = logging.getLogger(__name__)


class ContextPrototypeBank(nn.Module):
    """Learnable context prototype bank C in R^{Z x D}."""

    def __init__(self, num_prototypes=64, feature_dim=256):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.feature_dim = feature_dim

        self.prototypes = nn.Embedding(num_prototypes, feature_dim)
        nn.init.normal_(self.prototypes.weight, mean=0.0, std=0.02)

    def compute_distribution(self, features, tau_ctx=0.1):
        features_norm = F.normalize(features.float(), dim=-1)
        prototypes_norm = F.normalize(self.prototypes.weight.float(), dim=-1)
        logits = torch.matmul(features_norm, prototypes_norm.T) / tau_ctx
        return F.softmax(logits, dim=-1)


class SimilarityDistributionMemory:
    """Memory bank M storing detached context distributions and visual features."""

    def __init__(self):
        self.memory = None
        self.feature_memory = None
        self.image_to_idx = {}
        self.idx_to_image = {}
        self.num_prototypes = None
        self.feature_dim = None

    def initialize(self, unique_images, num_prototypes, feature_dim, device):
        n_images = len(unique_images)
        self.num_prototypes = num_prototypes
        self.feature_dim = feature_dim

        self.memory = torch.full(
            (n_images, num_prototypes), 1.0 / num_prototypes, device=device, dtype=torch.float32
        )
        self.feature_memory = torch.zeros(n_images, feature_dim, device=device, dtype=torch.float32)
        self.image_to_idx = {path: idx for idx, path in enumerate(unique_images)}
        self.idx_to_image = {idx: path for idx, path in enumerate(unique_images)}

        logger.info(
            "Initialized similarity distribution memory: %d unique images, Z=%d prototypes, D=%d",
            n_images,
            num_prototypes,
            feature_dim,
        )

    def update(self, image_paths, distributions, features=None):
        if self.memory is None:
            raise RuntimeError("SimilarityDistributionMemory is not initialized.")

        dedup_map = {}
        for pos, path in enumerate(image_paths):
            mem_idx = self.image_to_idx.get(path)
            if mem_idx is not None:
                dedup_map[mem_idx] = pos

        if not dedup_map:
            return

        mem_indices = list(dedup_map.keys())
        src_positions = list(dedup_map.values())

        index_tensor = torch.tensor(mem_indices, dtype=torch.long, device=self.memory.device)
        pos_tensor = torch.tensor(src_positions, dtype=torch.long, device=distributions.device)

        updated_dists = distributions.detach().index_select(0, pos_tensor).to(
            device=self.memory.device, dtype=self.memory.dtype
        )
        self.memory[index_tensor] = updated_dists

        if features is not None and self.feature_memory is not None:
            pos_feat = torch.tensor(src_positions, dtype=torch.long, device=features.device)
            updated_feats = features.detach().index_select(0, pos_feat).to(
                device=self.feature_memory.device, dtype=self.feature_memory.dtype
            )
            self.feature_memory[index_tensor] = updated_feats

    def get_distributions(self, image_paths):
        if self.memory is None:
            raise RuntimeError("SimilarityDistributionMemory is not initialized.")
        indices = [self.image_to_idx[p] for p in image_paths if p in self.image_to_idx]
        if not indices:
            return torch.zeros(0, self.num_prototypes, device=self.memory.device)
        return self.memory[indices]

    def get_features_by_indices(self, indices):
        if self.feature_memory is None:
            raise RuntimeError("Feature memory is not initialized.")
        if indices.numel() == 0:
            return torch.zeros(0, self.feature_dim, device=self.feature_memory.device)
        return self.feature_memory[indices.to(self.feature_memory.device)]


class TripletCredibilityAssessment:
    """Two-component GMM over per-triplet robust losses for clean sample selection."""

    def __init__(self, threshold=0.5, random_state=42):
        self.threshold = threshold
        self.random_state = random_state
        self.gmm = None

    def fit_gmm(self, losses):
        losses = np.asarray(losses, dtype=np.float64)
        losses_min = losses.min()
        losses_max = losses.max()

        if losses_max - losses_min < 1e-8:
            logger.warning("Degenerate loss distribution; marking all samples clean.")
            return torch.ones(len(losses), dtype=torch.long)

        losses_norm = ((losses - losses_min) / (losses_max - losses_min)).reshape(-1, 1)

        self.gmm = GaussianMixture(
            n_components=2,
            max_iter=10,
            tol=1e-2,
            reg_covar=5e-4,
            random_state=self.random_state,
        )
        self.gmm.fit(losses_norm)

        clean_component_idx = int(self.gmm.means_.argmin())
        clean_probs = self.gmm.predict_proba(losses_norm)[:, clean_component_idx]
        indicators = (clean_probs > self.threshold).astype(np.int64)

        n_clean = int(indicators.sum())
        n_total = len(indicators)
        logger.info(
            "GMM selection: %d/%d clean (%.1f%%), component means=%s",
            n_clean,
            n_total,
            100.0 * n_clean / max(n_total, 1),
            np.round(self.gmm.means_.flatten(), 4).tolist(),
        )
        return torch.tensor(indicators, dtype=torch.long)


class GatedContextMiner:
    """KL-divergence mining for Context Hard Negatives (CHNs) and MFPs."""

    @staticmethod
    def _stabilize_probs(p, eps=1e-8):
        p_safe = p.float() + eps
        return p_safe / p_safe.sum(dim=-1, keepdim=True)

    @classmethod
    def compute_kl_divergence(cls, p, q, eps=1e-8):
        p_safe = cls._stabilize_probs(p, eps=eps)
        q_safe = cls._stabilize_probs(q, eps=eps)
        return (p_safe * (p_safe.log() - q_safe.log())).sum(dim=-1)

    @classmethod
    def compute_pairwise_kl(cls, queries, memory_bank, eps=1e-8):
        p = cls._stabilize_probs(queries, eps=eps)
        q = cls._stabilize_probs(memory_bank, eps=eps)
        p_entropy = (p * p.log()).sum(dim=-1, keepdim=True)
        cross_term = torch.matmul(p, q.log().T)
        return (p_entropy - cross_term).clamp(min=0.0)

    def mine_chns(self, ref_dist, memory_bank, exclude_indices, top_k=8):
        n_images = memory_bank.shape[0]
        kl_divs = self.compute_pairwise_kl(ref_dist.unsqueeze(0), memory_bank).squeeze(0)

        if exclude_indices:
            kl_divs = kl_divs.clone()
            kl_divs[exclude_indices] = float("inf")

        available = n_images - len(set(exclude_indices))
        if available <= 0:
            return torch.empty(0, dtype=torch.long, device=memory_bank.device)

        k = min(top_k, available)
        return torch.topk(kl_divs, k=k, largest=False).indices

    def identify_mfp(self, ref_dist, target_dist, threshold=0.5):
        kl_div = self.compute_kl_divergence(ref_dist, target_dist)
        return kl_div > threshold


class DMDModule(nn.Module):
    """Distribution-based Metric Disentanglement (training-only module)."""

    def __init__(
        self,
        num_prototypes=64,
        feature_dim=256,
        tau_ctx=0.1,
        gmm_threshold=0.5,
        mfp_threshold=0.5,
    ):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.feature_dim = feature_dim
        self.tau_ctx = tau_ctx
        self.mfp_threshold = mfp_threshold

        self.context_prototypes = ContextPrototypeBank(
            num_prototypes=num_prototypes,
            feature_dim=feature_dim,
        )
        self.sim_memory = SimilarityDistributionMemory()
        self.tca = TripletCredibilityAssessment(threshold=gmm_threshold)
        self.context_miner = GatedContextMiner()

    def initialize_memory(self, unique_images, device=None):
        if device is None:
            device = self.context_prototypes.prototypes.weight.device
        self.sim_memory.initialize(
            unique_images=unique_images,
            num_prototypes=self.num_prototypes,
            feature_dim=self.feature_dim,
            device=device,
        )

    def compute_context_distributions(self, features, tau_ctx=None):
        temperature = self.tau_ctx if tau_ctx is None else tau_ctx
        return self.context_prototypes.compute_distribution(features, tau_ctx=temperature)

    def update_memory(self, image_paths, distributions, features=None):
        self.sim_memory.update(image_paths, distributions, features=features)

    @torch.no_grad()
    def mine_chns_batch(self, ref_dists, ref_paths, target_paths, clean_mask, top_k=8):
        bs = len(ref_dists)
        device = self.sim_memory.memory.device
        chn_indices_list = [
            torch.empty(0, dtype=torch.long, device=device) for _ in range(bs)
        ]

        clean_positions = torch.where(clean_mask.bool())[0].tolist()
        if not clean_positions or self.sim_memory.memory is None:
            return chn_indices_list

        n_images = self.sim_memory.memory.shape[0]
        if n_images <= 2:
            return chn_indices_list

        clean_ref_dists = ref_dists[clean_positions].to(device)
        kl_matrix = self.context_miner.compute_pairwise_kl(clean_ref_dists, self.sim_memory.memory)

        # exclude ref and target from candidate pool
        for row_idx, batch_i in enumerate(clean_positions):
            if batch_i < len(ref_paths):
                r_idx = self.sim_memory.image_to_idx.get(ref_paths[batch_i])
                if r_idx is not None:
                    kl_matrix[row_idx, r_idx] = float("inf")
            if batch_i < len(target_paths):
                t_idx = self.sim_memory.image_to_idx.get(target_paths[batch_i])
                if t_idx is not None:
                    kl_matrix[row_idx, t_idx] = float("inf")

        k = min(top_k, max(n_images - 2, 1))
        topk_indices = torch.topk(kl_matrix, k=k, dim=-1, largest=False).indices

        for row_idx, batch_i in enumerate(clean_positions):
            valid_mask = torch.isfinite(kl_matrix[row_idx, topk_indices[row_idx]])
            chn_indices_list[batch_i] = topk_indices[row_idx][valid_mask]

        return chn_indices_list

    def identify_mfps(self, ref_dists, target_dists, clean_mask):
        is_mfp = self.context_miner.identify_mfp(
            ref_dist=ref_dists,
            target_dist=target_dists,
            threshold=self.mfp_threshold,
        )
        return is_mfp & clean_mask.to(is_mfp.device)
