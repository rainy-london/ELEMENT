"""
Copyright (c) 2023, salesforce.com, inc.
All rights reserved.
SPDX-License-Identifier: BSD-3-Clause
"""

import logging
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from lavis.common.registry import registry
from lavis.models.blip2_models.blip2 import Blip2Base, compute_sim_matrix, disabled_train
from lavis.models.blip2_models.difference_projector import DifferenceProjector
from lavis.models.blip2_models.dmd_module import DMDModule
from lavis.models.blip2_models.mal_losses import (
    compute_robust_centroid_triplet_loss,
    compute_robust_contrastive_loss,
    compute_semantic_alignment_loss,
)
from lavis.models.blip2_models.psfe_module import PSFEModule
from lavis.models.blip_models.blip_outputs import BlipOutputFeatures

logger = logging.getLogger(__name__)


@registry.register_model("Blip2QformerCir")
class Blip2QformerCir(Blip2Base):
    """BLIP-2 Q-Former CIR backbone integrated with PSFE, DMD, and MAL."""

    PRETRAINED_MODEL_CONFIG_DICT = {
        "pretrain": "configs/models/blip2/blip2_pretrain.yaml",
        "pretrain_vitL": "configs/models/blip2/blip2_pretrain_vitL.yaml",
        "coco": "configs/models/blip2/blip2_coco.yaml",
    }

    def __init__(
        self,
        vit_model="eva_clip_g",
        img_size=224,
        drop_path_rate=0,
        use_grad_checkpoint=False,
        vit_precision="fp16",
        freeze_vit=True,
        num_query_token=32,
        cross_attention_freq=2,
        embed_dim=256,
        max_txt_len=32,
    ):
        super().__init__()
        self.tokenizer = self.init_tokenizer()

        self.visual_encoder, self.ln_vision = self.init_vision_encoder(
            vit_model, img_size, drop_path_rate, use_grad_checkpoint, vit_precision
        )
        if freeze_vit:
            for _, param in self.visual_encoder.named_parameters():
                param.requires_grad = False
            self.visual_encoder = self.visual_encoder.eval()
            self.visual_encoder.train = disabled_train
            logger.info("Frozen BLIP-2 visual encoder.")

        self.Qformer, self.query_tokens = self.init_Qformer(
            num_query_token, self.visual_encoder.num_features, cross_attention_freq
        )
        self.Qformer.resize_token_embeddings(len(self.tokenizer))
        state_dict = self.Qformer.state_dict()
        for name, param in self.Qformer.named_parameters():
            if "_query" in name:
                key_orig = name.replace("_query", "")
                param.data.copy_(state_dict[key_orig])

        self.vision_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)
        self.text_proj = nn.Linear(self.Qformer.config.hidden_size, embed_dim)
        self.itm_head = nn.Linear(self.Qformer.config.hidden_size, 2)
        self.temp = nn.Parameter(0.07 * torch.ones([]))

        self.max_txt_len = max_txt_len
        self.prompt_tokens = nn.Parameter(
            torch.zeros(1, num_query_token, self.Qformer.config.hidden_size)
        )
        self.prompt_tokens.data.normal_(mean=0.0, std=self.Qformer.config.initializer_range)

        self.use_psfe = False
        self.scene_graphs = None
        self._scene_graphs_norm = None
        self.psfe_module = None

        self.use_dmd_mal = False
        self.dmd_module = None
        self.difference_projector = None

    @staticmethod
    def _normalize_sg_key(text):
        text = re.sub(r"([.!\"()*#:;~])", " ", str(text).lower())
        text = re.sub(r"\s{2,}", " ", text)
        return text.rstrip("\n").strip(" ")

    def init_psfe(
        self,
        scene_graphs,
        num_heads=4,
        local_gat_layers=1,
        global_gat_layers=3,
        gat_heads=16,
        dropout=0.1,
        init_res_scale=0.2,
    ):
        hidden_dim = self.Qformer.config.hidden_size
        self.scene_graphs = scene_graphs
        self._scene_graphs_norm = {}
        for k, v in scene_graphs.items():
            norm_k = self._normalize_sg_key(k)
            if norm_k not in self._scene_graphs_norm:
                self._scene_graphs_norm[norm_k] = v
        self.psfe_module = PSFEModule(
            qformer_bert=self.Qformer.bert,
            tokenizer=self.tokenizer,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            local_gat_layers=local_gat_layers,
            global_gat_layers=global_gat_layers,
            gat_heads=gat_heads,
            dropout=dropout,
            init_res_scale=init_res_scale,
        ).to(self.device)
        self.use_psfe = True
        logger.info(
            "Initialized PSFE module (MHSA heads=%d, cached scene graphs=%d).",
            num_heads,
            len(scene_graphs),
        )

    def init_dmd(
        self,
        num_prototypes=64,
        tau_ctx=0.1,
        gmm_threshold=0.5,
        mfp_threshold=0.5,
    ):
        feature_dim = self.vision_proj.out_features
        self.dmd_module = DMDModule(
            num_prototypes=num_prototypes,
            feature_dim=feature_dim,
            tau_ctx=tau_ctx,
            gmm_threshold=gmm_threshold,
            mfp_threshold=mfp_threshold,
        ).to(self.device)
        self.difference_projector = DifferenceProjector(feature_dim=feature_dim).to(self.device)
        self.use_dmd_mal = True
        logger.info(
            "Initialized DMD module (Z=%d, D=%d, tau_ctx=%.2f, delta_gmm=%.2f, delta_mfp=%.2f).",
            num_prototypes,
            feature_dim,
            tau_ctx,
            gmm_threshold,
            mfp_threshold,
        )

    def encode_vision(self, images):
        with self.maybe_autocast():
            image_embeds = self.ln_vision(self.visual_encoder(images))
        image_embeds = image_embeds.float()
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=images.device)
        return image_embeds, image_atts

    def _lookup_scene_graphs(self, captions):
        if self.scene_graphs is None:
            return [{"entities": [], "relations": []} for _ in captions]
        batch_sgs = []
        norm_map = self._scene_graphs_norm
        for cap in captions:
            sg = self.scene_graphs.get(cap)
            if sg is None and norm_map is not None:
                sg = norm_map.get(cap)
                if sg is None:
                    sg = norm_map.get(self._normalize_sg_key(cap))
            batch_sgs.append({"entities": [], "relations": []} if sg is None else sg)
        return batch_sgs

    def _encode_raw_text_cls(self, captions, device):
        text_tokens = self.tokenizer(
            captions,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(device)
        text_output = self.Qformer.bert(
            text_tokens.input_ids,
            attention_mask=text_tokens.attention_mask,
            return_dict=True,
        )
        return F.normalize(self.text_proj(text_output.last_hidden_state[:, 0, :]), dim=-1)

    def extract_pure_visual_features(self, images=None, image_embeds=None, image_atts=None):
        if image_embeds is None:
            if images is None:
                raise ValueError("Either `images` or `image_embeds` must be provided.")
            image_embeds, image_atts = self.encode_vision(images)
        elif image_atts is None:
            image_atts = torch.ones(
                image_embeds.size()[:-1], dtype=torch.long, device=image_embeds.device
            )

        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            use_cache=True,
            return_dict=True,
        )
        pooled = query_output.last_hidden_state.mean(dim=1)
        return F.normalize(self.vision_proj(pooled), dim=-1)

    def extract_target_representation(self, target):
        target_embeds, target_atts = self.encode_vision(target)
        query_tokens = self.query_tokens.expand(target_embeds.shape[0], -1, -1)

        target_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=target_embeds,
            encoder_attention_mask=target_atts,
            use_cache=True,
            return_dict=True,
        )
        hidden = target_output.last_hidden_state
        target_tokens = F.normalize(self.vision_proj(hidden), dim=-1).permute(0, 2, 1)
        target_pooled = F.normalize(self.vision_proj(hidden.mean(dim=1)), dim=-1)
        return target_tokens, target_pooled

    def extract_initial_multimodal_query(self, image, captions, image_embeds=None, image_atts=None):
        if image_embeds is None:
            if image is None:
                raise ValueError("Either `image` or `image_embeds` must be provided.")
            image_embeds, image_atts = self.encode_vision(image)
        elif image_atts is None:
            image_atts = torch.ones(
                image_embeds.size()[:-1], dtype=torch.long, device=image_embeds.device
            )

        device = image_embeds.device
        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long, device=device)

        text_tokens = self.tokenizer(
            captions,
            padding="max_length",
            truncation=True,
            max_length=self.max_txt_len,
            return_tensors="pt",
        ).to(device)

        attention_mask = torch.cat([query_atts, text_tokens.attention_mask], dim=1)
        fusion_output = self.Qformer.bert(
            text_tokens.input_ids,
            query_embeds=query_tokens,
            attention_mask=attention_mask,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        return fusion_output.last_hidden_state[:, query_tokens.size(1), :]

    def compose_query(
        self,
        image,
        captions,
        use_psfe=None,
        return_delta_m=False,
        return_attns=False,
        image_embeds=None,
        image_atts=None,
    ):
        if use_psfe is None:
            use_psfe = self.use_psfe

        f_init = self.extract_initial_multimodal_query(
            image=image,
            captions=captions,
            image_embeds=image_embeds,
            image_atts=image_atts,
        )
        device = f_init.device

        delta_m = None
        attn_weights = None

        if use_psfe and self.psfe_module is not None and self.scene_graphs is not None:
            sg_batch = self._lookup_scene_graphs(captions)
            semantic_units, entity_mask = self.psfe_module.parse_scene_graphs(sg_batch, device)

            if semantic_units is not None and entity_mask is not None:
                enhanced_query, attn_weights = self.psfe_module.inject_semantics(
                    f_init=f_init,
                    semantic_units=semantic_units,
                    entity_mask=entity_mask,
                    return_attns=return_attns,
                )
                f_c = F.normalize(self.text_proj(enhanced_query), dim=-1)

                if return_delta_m:
                    delta_m_raw, has_entity = self.psfe_module.pool_modification_semantics(
                        semantic_units, entity_mask
                    )
                    delta_m = F.normalize(self.text_proj(delta_m_raw), dim=-1)
                    if not has_entity.all():
                        fallback = self._encode_raw_text_cls(captions, device)
                        delta_m = torch.where(has_entity.unsqueeze(-1), delta_m, fallback)
                return f_c, delta_m, attn_weights

        f_c = F.normalize(self.text_proj(f_init), dim=-1)
        if return_delta_m:
            delta_m = self._encode_raw_text_cls(captions, device)
        return f_c, delta_m, attn_weights

    @torch.no_grad()
    def precompute_memory(self, image_loader, unique_image_paths, device):
        if self.dmd_module is None:
            raise RuntimeError("DMD module must be initialized via init_dmd() first.")

        self.eval()
        self.dmd_module.initialize_memory(unique_image_paths, device=device)

        visited = set()
        for batch in tqdm(image_loader, desc="Initializing DMD memory M"):
            for path_key, img_key in (
                ("ref_path", "source_img_data"),
                ("target_path", "target_img_data"),
            ):
                if path_key not in batch:
                    continue
                paths = batch[path_key]
                unseen_indices = []
                unseen_paths = []
                for i, p in enumerate(paths):
                    if p not in visited:
                        visited.add(p)
                        unseen_indices.append(i)
                        unseen_paths.append(p)
                if unseen_indices:
                    sub_imgs = batch[img_key][unseen_indices].to(device)
                    feats = self.extract_pure_visual_features(sub_imgs)
                    dists = self.dmd_module.compute_context_distributions(feats)
                    self.dmd_module.update_memory(unseen_paths, dists, features=feats)

        self.train()

    @torch.no_grad()
    def encode_batch_for_gmm(self, samples, device, refresh_memory=True):
        image = samples["image"].to(device)
        target = samples["target"].to(device)
        captions = samples["text_input"]
        ref_paths = samples.get("ref_paths", [])
        target_paths = samples.get("target_paths", [])

        ref_embeds, ref_atts = self.encode_vision(image)
        f_c, _, _ = self.compose_query(
            image=None,
            captions=captions,
            use_psfe=self.use_psfe,
            image_embeds=ref_embeds,
            image_atts=ref_atts,
        )
        target_tokens, f_t = self.extract_target_representation(target)

        if (
            refresh_memory
            and self.use_dmd_mal
            and self.dmd_module is not None
            and self.dmd_module.sim_memory.memory is not None
        ):
            f_r = self.extract_pure_visual_features(image_embeds=ref_embeds, image_atts=ref_atts)
            d_r = self.dmd_module.compute_context_distributions(f_r)
            d_t = self.dmd_module.compute_context_distributions(f_t)
            if ref_paths:
                self.dmd_module.update_memory(ref_paths, d_r, features=f_r)
            if target_paths:
                self.dmd_module.update_memory(target_paths, d_t, features=f_t)

        return f_c, target_tokens

    @torch.no_grad()
    def compute_per_triplet_robust_loss(self, samples, device, tau=0.07):
        f_c, target_tokens = self.encode_batch_for_gmm(
            samples=samples, device=device, refresh_memory=False
        )
        return compute_robust_contrastive_loss(
            query_features=f_c.unsqueeze(1).unsqueeze(1),
            target_features=target_tokens,
            tau=tau,
            reduction="none",
        )

    def forward_element(
        self,
        samples,
        device,
        batch_clean_mask=None,
        chn_top_k=8,
        alpha=0.5,
        beta=0.5,
        omega=0.3,
        margin=0.2,
        tau=0.07,
    ):
        image = samples["image"].to(device)
        target = samples["target"].to(device)
        captions = samples["text_input"]
        ref_paths = samples.get("ref_paths", [])
        target_paths = samples.get("target_paths", [])

        ref_image_embeds, ref_image_atts = self.encode_vision(image)

        # PSFE
        f_c, delta_m, _ = self.compose_query(
            image=None,
            captions=captions,
            use_psfe=self.use_psfe,
            return_delta_m=self.use_dmd_mal,
            image_embeds=ref_image_embeds,
            image_atts=ref_image_atts,
        )
        target_tokens, f_t = self.extract_target_representation(target)

        loss_robust = compute_robust_contrastive_loss(
            query_features=f_c.unsqueeze(1).unsqueeze(1),
            target_features=target_tokens,
            tau=tau,
            reduction="mean",
        )

        loss_hard = torch.tensor(0.0, device=device, dtype=torch.float32)
        loss_align = torch.tensor(0.0, device=device, dtype=torch.float32)
        stats = {}

        # DMD + MAL
        if (
            self.use_dmd_mal
            and self.dmd_module is not None
            and self.dmd_module.sim_memory.memory is not None
        ):
            f_r = self.extract_pure_visual_features(
                image_embeds=ref_image_embeds,
                image_atts=ref_image_atts,
            )

            d_r = self.dmd_module.compute_context_distributions(f_r)
            d_t = self.dmd_module.compute_context_distributions(f_t)
            if ref_paths:
                self.dmd_module.update_memory(ref_paths, d_r, features=f_r)
            if target_paths:
                self.dmd_module.update_memory(target_paths, d_t, features=f_t)

            if batch_clean_mask is not None:
                clean_mask = batch_clean_mask.bool().to(device)
                n_clean = int(clean_mask.sum().item())
                n_total = len(clean_mask)
                stats["n_clean"] = n_clean
                stats["n_noisy"] = n_total - n_clean
                stats["clean_ratio"] = n_clean / max(n_total, 1)

                if clean_mask.any():
                    chn_indices_list = self.dmd_module.mine_chns_batch(
                        ref_dists=d_r,
                        ref_paths=ref_paths,
                        target_paths=target_paths,
                        clean_mask=clean_mask,
                        top_k=chn_top_k,
                    )
                    chn_features_list = [
                        self.dmd_module.sim_memory.get_features_by_indices(idx)
                        for idx in chn_indices_list
                    ]

                    loss_hard = compute_robust_centroid_triplet_loss(
                        query_features=f_c,
                        target_features=f_t,
                        reference_features=f_r,
                        chn_features_list=chn_features_list,
                        context_prototypes=self.dmd_module.context_prototypes.prototypes.weight,
                        clean_mask=clean_mask,
                        omega=omega,
                        margin=margin,
                    )

                    mfp_mask = self.dmd_module.identify_mfps(d_r, d_t, clean_mask)
                    stats["n_mfp"] = int(mfp_mask.sum().item())

                    if mfp_mask.any() and self.difference_projector is not None and delta_m is not None:
                        delta_v = self.difference_projector(torch.cat([f_r, f_t], dim=-1))
                        loss_align = compute_semantic_alignment_loss(
                            delta_m=delta_m,
                            delta_v=delta_v,
                            mfp_mask=mfp_mask,
                            clean_mask=clean_mask,
                        )

        loss_total = loss_robust + alpha * loss_hard + beta * loss_align
        return {
            "loss_robust": loss_robust,
            "loss_hard": loss_hard,
            "loss_align": loss_align,
            "loss_total": loss_total,
            "stats": stats,
        }

    def forward(self, samples, device, **kwargs):
        return self.forward_element(samples=samples, device=device, **kwargs)

    @torch.no_grad()
    def extract_retrieval_compose(self, img, mod, return_attns=False):
        f_c, _, attn_weights = self.compose_query(
            image=img,
            captions=mod,
            use_psfe=self.use_psfe,
            return_delta_m=False,
            return_attns=return_attns,
        )
        composed = f_c.unsqueeze(1).unsqueeze(1)
        if return_attns:
            return composed, attn_weights
        return composed

    @torch.no_grad()
    def extract_retrieval_target(self, img):
        target_tokens, _ = self.extract_target_representation(img)
        return target_tokens

    @torch.no_grad()
    def extract_features(self, samples, mode="multimodal"):
        image = samples.get("image")
        caption = samples.get("text_input")
        assert mode in ["image", "text", "multimodal"]

        image_embeds, text_embeds, multimodal_embeds = None, None, None
        image_features, text_features = None, None

        if mode == "image":
            image_embeds_frozen, image_atts = self.encode_vision(image)
            query_tokens = self.query_tokens.expand(image_embeds_frozen.shape[0], -1, -1)
            query_output = self.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=image_embeds_frozen,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )
            image_embeds = query_output.last_hidden_state
            image_features = F.normalize(self.vision_proj(image_embeds), dim=-1)
        elif mode == "text":
            text = self.tokenizer(caption, return_tensors="pt", padding=True).to(self.device)
            text_output = self.Qformer.bert(
                text.input_ids,
                attention_mask=text.attention_mask,
                return_dict=True,
            )
            text_embeds = text_output.last_hidden_state
            text_features = F.normalize(self.text_proj(text_embeds), dim=-1)
        elif mode == "multimodal":
            image_embeds_frozen, image_atts = self.encode_vision(image)
            query_tokens = self.query_tokens.expand(image_embeds_frozen.shape[0], -1, -1)
            query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long, device=self.device)
            text = self.tokenizer(caption, return_tensors="pt", padding=True).to(self.device)
            attention_mask = torch.cat([query_atts, text.attention_mask], dim=1)
            output = self.Qformer.bert(
                text.input_ids,
                query_embeds=query_tokens,
                attention_mask=attention_mask,
                encoder_hidden_states=image_embeds_frozen,
                encoder_attention_mask=image_atts,
                return_dict=True,
            )
            multimodal_embeds = output.last_hidden_state[:, : query_tokens.size(1), :]

        return BlipOutputFeatures(
            image_embeds=image_embeds,
            image_embeds_proj=image_features,
            text_embeds=text_embeds,
            text_embeds_proj=text_features,
            multimodal_embeds=multimodal_embeds,
        )

    @classmethod
    def from_config(cls, cfg):
        vit_model = cfg.get("vit_model", "eva_clip_g")
        img_size = cfg.get("image_size", 224)
        num_query_token = cfg.get("num_query_token", 32)
        cross_attention_freq = cfg.get("cross_attention_freq", 2)
        drop_path_rate = cfg.get("drop_path_rate", 0.0)
        use_grad_checkpoint = cfg.get("use_grad_checkpoint", False)
        vit_precision = cfg.get("vit_precision", "fp16")
        freeze_vit = cfg.get("freeze_vit", True)
        max_txt_len = cfg.get("max_txt_len", 32)

        model = cls(
            vit_model=vit_model,
            img_size=img_size,
            drop_path_rate=drop_path_rate,
            use_grad_checkpoint=use_grad_checkpoint,
            vit_precision=vit_precision,
            freeze_vit=freeze_vit,
            num_query_token=num_query_token,
            cross_attention_freq=cross_attention_freq,
            max_txt_len=max_txt_len,
        )
        model.load_checkpoint_from_config(cfg)
        return model

    def compute_sim_matrix(self, data_loader, task_cfg):
        return compute_sim_matrix(model=self, data_loader=data_loader, k_test=task_cfg.k_test)
