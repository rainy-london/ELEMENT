import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


class GraphAttention(nn.Module):
    """Multi-head Graph Attention layer with adjacency masking."""

    def __init__(self, n_layers=2, d=768, n_heads=16, dropout=0.0, use_residual=True):
        super().__init__()
        if d % n_heads != 0:
            raise ValueError(f"Feature dim ({d}) must be divisible by n_heads ({n_heads}).")

        self.n_heads = n_heads
        self.n_layers = n_layers
        self.use_residual = use_residual

        self.fc = nn.ModuleList()
        self.fc2 = nn.ModuleList()
        self.fc_val = nn.ModuleList()
        self.fc_aff = nn.ParameterList()
        self.fc_aff_bias = nn.ParameterList()
        self.lnorms = nn.ModuleList()

        for _ in range(n_layers):
            self.lnorms.append(nn.LayerNorm(d))
            self.fc.append(nn.Linear(d, d))
            self.fc2.append(nn.Linear(d, d))
            self.fc_val.append(nn.Sequential(nn.Linear(d, d), nn.Dropout(dropout)))
            self.fc_aff.append(nn.Parameter(torch.empty((n_heads, d // n_heads), dtype=torch.float)))
            self.fc_aff_bias.append(nn.Parameter(torch.empty((n_heads,), dtype=torch.float)))

        self.init_weights()

    def init_weights(self):
        for i in range(self.n_layers):
            for j in range(self.n_heads):
                init.kaiming_uniform_(self.fc_aff[i][j : j + 1], a=math.sqrt(5))
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.fc_aff[i][:1])
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            init.uniform_(self.fc_aff_bias[i], -bound, bound)

    def forward(self, x, adj, t=0):
        x_orig_shape = x.shape
        bs, n, d = x.shape
        dd = d // self.n_heads

        x_val = self.fc_val[t](x).view(bs, n, self.n_heads, dd).permute(0, 2, 1, 3)
        x_aff = self.fc[t](x).view(bs, n, self.n_heads, dd).permute(0, 2, 1, 3)
        x_aff2 = self.fc2[t](x).view(bs, n, self.n_heads, dd).permute(0, 2, 1, 3)

        v = F.leaky_relu(x_aff.unsqueeze(3) + x_aff2.unsqueeze(2), negative_slope=0.2)
        aff_w = self.fc_aff[t].view(1, self.n_heads, 1, 1, dd).to(v.dtype)
        aff_b = self.fc_aff_bias[t].view(1, self.n_heads, 1, 1).to(v.dtype)
        affinity = (v * aff_w).sum(dim=-1) + aff_b  # (B, H, N, N)

        # fp32 masked softmax to avoid fp16 overflow under autocast
        masked = (adj < 1e-5).unsqueeze(1).expand(-1, self.n_heads, -1, -1)
        affinity_fp32 = affinity.float().masked_fill(masked, float("-inf"))
        all_masked = masked.all(dim=-1, keepdim=True)
        affinity_fp32 = affinity_fp32.masked_fill(all_masked, 0.0)
        attn_probs = F.softmax(affinity_fp32, dim=-1)
        attn_probs = attn_probs.masked_fill(all_masked, 0.0).to(x_val.dtype)

        out = torch.matmul(attn_probs, x_val)
        out = out.permute(0, 2, 1, 3).contiguous().view(bs, n, d)

        if self.use_residual:
            x_res = x_aff.permute(0, 2, 1, 3).contiguous().view(bs, n, d)
            x = F.relu(self.lnorms[t](x_res + out))
        else:
            x = F.relu(self.lnorms[t](out))

        return x.contiguous().view(*x_orig_shape)


class EntityComposer(nn.Module):
    """Local attribute-to-entity star-graph GAT (GAT_local)."""

    def __init__(
        self,
        qformer_bert,
        tokenizer,
        hidden_dim=768,
        embed_dim=768,
        composer_n_layers=1,
        n_heads=16,
        dropout=0.0,
    ):
        super().__init__()
        self.qformer_bert = qformer_bert
        self.tokenizer = tokenizer
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.bert_hidden_size = qformer_bert.config.hidden_size

        self.word_fc = nn.Sequential(
            nn.Linear(self.bert_hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.composer_n_layers = composer_n_layers
        self.drop_output_ent = nn.Dropout(dropout)
        self.drop_output_attr = nn.Dropout(dropout)
        self.graph_attn = GraphAttention(
            n_layers=composer_n_layers,
            d=hidden_dim,
            n_heads=n_heads,
            dropout=dropout,
        )
        if hidden_dim != embed_dim:
            self.fc_out = nn.Linear(hidden_dim, embed_dim)

    def encode_text_phrase(self, text_list, device):
        if len(text_list) == 0:
            return torch.zeros(0, self.bert_hidden_size, device=device)

        tokens = self.tokenizer(
            text_list,
            padding=True,
            truncation=True,
            max_length=32,
            return_tensors="pt",
        ).to(device)
        outputs = self.qformer_bert(
            tokens.input_ids,
            attention_mask=tokens.attention_mask,
            return_dict=True,
        )
        return outputs.last_hidden_state[:, 0, :]

    def forward(self, scene_graphs_batch, device):
        bs = len(scene_graphs_batch)
        max_n_entities = max((len(sg.get("entities", [])) for sg in scene_graphs_batch), default=0)

        if max_n_entities == 0:
            return (
                torch.zeros(bs, 1, self.embed_dim, device=device),
                torch.zeros(bs, 1, dtype=torch.bool, device=device),
            )

        max_n_attributes = 0
        for sg in scene_graphs_batch:
            for ent in sg.get("entities", []):
                attrs = ent.get("attributes") or []
                max_n_attributes = max(max_n_attributes, len(attrs))
        max_n_attributes = max(max_n_attributes, 1)

        all_entity_texts = []
        all_attribute_texts = []
        for sg in scene_graphs_batch:
            for entity in sg.get("entities", []):
                all_entity_texts.append(str(entity.get("head", "")))
                attrs = entity.get("attributes") or []
                if isinstance(attrs, set):
                    attrs = sorted(attrs)
                for attr in attrs:
                    all_attribute_texts.append(str(attr))

        if all_entity_texts:
            entity_embeds_flat = self.word_fc(self.encode_text_phrase(all_entity_texts, device))
        else:
            entity_embeds_flat = torch.zeros(0, self.hidden_dim, device=device)

        if all_attribute_texts:
            attribute_embeds_flat = self.word_fc(self.encode_text_phrase(all_attribute_texts, device))
        else:
            attribute_embeds_flat = torch.zeros(0, self.hidden_dim, device=device)

        dtype = entity_embeds_flat.dtype if entity_embeds_flat.numel() > 0 else torch.float32
        entity_embeds = torch.zeros(bs, max_n_entities, self.hidden_dim, device=device, dtype=dtype)
        entity_attribute_embeds = torch.zeros(
            bs, max_n_entities, max_n_attributes, self.hidden_dim, device=device, dtype=dtype
        )
        entity_valid_mask = torch.zeros(bs, max_n_entities, dtype=torch.bool, device=device)
        entity_attribute_valid_mask = torch.zeros(
            bs, max_n_entities, max_n_attributes, dtype=torch.bool, device=device
        )

        ent_cursor = 0
        attr_cursor = 0
        for batch_idx, sg in enumerate(scene_graphs_batch):
            entities = sg.get("entities", [])
            n_entities = len(entities)
            if n_entities > 0:
                entity_embeds[batch_idx, :n_entities] = entity_embeds_flat[
                    ent_cursor : ent_cursor + n_entities
                ]
                entity_valid_mask[batch_idx, :n_entities] = True
                ent_cursor += n_entities

            for ent_idx, entity in enumerate(entities):
                attrs = entity.get("attributes") or []
                if isinstance(attrs, set):
                    attrs = sorted(attrs)
                n_attrs = len(attrs)
                if n_attrs > 0:
                    entity_attribute_embeds[batch_idx, ent_idx, :n_attrs] = attribute_embeds_flat[
                        attr_cursor : attr_cursor + n_attrs
                    ]
                    entity_attribute_valid_mask[batch_idx, ent_idx, :n_attrs] = True
                    attr_cursor += n_attrs

        # star-graph adjacency (node 0 = entity, nodes 1..A = attributes) with self-loops
        n_star_nodes = max_n_attributes + 1
        adj_matrix = torch.eye(n_star_nodes, device=device).unsqueeze(0).repeat(bs * max_n_entities, 1, 1)
        attr_mask_flat = entity_attribute_valid_mask.view(bs * max_n_entities, max_n_attributes).float()
        adj_matrix[:, 0, 1:] = attr_mask_flat
        adj_matrix[:, 1:, 0] = attr_mask_flat

        entity_embeds_gat = entity_embeds.view(bs * max_n_entities, 1, self.hidden_dim)
        attr_embeds_gat = entity_attribute_embeds.view(bs * max_n_entities, max_n_attributes, self.hidden_dim)

        for t in range(self.composer_n_layers):
            node_embeds = torch.cat((entity_embeds_gat, attr_embeds_gat), dim=1)
            node_embeds = self.graph_attn(node_embeds, adj_matrix, t=t)
            entity_embeds_gat = node_embeds[:, 0:1, :]
            attr_embeds_gat = node_embeds[:, 1:, :]
            if t < self.composer_n_layers - 1:
                entity_embeds_gat = self.drop_output_ent(entity_embeds_gat)
                attr_embeds_gat = self.drop_output_attr(attr_embeds_gat)

        entity_embeds = entity_embeds_gat.squeeze(1)
        if self.hidden_dim != self.embed_dim:
            entity_embeds = self.fc_out(entity_embeds)
        entity_embeds = entity_embeds.view(bs, max_n_entities, self.embed_dim)
        entity_embeds = entity_embeds * entity_valid_mask.unsqueeze(-1).to(entity_embeds.dtype)

        return entity_embeds, entity_valid_mask


class RelationComposer(nn.Module):
    """Directional Active/Passive edge encoding and global entity GAT (GAT_global)."""

    def __init__(
        self,
        qformer_bert,
        tokenizer,
        hidden_dim=768,
        embed_dim=768,
        composer_n_layers=3,
        n_heads=16,
        dropout=0.0,
    ):
        super().__init__()
        self.qformer_bert = qformer_bert
        self.tokenizer = tokenizer
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim
        self.bert_hidden_size = qformer_bert.config.hidden_size

        self.word_fc = nn.Sequential(
            nn.Linear(self.bert_hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        if embed_dim != hidden_dim:
            self.entity_fc = nn.Linear(embed_dim, hidden_dim)

        self.active_edge = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.passive_edge = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.lnorm = nn.LayerNorm(hidden_dim)

        self.composer_n_layers = composer_n_layers
        self.drop_input = nn.Dropout(dropout)
        self.drop_output = nn.Dropout(dropout)
        self.graph_attention = GraphAttention(
            n_layers=composer_n_layers,
            d=hidden_dim,
            n_heads=n_heads,
            dropout=0.05,
        )
        if hidden_dim != embed_dim:
            self.global_out = nn.Linear(hidden_dim, embed_dim)

    def encode_text_phrase(self, text_list, device):
        if len(text_list) == 0:
            return torch.zeros(0, self.bert_hidden_size, device=device)

        tokens = self.tokenizer(
            text_list,
            padding=True,
            truncation=True,
            max_length=32,
            return_tensors="pt",
        ).to(device)
        outputs = self.qformer_bert(
            tokens.input_ids,
            attention_mask=tokens.attention_mask,
            return_dict=True,
        )
        return outputs.last_hidden_state[:, 0, :]

    def forward(self, entity_embeds, entity_valid_mask, scene_graphs_batch, device):
        bs, max_n_entities, _ = entity_embeds.shape
        if self.embed_dim != self.hidden_dim:
            entity_embeds = self.entity_fc(entity_embeds)

        all_rel_texts = []
        rel_records = []
        for batch_idx, sg in enumerate(scene_graphs_batch):
            n_entities = len(sg.get("entities", []))
            for rel in sg.get("relations", []):
                subj = rel.get("subject", -1)
                obj = rel.get("object", -1)
                if 0 <= subj < n_entities and 0 <= obj < n_entities:
                    all_rel_texts.append(str(rel.get("relation", "")))
                    rel_records.append((batch_idx, subj, obj))

        entity_rel_sum = torch.zeros_like(entity_embeds)
        entity_rel_cnt = torch.zeros(bs, max_n_entities, 1, device=device, dtype=entity_embeds.dtype)

        if all_rel_texts:
            rel_embeds = self.word_fc(self.encode_text_phrase(all_rel_texts, device))
            batch_ids = torch.tensor([r[0] for r in rel_records], dtype=torch.long, device=device)
            subj_ids = torch.tensor([r[1] for r in rel_records], dtype=torch.long, device=device)
            obj_ids = torch.tensor([r[2] for r in rel_records], dtype=torch.long, device=device)

            subj_feats = entity_embeds[batch_ids, subj_ids].to(rel_embeds.dtype)
            obj_feats = entity_embeds[batch_ids, obj_ids].to(rel_embeds.dtype)

            act_edges = self.active_edge(torch.cat([rel_embeds, obj_feats], dim=-1)).to(entity_rel_sum.dtype)
            pas_edges = self.passive_edge(torch.cat([rel_embeds, subj_feats], dim=-1)).to(entity_rel_sum.dtype)

            ones = torch.ones(len(rel_records), 1, device=device, dtype=entity_rel_cnt.dtype)
            entity_rel_sum.index_put_((batch_ids, subj_ids), act_edges, accumulate=True)
            entity_rel_cnt.index_put_((batch_ids, subj_ids), ones, accumulate=True)
            entity_rel_sum.index_put_((batch_ids, obj_ids), pas_edges, accumulate=True)
            entity_rel_cnt.index_put_((batch_ids, obj_ids), ones, accumulate=True)

        entity_rel_embeds = entity_rel_sum / entity_rel_cnt.clamp(min=1.0)
        entity_embeds = self.lnorm(entity_embeds + entity_rel_embeds)

        valid_f = entity_valid_mask.float()
        relation_adj_matrix = valid_f.unsqueeze(2) * valid_f.unsqueeze(1)
        eye = torch.eye(max_n_entities, device=device).unsqueeze(0)
        relation_adj_matrix = torch.clamp(relation_adj_matrix + eye, max=1.0)

        entity_embeds = self.drop_input(entity_embeds)
        for t in range(self.composer_n_layers):
            entity_embeds = self.graph_attention(entity_embeds, relation_adj_matrix, t=t)
            if t < self.composer_n_layers - 1:
                entity_embeds = self.drop_output(entity_embeds)

        if self.hidden_dim != self.embed_dim:
            entity_embeds = self.global_out(entity_embeds)

        entity_embeds = entity_embeds * entity_valid_mask.unsqueeze(-1).to(entity_embeds.dtype)
        return entity_embeds


class SelfAttentionSemanticInjection(nn.Module):
    """MHSA semantic injection over [F_init; S] with learnable residual gating."""

    def __init__(self, hidden_dim=768, num_heads=4, dropout=0.1, init_res_scale=0.2):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads}).")
        self.mhsa = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.res_scale = nn.Parameter(torch.tensor(float(init_res_scale)))

    def forward(self, f_init, semantic_units, entity_mask, return_attns=False):
        if semantic_units is None or entity_mask is None:
            return f_init, None

        has_entity = entity_mask.any(dim=1)
        if not has_entity.any():
            return f_init, None

        bs = f_init.size(0)
        max_m = semantic_units.size(1)

        f_active = f_init[has_entity]
        s_active = semantic_units[has_entity].to(f_active.dtype)
        m_active = entity_mask[has_entity]
        n_active = f_active.size(0)

        h_concat = torch.cat([f_active.unsqueeze(1), s_active], dim=1)
        global_valid = torch.zeros(n_active, 1, dtype=torch.bool, device=f_init.device)
        key_padding_mask = torch.cat([global_valid, ~m_active], dim=1)

        attn_out, attn_weights = self.mhsa(
            query=h_concat,
            key=h_concat,
            value=h_concat,
            key_padding_mask=key_padding_mask,
            need_weights=return_attns,
            average_attn_weights=True,
        )
        updated_active = self.layer_norm(
            f_active + self.res_scale * self.dropout(attn_out[:, 0, :])
        ).to(f_init.dtype)

        enhanced_query = f_init.clone()
        enhanced_query[has_entity] = updated_active

        query_attn = None
        if return_attns and attn_weights is not None:
            query_attn = torch.zeros(bs, 1 + max_m, device=f_init.device, dtype=attn_weights.dtype)
            query_attn[~has_entity, 0] = 1.0
            query_attn[has_entity] = attn_weights[:, 0, :]

        return enhanced_query, query_attn


class PSFEModule(nn.Module):
    """Prior-based Structural Feature Enhancement (PSFE)."""

    def __init__(
        self,
        qformer_bert,
        tokenizer,
        hidden_dim=768,
        num_heads=4,
        local_gat_layers=1,
        global_gat_layers=3,
        gat_heads=16,
        dropout=0.1,
        init_res_scale=0.2,
    ):
        super().__init__()
        self.entity_composer = EntityComposer(
            qformer_bert=qformer_bert,
            tokenizer=tokenizer,
            hidden_dim=hidden_dim,
            embed_dim=hidden_dim,
            composer_n_layers=local_gat_layers,
            n_heads=gat_heads,
            dropout=0.0,
        )
        self.relation_composer = RelationComposer(
            qformer_bert=qformer_bert,
            tokenizer=tokenizer,
            hidden_dim=hidden_dim,
            embed_dim=hidden_dim,
            composer_n_layers=global_gat_layers,
            n_heads=gat_heads,
            dropout=0.0,
        )
        self.semantic_injection = SelfAttentionSemanticInjection(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            init_res_scale=init_res_scale,
        )

    def parse_scene_graphs(self, scene_graphs_batch, device):
        if all(len(sg.get("entities", [])) == 0 for sg in scene_graphs_batch):
            return None, None

        entity_embeds, entity_mask = self.entity_composer(scene_graphs_batch, device)
        semantic_units = self.relation_composer(
            entity_embeds, entity_mask, scene_graphs_batch, device
        )
        return semantic_units, entity_mask

    @staticmethod
    def pool_modification_semantics(semantic_units, entity_mask):
        if semantic_units is None or entity_mask is None:
            return None, None
        mask_f = entity_mask.unsqueeze(-1).to(semantic_units.dtype)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        delta_m = (semantic_units * mask_f).sum(dim=1) / denom
        has_entity = entity_mask.any(dim=1)
        return delta_m, has_entity

    def inject_semantics(self, f_init, semantic_units, entity_mask, return_attns=False):
        return self.semantic_injection(
            f_init=f_init,
            semantic_units=semantic_units,
            entity_mask=entity_mask,
            return_attns=return_attns,
        )
