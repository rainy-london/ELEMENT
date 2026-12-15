"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

from dataclasses import dataclass
from typing import Optional

import torch
from transformers.modeling_outputs import (
    BaseModelOutputWithPoolingAndCrossAttentions,
    CausalLMOutputWithCrossAttentions,
    ModelOutput,
)


@dataclass
class AlbefSimilarity(ModelOutput):
    """
    ALBEF 模型的相似度输出。

    sim_i2t: 图像到文本的相似度。
    sim_t2i: 文本到图像的相似度。
    sim_i2t_m: 动量蒸馏的图像到文本相似度 (可选)。
    sim_t2i_m: 动量蒸馏的文本到图像相似度 (可选)。
    sim_i2t_targets: 图像到文本相似度的目标 (可选)。
    sim_t2i_targets: 文本到图像相似度的目标 (可选)。
    """
    sim_i2t: torch.FloatTensor = None
    sim_t2i: torch.FloatTensor = None

    sim_i2t_m: Optional[torch.FloatTensor] = None
    sim_t2i_m: Optional[torch.FloatTensor] = None

    sim_i2t_targets: Optional[torch.FloatTensor] = None
    sim_t2i_targets: Optional[torch.FloatTensor] = None


@dataclass
class AlbefIntermediateOutput(ModelOutput):
    """
    ALBEF 模型的中间输出。

    image_embeds: 单模态图像嵌入。
    text_embeds: 单模态文本嵌入 (可选)。
    image_embeds_m: 动量蒸馏的单模态图像嵌入 (可选)。
    text_embeds_m: 动量蒸馏的单模态文本嵌入 (可选)。
    encoder_output: 多模态编码器的中间输出 (可选)。
    encoder_output_m: 动量蒸馏的多模态编码器的中间输出 (可选)。
    encoder_output_neg: 负样本的多模态编码器的中间输出 (可选)。
    itm_logits: 图像-文本匹配的 logits (可选)。
    itm_labels: 图像-文本匹配的标签 (可选)。
    decoder_output: 多模态解码器的中间输出 (可选)。
    decoder_labels: 多模态解码器的标签 (可选)。
    """
    # uni-modal features
    image_embeds: torch.FloatTensor = None
    text_embeds: Optional[torch.FloatTensor] = None

    image_embeds_m: Optional[torch.FloatTensor] = None
    text_embeds_m: Optional[torch.FloatTensor] = None

    # intermediate outputs of multimodal encoder
    encoder_output: Optional[BaseModelOutputWithPoolingAndCrossAttentions] = None
    encoder_output_m: Optional[BaseModelOutputWithPoolingAndCrossAttentions] = None
    encoder_output_neg: Optional[BaseModelOutputWithPoolingAndCrossAttentions] = None

    itm_logits: Optional[torch.FloatTensor] = None
    itm_labels: Optional[torch.LongTensor] = None

    # intermediate outputs of multimodal decoder
    decoder_output: Optional[CausalLMOutputWithCrossAttentions] = None
    decoder_labels: Optional[torch.LongTensor] = None


@dataclass
class AlbefOutput(ModelOutput):
    """
    ALBEF 模型的标准输出。

    sims: AlbefSimilarity 对象，包含各种相似度 (可选)。
    intermediate_output: AlbefIntermediateOutput 对象，包含中间输出。
    loss: 总损失 (可选)。
    loss_itc: 图像-文本对比损失 (可选)。
    loss_itm: 图像-文本匹配损失 (可选)。
    loss_mlm: 掩码语言模型损失 (可选)。
    """
    # some finetuned models (e.g. BlipVQA) do not compute similarity, thus optional.
    sims: Optional[AlbefSimilarity] = None

    intermediate_output: AlbefIntermediateOutput = None

    loss: Optional[torch.FloatTensor] = None

    loss_itc: Optional[torch.FloatTensor] = None

    loss_itm: Optional[torch.FloatTensor] = None

    loss_mlm: Optional[torch.FloatTensor] = None


@dataclass
class AlbefOutputWithLogits(AlbefOutput):
    """
    带 logits 的 ALBEF 模型输出。

    logits: 模型的 logits。
    logits_m: 动量蒸馏模型的 logits。
    """
    logits: torch.FloatTensor = None
    logits_m: torch.FloatTensor = None


@dataclass
class AlbefOutputFeatures(ModelOutput):
    """
    来自 AlbefFeatureExtractor 的特征数据类。

    参数:
        image_embeds: `torch.FloatTensor` of shape `(batch_size, num_patches+1, embed_dim)`, `optional`
        image_features: `torch.FloatTensor` of shape `(batch_size, num_patches+1, feature_dim)`, `optional`
        text_embeds: `torch.FloatTensor` of shape `(batch_size, sequence_length+1, embed_dim)`, `optional`
        text_features: `torch.FloatTensor` of shape `(batch_size, sequence_length+1, feature_dim)`, `optional`

        第一个嵌入或特征是用于 [CLS] 标记。

        特征是通过将相应的嵌入投影到归一化的低维空间中获得的。
    """
    """
    Data class of features from AlbefFeatureExtractor.

    Args:
        image_embeds: `torch.FloatTensor` of shape `(batch_size, num_patches+1, embed_dim)`, `optional`
        image_features: `torch.FloatTensor` of shape `(batch_size, num_patches+1, feature_dim)`, `optional`
        text_embeds: `torch.FloatTensor` of shape `(batch_size, sequence_length+1, embed_dim)`, `optional`
        text_features: `torch.FloatTensor` of shape `(batch_size, sequence_length+1, feature_dim)`, `optional`

        The first embedding or feature is for the [CLS] token.

        Features are obtained by projecting the corresponding embedding into a normalized low-dimensional space.
    """

    image_embeds: Optional[torch.FloatTensor] = None
    image_embeds_proj: Optional[torch.FloatTensor] = None

    text_embeds: Optional[torch.FloatTensor] = None
    text_embeds_proj: Optional[torch.FloatTensor] = None

    multimodal_embeds: Optional[torch.FloatTensor] = None
