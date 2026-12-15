"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import warnings

import torch
import torch.nn.functional as F
from lavis.common.registry import registry
from lavis.common.utils import get_abs_path
from lavis.models.albef_models import AlbefBase
from lavis.models.albef_models.albef_outputs import AlbefOutputFeatures
from lavis.models.med import BertForMaskedLM
from lavis.models.vit import VisionTransformerEncoder
from torch import nn
from transformers import BertConfig


@registry.register_model("albef_feature_extractor")
class AlbefFeatureExtractor(AlbefBase):
    """
    ALBEF a-la-carte feature extractor.

    This is a feature extractor that can be used to extract features for downstream tasks.
    It is a-la-carte, meaning that you can extract features for image, text, and multimodal.
    """
    PRETRAINED_MODEL_CONFIG_DICT = {
        "base": "configs/models/albef_feature_extractor.yaml",
    }

    def __init__(self, image_encoder, text_encoder, embed_dim=256, max_txt_len=30):
        """
        初始化 AlbefFeatureExtractor。

        输入:
            - image_encoder: 图像编码器。
            - text_encoder: 文本编码器。
            - embed_dim (int): 嵌入维度。
            - max_txt_len (int): 最大文本长度。
        """
        super().__init__()

        self.tokenizer = self.init_tokenizer()

        self.visual_encoder = image_encoder
        self.text_encoder = text_encoder

        text_width = text_encoder.config.hidden_size
        vision_width = image_encoder.vision_width

        self.embed_dim = embed_dim

        self.vision_proj = nn.Linear(vision_width, embed_dim)
        self.text_proj = nn.Linear(text_width, embed_dim)

        self.max_txt_len = max_txt_len

        self.temp = nn.Parameter(0.07 * torch.ones([]))

    @torch.no_grad()
    def extract_features(self, samples, mode="multimodal"):
        """
        为多模态或单模态样本提取特征。

        参数:
            samples (dict): 样本字典，包含以下键:
                - image (torch.Tensor): 包含图像的张量，形状为 (B, C, H, W)。
                    原始图像在传递给特征提取器之前应进行预处理。
                - text_input (list): 包含文本的字符串列表，长度为 B。
            mode (str): 特征提取的模式。可以是 "multimodal", "text" 或 "image"。
                如果为 "multimodal"，返回图像特征和多模态特征；
                如果为 "text"，返回文本特征；
                如果为 "image"，返回图像特征。
                默认: "multimodal"。

        返回:
            一个 AlbefOutputFeatures 对象, 更多细节请参见 lavis/models/albef_models/albef_outputs.py。
        """
        image = samples["image"]
        caption = samples["text_input"]

        if isinstance(mode, str):
            mode = [mode]

        for m in mode:
            assert m in [
                "multimodal",
                "image",
                "text",
            ], "mode must be one of [multimodal, image, text], but got {}".format(m)

        # initalize output
        image_embeds, text_embeds, multimodal_embeds = None, None, None
        image_features, text_features = None, None

        if "image" in mode or "multimodal" in mode:
            assert (
                image is not None
            ), "image must be provided if mode is 'image' or 'multimodal'"

            image_embeds = self.visual_encoder.forward_features(image)
            image_features = F.normalize(self.vision_proj(image_embeds), dim=-1)

        if "text" in mode or "multimodal" in mode:
            assert (
                caption is not None
            ), "text must be provided if mode is 'text' or 'multimodal'"

            text = self.tokenizer(
                caption,
                padding=True,
                return_tensors="pt",
            ).to(self.device)

            text_output = self.text_encoder.bert(
                text.input_ids,
                attention_mask=text.attention_mask,
                return_dict=True,
                mode="text",
            )
            text_embeds = text_output.last_hidden_state
            text_features = F.normalize(self.text_proj(text_embeds), dim=-1)

        if "multimodal" in mode:
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(
                self.device
            )

            # forward the positve image-text pair
            output = self.text_encoder.bert(
                encoder_embeds=text_embeds,
                attention_mask=text.attention_mask,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_atts,
                return_dict=True,
                mode="fusion",
            )

            multimodal_embeds = output.last_hidden_state

        return AlbefOutputFeatures(
            image_embeds=image_embeds,
            image_embeds_proj=image_features,
            text_embeds=text_embeds,
            text_embeds_proj=text_features,
            multimodal_embeds=multimodal_embeds,
        )

    @classmethod
    def from_config(cls, cfg=None):
        """
        从配置创建模型。

        输入:
            - cfg (dict): 模型配置。

        返回:
            - AlbefFeatureExtractor: 模型实例。
        """
        image_encoder = VisionTransformerEncoder.from_config(cfg, from_pretrained=True)
        config_text_encoder = BertConfig.from_json_file(
            get_abs_path(cfg["med_config_path"])
        )
        config_text_encoder.fusion_layer = 6
        text_encoder = BertForMaskedLM.from_pretrained(
            "bert-base-uncased", config=config_text_encoder
        )

        embed_dim = cfg.get("embed_dim", 256)
        max_txt_len = cfg.get("max_txt_len", 30)

        model = cls(
            image_encoder=image_encoder,
            text_encoder=text_encoder,
            embed_dim=embed_dim,
            max_txt_len=max_txt_len,
        )

        # load pre-trained weights
        pretrain_path = cfg.get("pretrained", None)
        if pretrain_path is not None:
            msg = model.load_from_pretrained(
                url_or_filename=pretrain_path, rename_text_keys=False
            )
        else:
            warnings.warn("No pretrained weights are loaded.")

        return model
