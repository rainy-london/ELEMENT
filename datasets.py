import json
import logging
import os
import pickle
import random
import string

import PIL.Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


def save_obj(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f, pickle.HIGHEST_PROTOCOL)


def load_obj(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _deranged_shuffle(pool, rng):
    """Shuffle pool while avoiding accidental fixed points."""
    n = len(pool)
    if n <= 1:
        return list(pool)
    shuffled = list(pool)
    rng.shuffle(shuffled)
    for i in range(n):
        if shuffled[i] == pool[i]:
            for j in range(n):
                if j != i and shuffled[j] != pool[i] and shuffled[i] != pool[j]:
                    shuffled[i], shuffled[j] = shuffled[j], shuffled[i]
                    break
    return shuffled


def inject_ntc_noise(triplets, noise_ratio, ref_key, text_key, target_key, seed=None):
    """Three-group disjoint permutation noise protocol for NTC."""
    num_samples = len(triplets)
    noise_mask = [False] * num_samples
    if noise_ratio <= 0.0 or num_samples == 0:
        logger.info("Clean training mode (noise_ratio=%.2f).", noise_ratio)
        return noise_mask

    rng = random.Random(seed) if seed is not None else random
    num_noisy = int(noise_ratio * num_samples)
    selected = rng.sample(range(num_samples), num_noisy)

    p1 = int(len(selected) * (1.0 / 3.0))
    p2 = int(len(selected) * (2.0 / 3.0))
    ref_indices = selected[:p1]
    text_indices = selected[p1:p2]
    target_indices = selected[p2:]

    ref_pool = _deranged_shuffle([triplets[i][ref_key] for i in ref_indices], rng)
    text_pool = _deranged_shuffle([triplets[i][text_key] for i in text_indices], rng)
    target_pool = _deranged_shuffle([triplets[i][target_key] for i in target_indices], rng)

    for i, val in zip(ref_indices, ref_pool):
        triplets[i][ref_key] = val
        noise_mask[i] = True
    for i, val in zip(text_indices, text_pool):
        triplets[i][text_key] = val
        noise_mask[i] = True
    for i, val in zip(target_indices, target_pool):
        triplets[i][target_key] = val
        noise_mask[i] = True

    logger.info(
        "Injected NTC noise (sigma=%.2f): %d/%d triplets permuted (ref=%d, text=%d, target=%d).",
        noise_ratio,
        num_noisy,
        num_samples,
        len(ref_indices),
        len(text_indices),
        len(target_indices),
    )
    return noise_mask


class FashionIQ(Dataset):
    CATEGORIES = ("dress", "shirt", "toptee")

    def __init__(self, path, transform=None, noise_ratio=0.0, split="original-split", load_val_cache=True):
        super().__init__()
        self.path = path
        self.image_dir = self._resolve_image_dir(path)
        self.split_dir = os.path.join(path, "image_splits")
        self.caption_dir = os.path.join(path, "captions")
        self.transform = transform
        self.noise_ratio = noise_ratio
        self.split = split

        train_cache = os.path.join(self.path, "fashion_iq_data.json")
        if not os.path.exists(train_cache):
            self.fashioniq_data = []
            self._build_train_triplets()
            with open(train_cache, "w", encoding="utf-8") as f:
                json.dump(self.fashioniq_data, f)
        else:
            with open(train_cache, "r", encoding="utf-8") as f:
                self.fashioniq_data = json.load(f)

        self.noise_mask = [False] * len(self.fashioniq_data)

        if load_val_cache:
            for cat in self.CATEGORIES:
                q_path = os.path.join(self.path, f"test_queries_{cat}_{self.split}.pkl")
                t_path = os.path.join(self.path, f"test_targets_{cat}_{self.split}.pkl")
                legacy_q = os.path.join(self.path, f"test_queries_{cat}.pkl")
                legacy_t = os.path.join(self.path, f"test_targets_{cat}.pkl")
                if os.path.exists(q_path) and os.path.exists(t_path):
                    queries = load_obj(q_path)
                    targets = load_obj(t_path)
                elif self.split == "original-split" and os.path.exists(legacy_q) and os.path.exists(legacy_t):
                    queries = load_obj(legacy_q)
                    targets = load_obj(legacy_t)
                else:
                    queries, targets = self.get_test_data(cat)
                    save_obj(queries, q_path)
                    save_obj(targets, t_path)
                setattr(self, f"test_queries_{cat}", queries)
                setattr(self, f"test_targets_{cat}", targets)

    @staticmethod
    def _resolve_image_dir(root):
        resized = os.path.join(root, "resized_image")
        if os.path.isdir(resized):
            return resized
        images_dir = os.path.join(root, "images")
        if os.path.isdir(images_dir):
            return images_dir
        return root

    def _load_correction_dict(self, category):
        corr_path = os.path.join(self.caption_dir, f"correction_dict_{category}.json")
        if os.path.exists(corr_path):
            with open(corr_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def shuffle(self, seed=None):
        self.noise_mask = inject_ntc_noise(
            triplets=self.fashioniq_data,
            noise_ratio=self.noise_ratio,
            ref_key="candidate",
            text_key="captions",
            target_key="target",
            seed=seed,
        )
        return self.noise_mask

    def _build_train_triplets(self):
        for name in self.CATEGORIES:
            with open(os.path.join(self.caption_dir, f"cap.{name}.train.json"), "r", encoding="utf-8") as f:
                ref_captions = json.load(f)
            correction_dict = self._load_correction_dict(name)
            for triplet in ref_captions:
                cap = self.concat_text(triplet["captions"], correction_dict)
                self.fashioniq_data.append(
                    {
                        "target": f"{name}_{triplet['target']}",
                        "candidate": f"{name}_{triplet['candidate']}",
                        "captions": cap,
                    }
                )

    @staticmethod
    def correct_text(text, correction_dict):
        trans = str.maketrans({key: " " for key in string.punctuation})
        tokens = str(text).lower().translate(trans).strip().split()
        return " ".join(correction_dict.get(word, word) for word in tokens)

    def concat_text(self, captions, correction_dict):
        return (
            f"{self.correct_text(captions[0], correction_dict)} and "
            f"{self.correct_text(captions[1], correction_dict)}"
        )

    def __len__(self):
        return len(self.fashioniq_data)

    def __getitem__(self, idx):
        item = self.fashioniq_data[idx]
        candidate = item["candidate"]
        target = item["target"]
        return {
            "source_img_data": self.get_img(candidate),
            "target_img_data": self.get_img(target),
            "mod": {"str": item["captions"]},
            "ref_path": candidate,
            "target_path": target,
            "index": idx,
        }

    def _resolve_img_file(self, image_name):
        category, img_id = image_name.split("_", 1)
        cat_path = os.path.join(self.image_dir, category, f"{img_id}.jpg")
        if os.path.exists(cat_path):
            return cat_path
        flat_path = os.path.join(self.image_dir, f"{img_id}.jpg")
        if os.path.exists(flat_path):
            return flat_path
        return cat_path

    def get_img(self, image_name):
        img_path = self._resolve_img_file(image_name)
        with open(img_path, "rb") as f:
            img = PIL.Image.open(f).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img

    def get_test_data(self, name):
        with open(os.path.join(self.split_dir, f"split.{name}.val.json"), "r", encoding="utf-8") as f:
            images = json.load(f)
        with open(os.path.join(self.caption_dir, f"cap.{name}.val.json"), "r", encoding="utf-8") as f:
            ref_captions = json.load(f)
        correction_dict = self._load_correction_dict(name)

        test_queries = []
        for caption in ref_captions:
            mod_str = self.concat_text(caption["captions"], correction_dict)
            candidate = caption["candidate"]
            target = caption["target"]
            test_queries.append(
                {
                    "source_img_id": images.index(candidate),
                    "source_img_data": self.get_img(f"{name}_{candidate}"),
                    "target_img_id": images.index(target),
                    "target_img_data": self.get_img(f"{name}_{target}"),
                    "mod": {"str": mod_str},
                }
            )

        test_targets = []
        if self.split == "val-split":
            seen_ids = []
            for q in test_queries:
                if q["source_img_id"] not in seen_ids:
                    seen_ids.append(q["source_img_id"])
                if q["target_img_id"] not in seen_ids:
                    seen_ids.append(q["target_img_id"])
            for img_id in seen_ids:
                test_targets.append(
                    {
                        "target_img_id": img_id,
                        "target_img_data": self.get_img(f"{name}_{images[img_id]}"),
                    }
                )
        elif self.split == "original-split":
            for img_id, image_name in enumerate(images):
                test_targets.append(
                    {
                        "target_img_id": img_id,
                        "target_img_data": self.get_img(f"{name}_{image_name}"),
                    }
                )
        else:
            raise ValueError(f"Unsupported FashionIQ split: {self.split}")

        return test_queries, test_targets


class CIRR(Dataset):
    def __init__(self, path, transform=None, noise_ratio=0.0, load_val=True, load_test=True):
        super().__init__()
        self.path = path
        self.caption_dir = os.path.join(path, "captions")
        self.split_dir = os.path.join(path, "image_splits")
        self.transform = transform
        self.noise_ratio = noise_ratio

        with open(os.path.join(self.caption_dir, "cap.rc2.train.json"), "r", encoding="utf-8") as f:
            self.cirr_data = json.load(f)
        with open(os.path.join(self.split_dir, "split.rc2.train.json"), "r", encoding="utf-8") as f:
            self.train_image_path = json.load(f)
            self.train_image_name = list(self.train_image_path.keys())

        self.noise_mask = [False] * len(self.cirr_data)

        if load_val:
            val_q_cache = os.path.join(self.path, "cirr_val_queries.pkl")
            val_t_cache = os.path.join(self.path, "cirr_val_targets.pkl")
            if os.path.exists(val_q_cache) and os.path.exists(val_t_cache):
                self.val_queries = load_obj(val_q_cache)
                self.val_targets = load_obj(val_t_cache)
            else:
                self.val_queries, self.val_targets = self.get_val_queries()
                save_obj(self.val_queries, val_q_cache)
                save_obj(self.val_targets, val_t_cache)

        if load_test:
            test_n_cache = os.path.join(self.path, "cirr_test_name_list.pkl")
            test_i_cache = os.path.join(self.path, "cirr_test_img_data.pkl")
            test_q_cache = os.path.join(self.path, "cirr_test_queries.pkl")
            if (
                os.path.exists(test_n_cache)
                and os.path.exists(test_i_cache)
                and os.path.exists(test_q_cache)
            ):
                self.test_name_list = load_obj(test_n_cache)
                self.test_img_data = load_obj(test_i_cache)
                self.test_queries = load_obj(test_q_cache)
            else:
                self.test_name_list, self.test_img_data, self.test_queries = self.get_test_queries()
                save_obj(self.test_name_list, test_n_cache)
                save_obj(self.test_img_data, test_i_cache)
                save_obj(self.test_queries, test_q_cache)

    def shuffle(self, seed=None):
        self.noise_mask = inject_ntc_noise(
            triplets=self.cirr_data,
            noise_ratio=self.noise_ratio,
            ref_key="reference",
            text_key="caption",
            target_key="target_hard",
            seed=seed,
        )
        return self.noise_mask

    def __len__(self):
        return len(self.cirr_data)

    def __getitem__(self, idx):
        caption = self.cirr_data[idx]
        reference_name = caption["reference"]
        target_name = caption["target_hard"]
        return {
            "source_img_data": self.get_img(self.train_image_path[reference_name]),
            "target_img_data": self.get_img(self.train_image_path[target_name]),
            "mod": {"str": caption["caption"]},
            "ref_path": reference_name,
            "target_path": target_name,
            "index": idx,
        }

    def get_img(self, rel_img_path):
        img_path = os.path.join(self.path, rel_img_path.lstrip("./"))
        with open(img_path, "rb") as f:
            img = PIL.Image.open(f).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img

    def get_val_queries(self):
        with open(os.path.join(self.caption_dir, "cap.rc2.val.json"), "r", encoding="utf-8") as f:
            val_data = json.load(f)
        with open(os.path.join(self.split_dir, "split.rc2.val.json"), "r", encoding="utf-8") as f:
            val_image_path = json.load(f)
            val_image_name = list(val_image_path.keys())
            name_to_idx = {n: i for i, n in enumerate(val_image_name)}

        val_queries = []
        for caption in val_data:
            reference_name = caption["reference"]
            target_name = caption["target_hard"]
            subset_ids = [name_to_idx[n] for n in caption["img_set"]["members"]]
            val_queries.append(
                {
                    "source_img_id": name_to_idx[reference_name],
                    "source_img_data": self.get_img(val_image_path[reference_name]),
                    "target_img_id": name_to_idx[target_name],
                    "target_img_data": self.get_img(val_image_path[target_name]),
                    "mod": {"str": caption["caption"]},
                    "subset_id": subset_ids,
                }
            )

        val_targets = [
            {
                "target_img_id": i,
                "target_img_data": self.get_img(val_image_path[name]),
            }
            for i, name in enumerate(val_image_name)
        ]
        return val_queries, val_targets

    def get_test_queries(self):
        with open(os.path.join(self.caption_dir, "cap.rc2.test1.json"), "r", encoding="utf-8") as f:
            test_data = json.load(f)
        with open(os.path.join(self.split_dir, "split.rc2.test1.json"), "r", encoding="utf-8") as f:
            test_image_path = json.load(f)
            test_image_name = list(test_image_path.keys())

        queries = [
            {
                "pairid": caption["pairid"],
                "reference_data": self.get_img(test_image_path[caption["reference"]]),
                "reference_name": caption["reference"],
                "mod": caption["caption"],
                "subset": caption["img_set"]["members"],
            }
            for caption in test_data
        ]
        image_data = [self.get_img(test_image_path[name]) for name in test_image_name]
        return test_image_name, image_data, queries
