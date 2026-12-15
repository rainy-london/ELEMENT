import argparse
import inspect
import json
import logging
import os
import pickle

import numpy as np
import torch
from tqdm import tqdm

import datasets
from data_utils import targetpad_transform

logger = logging.getLogger(__name__)


def _to_batch_tensor(imgs, device):
    if not torch.is_tensor(imgs[0]):
        imgs = [torch.from_numpy(d).float() for d in imgs]
    return torch.stack(imgs).float().to(device)


def compute_max_sim_matrix(all_queries, all_targets, chunk_size=256):
    """Compute (N_q, N_t) max-over-query-tokens similarity matrix in chunks."""
    q_2d = all_queries.reshape(all_queries.shape[0], -1).astype(np.float32, copy=False)
    n_q = q_2d.shape[0]
    n_t = all_targets.shape[0]
    t_3d = all_targets.astype(np.float32, copy=False)

    sims = np.empty((n_q, n_t), dtype=np.float32)
    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        chunk_sim = np.einsum("nd,mdq->nmq", q_2d[start:end], t_3d, optimize=True)
        sims[start:end] = chunk_sim.max(axis=-1)
    return sims


@torch.no_grad()
def evaluate_fashioniq_category(model, dataset, category, txt_processors, batch_size=128, device=None):
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    test_queries = getattr(dataset, f"test_queries_{category}")
    test_targets = getattr(dataset, f"test_targets_{category}")

    all_queries = []
    imgs, mods = [], []
    for idx, q in enumerate(tqdm(test_queries, desc=f"FashionIQ-{category} queries")):
        imgs.append(q["source_img_data"])
        mods.append(q["mod"]["str"])
        if len(imgs) >= batch_size or idx == len(test_queries) - 1:
            batch_imgs = _to_batch_tensor(imgs, device)
            processed_mods = [txt_processors["eval"](c) for c in mods]
            feats = model.extract_retrieval_compose(batch_imgs, processed_mods)
            all_queries.append(feats.cpu().numpy())
            imgs, mods = [], []
    all_queries = np.concatenate(all_queries, axis=0)

    all_targets = []
    imgs = []
    for idx, t in enumerate(tqdm(test_targets, desc=f"FashionIQ-{category} gallery")):
        imgs.append(t["target_img_data"])
        if len(imgs) >= batch_size or idx == len(test_targets) - 1:
            batch_imgs = _to_batch_tensor(imgs, device)
            feats = model.extract_retrieval_target(batch_imgs)
            all_targets.append(feats.cpu().numpy())
            imgs = []
    all_targets = np.concatenate(all_targets, axis=0)

    sims = compute_max_sim_matrix(all_queries, all_targets)

    target_id_to_pos = {t["target_img_id"]: pos for pos, t in enumerate(test_targets)}
    for i, q in enumerate(test_queries):
        src_pos = target_id_to_pos.get(q["source_img_id"])
        if src_pos is not None:
            sims[i, src_pos] = -1e10

    nn_result = np.argsort(-sims, axis=-1)[:, :50]
    metrics = []
    for k in (10, 50):
        hits = sum(
            1
            for i, nns in enumerate(nn_result)
            if target_id_to_pos[test_queries[i]["target_img_id"]] in nns[:k]
        )
        metrics.append((f"{category}_r{k}", 100.0 * hits / len(nn_result)))
    return metrics


@torch.no_grad()
def evaluate_fashioniq(model, dataset, txt_processors, batch_size=128, device=None):
    results = {}
    r10_list, r50_list = [], []

    for category in datasets.FashionIQ.CATEGORIES:
        cat_metrics = evaluate_fashioniq_category(
            model=model,
            dataset=dataset,
            category=category,
            txt_processors=txt_processors,
            batch_size=batch_size,
            device=device,
        )
        for name, val in cat_metrics:
            results[name] = val
            if name.endswith("_r10"):
                r10_list.append(val)
            elif name.endswith("_r50"):
                r50_list.append(val)

    results["avg_r10"] = float(np.mean(r10_list))
    results["avg_r50"] = float(np.mean(r50_list))
    results["avg"] = float(0.5 * (results["avg_r10"] + results["avg_r50"]))
    return results


@torch.no_grad()
def evaluate_cirr_val(model, dataset, txt_processors, batch_size=128, device=None):
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    val_queries = dataset.val_queries
    val_targets = dataset.val_targets

    all_queries = []
    imgs, mods = [], []
    for idx, q in enumerate(tqdm(val_queries, desc="CIRR-val queries")):
        imgs.append(q["source_img_data"])
        mods.append(q["mod"]["str"])
        if len(imgs) >= batch_size or idx == len(val_queries) - 1:
            batch_imgs = _to_batch_tensor(imgs, device)
            processed_mods = [txt_processors["eval"](c) for c in mods]
            feats = model.extract_retrieval_compose(batch_imgs, processed_mods)
            all_queries.append(feats.cpu().numpy())
            imgs, mods = [], []
    all_queries = np.concatenate(all_queries, axis=0)

    all_targets = []
    imgs = []
    for idx, t in enumerate(tqdm(val_targets, desc="CIRR-val gallery")):
        imgs.append(t["target_img_data"])
        if len(imgs) >= batch_size or idx == len(val_targets) - 1:
            batch_imgs = _to_batch_tensor(imgs, device)
            feats = model.extract_retrieval_target(batch_imgs)
            all_targets.append(feats.cpu().numpy())
            imgs = []
    all_targets = np.concatenate(all_targets, axis=0)

    sims = compute_max_sim_matrix(all_queries, all_targets)

    target_id_to_pos = {t["target_img_id"]: pos for pos, t in enumerate(val_targets)}
    for i, q in enumerate(val_queries):
        sims[i, target_id_to_pos[q["source_img_id"]]] = -1e10

    nn_result = np.argsort(-sims, axis=-1)
    metrics = {}

    for k in (1, 5, 10, 50):
        hits = sum(
            1
            for i, nns in enumerate(nn_result)
            if target_id_to_pos[val_queries[i]["target_img_id"]] in nns[:k]
        )
        metrics[f"cirr_r{k}"] = 100.0 * hits / len(nn_result)

    for k in (1, 2, 3):
        hits = 0
        for i, nns in enumerate(nn_result):
            subset_pos = np.array([target_id_to_pos[idx] for idx in val_queries[i]["subset_id"]])
            subset_mask = np.isin(nns, subset_pos)
            subset_ranked = nns[subset_mask]
            if target_id_to_pos[val_queries[i]["target_img_id"]] in subset_ranked[:k]:
                hits += 1
        metrics[f"cirr_subset_r{k}"] = 100.0 * hits / len(nn_result)

    metrics["cirr_avg"] = 0.5 * (metrics["cirr_r5"] + metrics["cirr_subset_r1"])
    return metrics


@torch.no_grad()
def generate_cirr_test_submission(model, dataset, save_dir, name, txt_processors, batch_size=128, device=None):
    """Export CIRR test1 submission JSON files for official evaluation server."""
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    test_queries = dataset.test_queries
    all_queries = []
    imgs, mods, pairids, subsets, ref_names = [], [], [], [], []

    for idx, q in enumerate(tqdm(test_queries, desc="CIRR-test1 queries")):
        imgs.append(q["reference_data"])
        mods.append(q["mod"])
        pairids.append(q["pairid"])
        ref_names.append(q["reference_name"])
        subsets.append(list(q["subset"]))
        if len(imgs) >= batch_size or idx == len(test_queries) - 1:
            batch_imgs = _to_batch_tensor(imgs, device)
            processed_mods = [txt_processors["eval"](c) for c in mods]
            feats = model.extract_retrieval_compose(batch_imgs, processed_mods)
            all_queries.append(feats.cpu().numpy())
            imgs, mods = [], []
    all_queries = np.concatenate(all_queries, axis=0)

    candidate_names = dataset.test_name_list
    candidate_imgs = dataset.test_img_data
    candidate_features = []
    imgs = []
    for idx, img_data in enumerate(tqdm(candidate_imgs, desc="CIRR-test1 gallery")):
        imgs.append(img_data)
        if len(imgs) >= batch_size or idx == len(candidate_imgs) - 1:
            batch_imgs = _to_batch_tensor(imgs, device)
            feats = model.extract_retrieval_target(batch_imgs)
            candidate_features.append(feats.cpu().numpy())
            imgs = []
    candidate_features = np.concatenate(candidate_features, axis=0)

    sims = compute_max_sim_matrix(all_queries, candidate_features)

    name_to_idx = {n: i for i, n in enumerate(candidate_names)}
    for i, q in enumerate(test_queries):
        sims[i, name_to_idx[q["reference_name"]]] = -1e10

    sorted_inds = np.argsort(-sims, axis=-1)
    sorted_ind_names = np.array(candidate_names)[sorted_inds]

    ref_arr = np.repeat(np.array(ref_names)[:, None], len(candidate_names), axis=1)
    mask = sorted_ind_names != ref_arr
    sorted_ind_names = sorted_ind_names[mask].reshape(len(test_queries), len(candidate_names) - 1)

    subset_arr = np.array(subsets)
    subset_mask = (sorted_ind_names[..., None] == subset_arr[:, None, :]).sum(-1).astype(bool)
    sorted_subset_names = sorted_ind_names[subset_mask].reshape(len(test_queries), -1)

    general_sub = {"version": "rc2", "metric": "recall"}
    subset_sub = {"version": "rc2", "metric": "recall_subset"}
    general_sub.update(
        {str(int(pid)): pred[:50].tolist() for pid, pred in zip(pairids, sorted_ind_names)}
    )
    subset_sub.update(
        {str(int(pid)): pred[:3].tolist() for pid, pred in zip(pairids, sorted_subset_names)}
    )

    os.makedirs(save_dir, exist_ok=True)
    recall_path = os.path.join(save_dir, f"CIRR_pred_ranks_recall{name}.json")
    subset_path = os.path.join(save_dir, f"CIRR_pred_ranks_recall_subset{name}.json")
    with open(recall_path, "w", encoding="utf-8") as f:
        json.dump(general_sub, f, sort_keys=True)
    with open(subset_path, "w", encoding="utf-8") as f:
        json.dump(subset_sub, f, sort_keys=True)

    logger.info("Saved CIRR submission files to %s and %s", recall_path, subset_path)
    return recall_path, subset_path


def load_trained_model(checkpoint_path, device, scene_graph_path=None):
    from lavis.models import load_model_and_preprocess

    model, _, txt_processors = load_model_and_preprocess(
        name="Blip2QformerCir", model_type="pretrain", is_eval=True, device=device
    )
    load_kwargs = {"map_location": device}
    if "weights_only" in inspect.signature(torch.load).parameters:
        load_kwargs["weights_only"] = False
    ckpt = torch.load(checkpoint_path, **load_kwargs)

    scene_graphs = None
    if scene_graph_path and os.path.exists(scene_graph_path):
        with open(scene_graph_path, "rb") as f:
            scene_graphs = pickle.load(f)

    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        cfg = ckpt.get("config", {})
        if cfg.get("use_psfe", False) and scene_graphs is not None:
            model.init_psfe(
                scene_graphs=scene_graphs,
                num_heads=cfg.get("psfe_num_heads", 4),
                local_gat_layers=cfg.get("local_gat_layers", 1),
                global_gat_layers=cfg.get("global_gat_layers", 3),
                gat_heads=cfg.get("gat_heads", 16),
                dropout=cfg.get("psfe_dropout", 0.1),
            )
        if cfg.get("use_dmd_mal", False):
            model.init_dmd(
                num_prototypes=cfg.get("num_prototypes", 64),
                tau_ctx=cfg.get("tau_ctx", 0.1),
                gmm_threshold=cfg.get("gmm_threshold", 0.5),
                mfp_threshold=cfg.get("mfp_threshold", 0.5),
            )
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
    else:
        model = ckpt
        if scene_graphs is not None:
            model.scene_graphs = scene_graphs

    model = model.to(device).eval()
    return model, txt_processors


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ELEMENT on FashionIQ or CIRR.")
    parser.add_argument("--dataset", type=str, required=True, choices=["fashioniq", "cirr"])
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--scene_graph_path", type=str, default=None)
    parser.add_argument("--split", type=str, default="val", choices=["val", "test1"])
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--output_dir", type=str, default="./outputs/eval")
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    model, txt_processors = load_trained_model(
        checkpoint_path=args.checkpoint,
        device=device,
        scene_graph_path=args.scene_graph_path,
    )
    preprocess = targetpad_transform(target_ratio=1.25, dim=224)

    if args.dataset == "fashioniq":
        dataset = datasets.FashionIQ(
            path=args.data_path, transform=preprocess, noise_ratio=0.0, split="original-split"
        )
        metrics = evaluate_fashioniq(
            model=model,
            dataset=dataset,
            txt_processors=txt_processors,
            batch_size=args.batch_size,
            device=device,
        )
        logger.info("FashionIQ Validation Results:\n%s", json.dumps(metrics, indent=2))
    else:
        dataset = datasets.CIRR(
            path=args.data_path,
            transform=preprocess,
            noise_ratio=0.0,
            load_val=(args.split == "val"),
            load_test=(args.split == "test1"),
        )
        if args.split == "val":
            metrics = evaluate_cirr_val(
                model=model,
                dataset=dataset,
                txt_processors=txt_processors,
                batch_size=args.batch_size,
                device=device,
            )
            logger.info("CIRR Validation Results:\n%s", json.dumps(metrics, indent=2))
        else:
            generate_cirr_test_submission(
                model=model,
                dataset=dataset,
                save_dir=args.output_dir,
                name="_test1",
                txt_processors=txt_processors,
                batch_size=args.batch_size,
                device=device,
            )


if __name__ == "__main__":
    main()
