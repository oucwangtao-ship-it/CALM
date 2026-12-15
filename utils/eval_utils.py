import os
import torch
import logging
import numpy as np
from typing import Union
from datasets.imagenet_subsets import IMAGENET_D_MAPPING
import wandb

logger = logging.getLogger(__name__)


def split_results_by_domain(domain_dict: dict, data: list, predictions: torch.tensor):
    """
    Separates the label prediction pairs by domain
    Input:
        domain_dict: Dictionary, where the keys are the domain names and the values are lists with pairs [[label1, prediction1], ...]
        data: List containing [images, labels, domains, ...]
        predictions: Tensor containing the predictions of the model
    Returns:
        domain_dict: Updated dictionary containing the domain seperated label prediction pairs
    """

    labels, domains = data[1], data[2]
    assert predictions.shape[0] == labels.shape[0], "The batch size of predictions and labels does not match!"

    for i in range(labels.shape[0]):
        if domains[i] in domain_dict.keys():
            domain_dict[domains[i]].append([labels[i].item(), predictions[i].item()])
        else:
            domain_dict[domains[i]] = [[labels[i].item(), predictions[i].item()]]

    return domain_dict


def eval_domain_dict(domain_dict: dict, domain_seq: list):
    """
    Print detailed results for each domain. This is useful for settings where the domains are mixed
    Input:
        domain_dict: Dictionary containing the labels and predictions for each domain
        domain_seq: Order to print the results (if all domains are contained in the domain dict)
    """
    correct = []
    num_samples = []
    avg_error_domains = []
    domain_names = domain_seq if all([dname in domain_seq for dname in domain_dict.keys()]) else domain_dict.keys()
    logger.info(f"Splitting the results by domain...")
    for key in domain_names:
        label_prediction_arr = np.array(domain_dict[key])  # rows: samples, cols: (label, prediction)
        correct.append((label_prediction_arr[:, 0] == label_prediction_arr[:, 1]).sum())
        num_samples.append(label_prediction_arr.shape[0])
        accuracy = correct[-1] / num_samples[-1]
        error = 1 - accuracy
        avg_error_domains.append(error)
        logger.info(f"{key:<20} error: {error:.2%}")
    logger.info(f"Average error across all domains: {sum(avg_error_domains) / len(avg_error_domains):.2%}")
    # The error across all samples differs if each domain contains different amounts of samples
    logger.info(f"Error over all samples: {1 - sum(correct) / sum(num_samples):.2%}")


def get_accuracy(model: torch.nn.Module,
                 data_loader: torch.utils.data.DataLoader,
                 dataset_name: str,
                 domain_name: str,
                 setting: str,
                 domain_dict: dict,
                 print_every: int,
                 device: Union[str, torch.device],
                 global_idx: int = 0,
                 use_wandb: bool = False,
                 cfg=None):

    num_correct = 0.
    num_correct_dict = {}
    num_samples = 0
    batch_idx = global_idx  # keep track of the global batch index across multiple domains
    _pb_csv = getattr(cfg, "PER_BATCH_CSV", "") if cfg is not None else ""
    _pb_rows = []
    _p0c_csv = getattr(cfg, "P0C_CSV", "") if cfg is not None else ""
    _p0c_rows = []
    _ps_npz = getattr(cfg, "PER_SAMPLE_NPZ", "") if cfg is not None else ""
    _ps_logits, _ps_labels = {}, []
    _P0C_KEYS = ("disp", "disp_std", "disp_rel", "straight", "bend",
                 "disagree_rt", "disagree_re", "ent_test", "ent_ema", "ent_rf")
    with torch.no_grad():
        for i, data in enumerate(data_loader):
            batch_idx += 1
            imgs, labels = data[0], data[1]
            if cfg.DATA_Paired: # used for DDA or SDA
                syn_imgs = data[-2]
                paired_imgs = torch.cat([imgs, syn_imgs], dim=0)
                output = model(paired_imgs.to(device))
            else:
                output = model([img.to(device) for img in imgs]) if isinstance(imgs, list) else model(imgs.to(device))

            if _p0c_csv:
                # per-batch diagnostics attached to the method (same (domain, batch) keys as the accuracy CSV)
                _m = model.module if isinstance(model, torch.nn.DataParallel) else model
                _sig = getattr(_m, "_p0c_signals", None)
                if _sig is not None:
                    _p0c_rows.append((domain_name, i, batch_idx, _sig))

            if isinstance(output, dict):
                batch_metrics = {}
                for key, value in output.items():
                    predictions = value.argmax(1)
                    if dataset_name == "imagenet_d" and domain_name != "none":
                        mapping_vector = list(IMAGENET_D_MAPPING.values())
                        predictions = torch.tensor([mapping_vector[pred] for pred in predictions], device=device)
                    if key not in num_correct_dict:
                        num_correct_dict[key] = 0.0
                    
                    correct = (predictions == labels.to(device)).float().sum().item()
                    num_correct_dict[key] += correct

                    batch_acc = correct / (imgs[0].shape[0] if isinstance(imgs, list) else imgs.shape[0])
                    batch_metrics[f"accuracy/batch_{key}"] = batch_acc
                    if _pb_csv:
                        _pb_rows.append((domain_name, i, batch_idx, key, batch_acc))
                    if _ps_npz:
                        _ps_logits.setdefault(key, []).append(value.detach().float().cpu().numpy())
                if _ps_npz:
                    _ps_labels.append(labels.detach().cpu().numpy())
                if use_wandb:
                    wandb.log(batch_metrics, step=batch_idx)
            else:
                predictions = output.argmax(1)
                if dataset_name == "imagenet_d" and domain_name != "none":
                    mapping_vector = list(IMAGENET_D_MAPPING.values())
                    predictions = torch.tensor([mapping_vector[pred] for pred in predictions], device=device)
                if 'default' not in num_correct_dict:
                    num_correct_dict['default'] = 0.0
                num_correct_dict['default'] += (predictions == labels.to(device)).float().sum().item()

                correct = (predictions == labels.to(device)).float().sum().item()
                batch_acc = correct / (imgs[0].shape[0] if isinstance(imgs, list) else imgs.shape[0])
                if use_wandb:
                    wandb.log({"accuracy/batch_default": batch_acc}, step=batch_idx)


            if "mixed_domains" in setting and len(data) >= 3:
                domain_dict = split_results_by_domain(domain_dict, data, predictions)

            # track progress
            num_samples += imgs[0].shape[0] if isinstance(imgs, list) else imgs.shape[0]
            if print_every > 0 and (i+1) % print_every == 0:
                logger.info(f"#batches={i+1:<6} #samples={num_samples:<9} error = {1 - num_correct / num_samples:.2%}")

            if dataset_name == "ccc" and num_samples >= 7500000:
                break

    if _pb_csv and _pb_rows:
        mode = "a" if os.path.exists(_pb_csv) else "w"
        with open(_pb_csv, mode) as f:
            if mode == "w":
                f.write("domain,local_batch,global_batch,key,acc\n")
            for row in _pb_rows:
                f.write(f"{row[0]},{row[1]},{row[2]},{row[3]},{row[4]:.6f}\n")

    if _p0c_csv and _p0c_rows:
        mode = "a" if os.path.exists(_p0c_csv) else "w"
        with open(_p0c_csv, mode) as f:
            if mode == "w":
                f.write("domain,local_batch,global_batch," + ",".join(_P0C_KEYS) + "\n")
            for dom, lb, gb, sig in _p0c_rows:
                vals = ",".join(f"{sig.get(k, float('nan')):.6f}" for k in _P0C_KEYS)
                f.write(f"{dom},{lb},{gb},{vals}\n")

    _ps_only = os.environ.get('CAST_DUMP_ONLY', '')
    if _ps_npz and _ps_labels and (not _ps_only or str(domain_name) in _ps_only.split(',')):
        import numpy as np
        _ps_path = str(_ps_npz).replace("{domain}", str(domain_name))
        np.savez(_ps_path, labels=np.concatenate(_ps_labels),
                 **{k: np.concatenate(v, axis=0) for k, v in _ps_logits.items()})
        logger.info(f"[PER_SAMPLE_NPZ] saved {_ps_path}: keys={sorted(_ps_logits)} "
                    f"samples={int(sum(len(x) for x in _ps_labels))}")

    accuracy_dict = {key: num_correct / num_samples for key, num_correct in num_correct_dict.items()}
    return accuracy_dict, domain_dict, num_samples, batch_idx
