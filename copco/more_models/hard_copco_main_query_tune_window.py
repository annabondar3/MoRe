

import os
import json
import copy
import random
from itertools import product
from collections import deque

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from transformers import AutoTokenizer
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder

from utils_2 import *
from model import Eyettention


def set_all_seeds(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one_fold_and_eval_test(
    *,
    cf_base: dict,
    w0: int,
    w1: int,
    fold_indx: int,
    args,
    split_list,
    train_idx,
    test_idx,
    word_info_df,
    eyemovement_df,
    reader_list,
    sn_list,
    le,
    device
):
    """
    Keeps your splitting logic intact.
    Returns: (test_nll_mean, best_val_loss)
    """
    cf = copy.deepcopy(cf_base)

    # NEW: group-specific windows for this run
    cf["window_width_group0"] = int(w0)
    cf["window_width_group1"] = int(w1)

    # (optional fallback; harmless if model ignores it)
    cf["window"] = max(int(w0), int(w1))

    list_train = [split_list[i] for i in train_idx]
    list_test  = [split_list[i] for i in test_idx]

    # val split inside train (exactly your logic: first split only)
    kf_val = KFold(n_splits=cf["n_folds"], shuffle=True, random_state=0)
    for train_index, val_index in kf_val.split(list_train):
        break
    list_train_net = [list_train[i] for i in train_index]
    list_val_net   = [list_train[i] for i in val_index]

    # keep your test_mode logic intact
    if args.test_mode == 'text':
        sn_list_train = list_train_net
        sn_list_val   = list_val_net
        sn_list_test  = list_test
        reader_list_train, reader_list_val = reader_list, reader_list

        if cf['test_population'] == 'all':
            reader_list_test = reader_list
        elif cf['test_population'] == 'dyslexic':
            reader_list_test = load_copco_participant_group('dyslexic')
        elif cf['test_population'] == 'L1':
            reader_list_test = load_copco_participant_group('L1')
        elif cf['test_population'] == 'L2':
            reader_list_test = load_copco_participant_group('L2')
        else:
            raise ValueError(f"Unknown test_population={cf['test_population']}")

    elif args.test_mode == 'subject':
        reader_list_train = list_train_net
        reader_list_val   = list_val_net
        reader_list_test  = list_test
        sn_list_train, sn_list_val, sn_list_test = sn_list, sn_list, sn_list
    else:
        raise ValueError(f"Unknown test_mode={args.test_mode}")

    tokenizer = AutoTokenizer.from_pretrained(cf['model_pretrained'], fast=True)

    dataset_train = copcodataset(word_info_df, eyemovement_df, cf, reader_list_train, sn_list_train, tokenizer)
    train_loader  = DataLoader(dataset_train, batch_size=cf["batch_size"], shuffle=True, drop_last=True)

    dataset_val = copcodataset(word_info_df, eyemovement_df, cf, reader_list_val, sn_list_val, tokenizer)
    val_loader  = DataLoader(dataset_val, batch_size=cf["batch_size"], shuffle=False, drop_last=True)

    dataset_test = copcodataset(word_info_df, eyemovement_df, cf, reader_list_test, sn_list_test, tokenizer)
    test_loader  = DataLoader(dataset_test, batch_size=cf["batch_size"], shuffle=False, drop_last=False)

    # z-score normalisation stats (train only)
    fix_dur_mean, fix_dur_std = calculate_mean_std(dataloader=train_loader, feat_key="sp_fix_dur", padding_value=0, scale=1000)
    landing_pos_mean, landing_pos_std = calculate_mean_std(dataloader=train_loader, feat_key="sp_landing_pos", padding_value=0)
    sn_word_len_mean, sn_word_len_std = calculate_mean_std(dataloader=train_loader, feat_key="sn_word_len")

    dnn = Eyettention(cf).to(device)
    optimizer = Adam(dnn.parameters(), lr=cf["lr"])
    ce_loss = nn.CrossEntropyLoss(reduction="none")

    best_val = float("inf")
    best_state = None
    best_ep = 0
    av_score = deque(maxlen=100)

    # ---- TRAIN ----
    for episode_i in range(cf["n_epochs"] + 1):
        dnn.train()
        av_score.clear()

        for batchh in train_loader:
            sn_input_ids = batchh["sn_input_ids"].to(device)
            sn_attention_mask = batchh["sn_attention_mask"].to(device)
            word_ids_sn = batchh["word_ids_sn"].to(device)
            sn_word_len = batchh["sn_word_len"].to(device)

            sp_input_ids = batchh["sp_input_ids"].to(device)
            sp_attention_mask = batchh["sp_attention_mask"].to(device)
            word_ids_sp = batchh["word_ids_sp"].to(device)

            sp_pos = batchh["sp_pos"].to(device)
            sp_landing_pos = batchh["sp_landing_pos"].to(device)
            sp_fix_dur = (batchh["sp_fix_dur"] / 1000).to(device)

            # normalise gaze features
            mask = ~torch.eq(sp_fix_dur, 0)
            sp_fix_dur = (sp_fix_dur - fix_dur_mean) / fix_dur_std * mask
            sp_landing_pos = (sp_landing_pos - landing_pos_mean) / landing_pos_std * mask
            sp_fix_dur = torch.nan_to_num(sp_fix_dur)
            sp_landing_pos = torch.nan_to_num(sp_landing_pos)

            sn_word_len = (sn_word_len - sn_word_len_mean) / sn_word_len_std
            sn_word_len = torch.nan_to_num(sn_word_len)

            # IMPORTANT: pass group_id so your per-sample window code can use it
            if "group_id" not in batchh:
                raise KeyError("batchh does not contain 'group_id' but tuning requires it.")
            group_id = batchh["group_id"].to(device).long()

            optimizer.zero_grad()

            dnn_out, _ = dnn(
                sn_emd=sn_input_ids,
                sn_mask=sn_attention_mask,
                sp_emd=sp_input_ids,
                sp_pos=sp_pos,
                word_ids_sn=word_ids_sn,
                word_ids_sp=word_ids_sp,
                sp_fix_dur=sp_fix_dur,
                sp_landing_pos=sp_landing_pos,
                sn_word_len=sn_word_len,
                group_id=group_id
            )
            dnn_out = dnn_out.permute(0, 2, 1)

            pad_mask, label = load_label(sp_pos, cf, le, device)
            batch_error = torch.mean(torch.masked_select(ce_loss(dnn_out, label), ~pad_mask))

            batch_error.backward()
            gradient_clipping(dnn, cf["max_grad_norm"])
            optimizer.step()

            av_score.append(batch_error.detach().to('cpu').item())

        # ---- VAL ----
        dnn.eval()
        val_losses = []
        with torch.no_grad():
            for batchh in val_loader:
                sn_input_ids = batchh["sn_input_ids"].to(device)
                sn_attention_mask = batchh["sn_attention_mask"].to(device)
                word_ids_sn = batchh["word_ids_sn"].to(device)
                sn_word_len = batchh["sn_word_len"].to(device)

                sp_input_ids = batchh["sp_input_ids"].to(device)
                sp_attention_mask = batchh["sp_attention_mask"].to(device)
                word_ids_sp = batchh["word_ids_sp"].to(device)

                sp_pos = batchh["sp_pos"].to(device)
                sp_landing_pos = batchh["sp_landing_pos"].to(device)
                sp_fix_dur = (batchh["sp_fix_dur"] / 1000).to(device)

                mask = ~torch.eq(sp_fix_dur, 0)
                sp_fix_dur = (sp_fix_dur - fix_dur_mean) / fix_dur_std * mask
                sp_landing_pos = (sp_landing_pos - landing_pos_mean) / landing_pos_std * mask
                sp_fix_dur = torch.nan_to_num(sp_fix_dur)
                sp_landing_pos = torch.nan_to_num(sp_landing_pos)

                sn_word_len = (sn_word_len - sn_word_len_mean) / sn_word_len_std
                sn_word_len = torch.nan_to_num(sn_word_len)

                if "group_id" not in batchh:
                    raise KeyError("batchh does not contain 'group_id' but tuning requires it.")
                group_id = batchh["group_id"].to(device).long()

                dnn_out, _ = dnn(
                    sn_emd=sn_input_ids,
                    sn_mask=sn_attention_mask,
                    sp_emd=sp_input_ids,
                    sp_pos=sp_pos,
                    word_ids_sn=word_ids_sn,
                    word_ids_sp=word_ids_sp,
                    sp_fix_dur=sp_fix_dur,
                    sp_landing_pos=sp_landing_pos,
                    sn_word_len=sn_word_len,
                    group_id=group_id
                )
                dnn_out = dnn_out.permute(0, 2, 1)

                pad_mask, label = load_label(sp_pos, cf, le, device)
                v = torch.mean(torch.masked_select(ce_loss(dnn_out, label), ~pad_mask)).item()
                val_losses.append(v)

        mean_val = float(np.mean(val_losses))

        if mean_val < best_val:
            best_val = mean_val
            best_state = copy.deepcopy(dnn.state_dict())
            best_ep = episode_i
        else:
            if episode_i - best_ep >= cf["earlystop_patience"]:
                break

    # ---- TEST ----
    if best_state is not None:
        dnn.load_state_dict(best_state)
    dnn.eval()

    res_llh = []
    with torch.no_grad():
        for batchh in test_loader:
            sn_input_ids = batchh["sn_input_ids"].to(device)
            sn_attention_mask = batchh["sn_attention_mask"].to(device)
            word_ids_sn = batchh["word_ids_sn"].to(device)
            sn_word_len = batchh["sn_word_len"].to(device)

            sp_input_ids = batchh["sp_input_ids"].to(device)
            sp_attention_mask = batchh["sp_attention_mask"].to(device)
            word_ids_sp = batchh["word_ids_sp"].to(device)

            sp_pos = batchh["sp_pos"].to(device)
            sp_landing_pos = batchh["sp_landing_pos"].to(device)
            sp_fix_dur = (batchh["sp_fix_dur"] / 1000).to(device)

            mask = ~torch.eq(sp_fix_dur, 0)
            sp_fix_dur = (sp_fix_dur - fix_dur_mean) / fix_dur_std * mask
            sp_landing_pos = (sp_landing_pos - landing_pos_mean) / landing_pos_std * mask
            sp_fix_dur = torch.nan_to_num(sp_fix_dur)
            sp_landing_pos = torch.nan_to_num(sp_landing_pos)

            sn_word_len = (sn_word_len - sn_word_len_mean) / sn_word_len_std
            sn_word_len = torch.nan_to_num(sn_word_len)

            if "group_id" not in batchh:
                raise KeyError("batchh does not contain 'group_id' but tuning requires it.")
            group_id = batchh["group_id"].to(device).long()

            dnn_out, _ = dnn(
                sn_emd=sn_input_ids,
                sn_mask=sn_attention_mask,
                sp_emd=sp_input_ids,
                sp_pos=sp_pos,
                word_ids_sn=word_ids_sn,
                word_ids_sp=word_ids_sp,
                sp_fix_dur=sp_fix_dur,
                sp_landing_pos=sp_landing_pos,
                sn_word_len=sn_word_len,
                group_id=group_id
            )

            probs = torch.softmax(dnn_out, dim=2).detach().to("cpu").numpy()

            pad_mask_cpu, label_cpu = load_label(sp_pos, cf, le, "cpu")
            llh_batch = eval_log_llh(probs, label_cpu, pad_mask_cpu)  # log-likelihoods
            res_llh.append(np.array(llh_batch))

    res_llh = np.concatenate(res_llh).ravel()
    test_nll = float(-np.mean(res_llh))  # NLL = -log-likelihood
    return test_nll, best_val


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--test_mode', type=str, default='text')
    parser.add_argument('--atten_type', type=str, default='local-g')
    parser.add_argument('--save_data_folder', type=str, default='./results/CopCo/dyslexia/more_models/hard')
    parser.add_argument('--max_pred_len', type=int, default=120)
    parser.add_argument('--gpu', type=int, default=0)

    # candidates for BOTH groups (grid will be candidates x candidates)
    parser.add_argument('--windows', type=str, default='1,2,3',
                        help='Comma-separated candidates, e.g. "1,2,3"')

    parser.add_argument('--seed', type=int, default=0)

    args = parser.parse_args()

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    set_all_seeds(args.seed)

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)

    window_list = [int(x.strip()) for x in args.windows.split(',') if x.strip()]
    grid = list(product(window_list, window_list))  # (w0, w1)

    # ---- BASE CONFIG ----
    cf_base = {
        "model_pretrained": "vesteinn/DanskBERT",
        "lr": 1e-3,
        "n_epochs": 1000,
        "n_folds": 5,
        "dataset": "copco",
        "atten_type": args.atten_type,
        "batch_size": 256,
        'decoder_routing': True,
        "window_width_group0": None,
        "window_width_group1": None,
        "group_split": 'dyslexic',
        "more": "more_hard",
        "test_population": "all",
        "max_sn_len": 120,
        "max_sn_token": 200,
        "max_sp_len": 140,
        "max_sp_token": 390,
        "norm_type": "z-score",
        "earlystop_patience": 20,
        "max_pred_len": args.max_pred_len,
        "max_grad_norm": 10,
        # fallback
        "window": 1,
    }

    os.makedirs(args.save_data_folder, exist_ok=True)

    # label encoder (same logic)
    le = LabelEncoder()
    le.fit(np.append(np.arange(-cf_base["max_sn_len"] + 3, cf_base["max_sn_len"] - 1),
                     cf_base["max_sn_len"] - 1))

    # load corpus
    word_info_df, _, eyemovement_df = load_corpus(cf_base["dataset"])

    # keep your lists logic intact
    reader_list = load_copco_participant_group('L1, dyslexic')
    sn_list = np.unique(word_info_df.sentenceid.values).tolist()

    if args.test_mode == 'text':
        split_list = sn_list
    elif args.test_mode == 'subject':
        split_list = reader_list
    else:
        raise ValueError(f"Unknown test_mode={args.test_mode}")

    kf = KFold(n_splits=cf_base["n_folds"], shuffle=True, random_state=args.seed)

    results = {
        "metric": "test_nll = -mean(log_likelihood)",
        "test_mode": args.test_mode,
        "atten_type": args.atten_type,
        "test_population": cf_base["test_population"],
        "candidates": window_list,
        "per_combo": {}
    }

    best_combo = None
    best_mean = float("inf")

    for (w0, w1) in grid:
        fold_nlls = []
        fold_vals = []

        for fold_indx, (train_idx, test_idx) in enumerate(kf.split(split_list)):
            test_nll, best_val = train_one_fold_and_eval_test(
                cf_base=cf_base,
                w0=w0,
                w1=w1,
                fold_indx=fold_indx,
                args=args,
                split_list=split_list,
                train_idx=train_idx,
                test_idx=test_idx,
                word_info_df=word_info_df,
                eyemovement_df=eyemovement_df,
                reader_list=reader_list,
                sn_list=sn_list,
                le=le,
                device=device
            )
            fold_nlls.append(test_nll)
            fold_vals.append(best_val)
            print(f"[w0={w0}, w1={w1}] fold {fold_indx}: test_nll={test_nll:.6f}, best_val={best_val:.6f}")

        mean_nll = float(np.mean(fold_nlls))
        se_nll = float(np.std(fold_nlls, ddof=1) / np.sqrt(len(fold_nlls)))

        key = f"w0={w0}_w1={w1}"
        results["per_combo"][key] = {
            "w0": w0,
            "w1": w1,
            "fold_test_nll": fold_nlls,
            "mean_test_nll": mean_nll,
            "se_test_nll": se_nll,
            "fold_best_val_loss": fold_vals,
            "mean_best_val_loss": float(np.mean(fold_vals)),
        }

        print(f"==> (w0={w0}, w1={w1}): mean_test_nll={mean_nll:.6f} (SE={se_nll:.6f})")

        if mean_nll < best_mean:
            best_mean = mean_nll
            best_combo = (w0, w1)

    best_key = f"w0={best_combo[0]}_w1={best_combo[1]}"
    results["best"] = {
        "w0": best_combo[0],
        "w1": best_combo[1],
        "mean_test_nll": best_mean,
        "se_test_nll": results["per_combo"][best_key]["se_test_nll"],
    }

    out_path = os.path.join(args.save_data_folder, "tuning_windows_test_nll_hard_L1_dysl.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\nBEST COMBO:")
    print(results["best"])
    print(f"\nSaved tuning results to: {out_path}")
