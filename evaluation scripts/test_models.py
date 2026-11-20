from utils_2 import *
from sklearn.model_selection import KFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from model import EyettentionGroupEmbedding, MoRe as MoReFull
from model_reduced_params import MoRe_reduced as MoReReduced
from sklearn.preprocessing import LabelEncoder
import pickle
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import argparse
import subprocess
import sys
import time

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

# BASE_FOLDER = "results/CopCo_text"

parser = argparse.ArgumentParser(description='run MoRe on CopCo dataset')
parser.add_argument("--test_mode", choices=["text", "subject"], required=True)
parser.add_argument("--dataset", choices=["copco", "celer"], required=True)
parser.add_argument(
    "--model_variant",
    choices=["full", "reduced"],
    default="full",
    help="Model architecture to instantiate for evaluation.",
)
parser.add_argument("--gpu", type=int, default=0)
parser.add_argument(
    "--gpus",
    default=None,
    help="Optional comma-separated GPU ids. Distributes evaluation configs across GPUs.",
)
parser.add_argument("--base_folder", type=str, required=True)
parser.add_argument(
    "--test_populations",
    default=None,
    help="Optional comma-separated population filter, e.g. L1,L2.",
)
parser.add_argument(
    "--more",
    default="all",
    help="Comma-separated subset: baseline,hard,hard_shared,soft,soft_shared, all, or none.",
)
parser.add_argument(
    "--include_group_embedding_baseline",
    action="store_true",
    help="Evaluate the Eyettention reader-group embedding baseline.",
)
parser.add_argument(
    "--routings",
    default="all",
    help="Comma-separated subset: query,decoder,full or all.",
)
parser.add_argument(
    "--splits",
    default="all",
    help="Comma-separated subset. CELER: l1_l2,l1_l2h_l2l. CopCo: all,l1_dysl,l1_l2.",
)
# parser.add_argument("--max_pred_len", type=int, default=None)


args = parser.parse_args()


base_folder = args.base_folder
GPU = args.gpu
MoRe = MoReReduced if args.model_variant == "reduced" else MoReFull
requested_test_populations = None
if args.test_populations:
    requested_test_populations = {
        value.strip() for value in args.test_populations.split(",") if value.strip()
    }

OUT_CSV = os.path.join(
    base_folder,
    f'{args.dataset}_population_eval_summary_all_all_{args.test_mode}.csv',
)

def get_device(gpu=GPU):
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_default_tensor_type("torch.FloatTensor")

    if torch.cuda.is_available():
        device = f"cuda:{gpu}"
        torch.cuda.set_device(gpu)
    else:
        device = "cpu"

    print("Device:", device)
    return device

def strat_labels_from_utils(reader_list, group_split):
    """In case the new reader setting is used, it's needed to ensure that the readers from each group appear in the final test set for evaluation
    on each reader group and overall on all the groups. For this the stratified test set with readers from each group is created for each fold, no readers overlap
    across the folds"""

    reader_set = set(reader_list)
    if args.dataset =='copco':
        L2 = set(load_copco_participant_group("L2")) & reader_set
        dys = set(load_copco_participant_group("dyslexic")) & reader_set
        dysl_sev = set(load_copco_participant_group("dysl_sev")) & reader_set
        dysl_nsev = set(load_copco_participant_group("dysl_nsev")) & reader_set
        L1 = set(load_copco_participant_group("L1")) & reader_set

        labels = []
        for r in reader_list:
            if group_split == "L1_dysl_L2":
                if r in L2:
                    labels.append(2)
                elif r in dys:
                    labels.append(1)  # dyslexic readers are L1
                else:
                    labels.append(0)  # remaining = L1 non-dys
            elif group_split == "L1":
                labels.append(0 if r in L2 else 1)
            elif group_split == "dyslexic":
                labels.append(1 if r in dys else 0)
            elif group_split == "L1_dysl_sev_dysl_nsev":
                if r in dysl_sev:
                    labels.append(0)
                elif r in dysl_nsev:
                    labels.append(1)
                else:
                    labels.append(2)
            else:
                raise ValueError(group_split)

        return np.array(labels, dtype=int)

    if args.dataset == 'celer':
        reader_set = set(reader_list)

        L2 = set(load_celer_participant_group("L2")) & reader_set
        # dys = set(load_celer_participant_group("dyslexic")) & reader_set
        L1 = set(load_celer_participant_group("L1")) & reader_set

        # L2 readers with high profeciency scores
        L2_high_pr = set(load_celer_participant_group("L2_high")) & reader_set

        # L2 readers with low profeciency scores
        L2_low_pr = set(load_celer_participant_group("L2_low")) & reader_set

        labels = []
        for r in reader_list:
            # for binary split (L1 and L2): L2 are labeled as 0, L1 as 1
            if group_split == "L1_L2":
                if r in L2:
                    labels.append(0)
                else:
                    labels.append(1)

            # for non-binary split (L1, L2h, L2l): L1 as 0, L2h are labeled as 1, L2h are labeled as 2
            elif group_split == "L1_L2h_L2l":
                if r in L1:
                    labels.append(0)
                elif r in L2_high_pr:
                    labels.append(1)
                elif r in L2_low_pr:
                    labels.append(2)
            else:
                raise ValueError(group_split)

        return np.array(labels, dtype=int)



def group_id_to_name(cf):
    """Map dataset/group_split ids back to readable group names for reporting."""
    dataset = cf.get("dataset")
    gs = cf.get("group_split")

    if dataset == "copco":
        if gs == "L1_dysl_L2":
            return {0: "L1_non_dys", 1: "L1_dys", 2: "L2"}
        if gs == "L1_dysl_sev_dysl_nsev":
            return {0: "dysl_sev", 1: "dysl_nsev", 2: "L1_non_dys"}
        if gs == "L1":
            return {1: "L1", 0: "L2"}
        if gs == "dyslexic":
            return {0: "non_dyslexic", 1: "dyslexic"}
    elif dataset == "celer":
        if gs == "L1_L2":
            return {0: "L2", 1: "L1"}
        if gs == "L1_L2h_L2l":
            return {0: "L1", 1: "L2_high", 2: "L2_low"}

    return {}


def reader_group_counts(reader_ids, group_split):
    """Return reader counts per group label for sanity-checking subject splits."""
    y = strat_labels_from_utils(reader_ids, group_split)
    gid_name_map = group_id_to_name({"dataset": args.dataset, "group_split": group_split})
    unique, counts = np.unique(y, return_counts=True)
    return {
        gid_name_map.get(int(gid), f"gid_{int(gid)}"): int(count)
        for gid, count in zip(unique, counts)
    }


def get_routing_name(decoder, query):
    if decoder and not query:
        return "decoder"
    elif query and not decoder:
        return "query"
    elif decoder and query:
        return "full"
    else:
        return None


def get_reader_list(train_population):

    if args.dataset == 'copco':
        if train_population == "all":
            return load_copco_participant_group("all")
        elif train_population == "L1, dyslexic":
            return load_copco_participant_group("L1, dyslexic")
        elif train_population == "L1, dysl_sev, dysl_nsev":
            return load_copco_participant_group("L1, dysl_sev, dysl_nsev")
        elif train_population == "non-dyslexic":
            return load_copco_participant_group("non-dyslexic")
        else:
            raise KeyError(f"Unknown train_population: {train_population}")
    elif args.dataset == 'celer':
        if train_population == "all":
            return load_celer_participant_group("all")
        # elif train_population == "L1, dyslexic":
        #     return load_copco_participant_group("L1, dyslexic")
        # elif train_population == "non-dyslexic":
        #     return load_copco_participant_group("non-dyslexic")
        # else:
        #     raise KeyError(f"Unknown train_population: {train_population}")


def get_test_reader_list(test_population, reader_list):
    if args.dataset == 'copco':
        if test_population == "all":
            return reader_list
        elif test_population == "dyslexic":
            return load_copco_participant_group("dyslexic")
        elif test_population == "dysl_sev":
            return load_copco_participant_group("dysl_sev")
        elif test_population == "dysl_nsev":
            return load_copco_participant_group("dysl_nsev")
        elif test_population == "L1":
            return load_copco_participant_group("L1")
        elif test_population == "L2":
            return load_copco_participant_group("L2")
        else:
            raise KeyError(f"Unknown test_population: {test_population}")
    elif args.dataset== 'celer':
        if test_population == "all":
            return reader_list
        elif test_population == "L1":
            return load_celer_participant_group("L1")
        elif test_population == "L2":
            return load_celer_participant_group("L2")
        elif test_population == "L2_high":
            return load_celer_participant_group("L2_high")
        elif test_population == "L2_low":
            return load_celer_participant_group("L2_low")
        else:
            raise KeyError(f"Unknown test_population: {test_population}")



def get_checkpoint_path(save_data_folder,
      dataset,
      routing,
      more,
      train_population,
      test_mode,
      atten_type,
      fold_indx):


    dataset_name = dataset.upper()
    if more == "group_emb":
        return os.path.join(
            save_data_folder,
            f"CELoss_{dataset_name}_baseline_routing_group_emb_"
            f"{train_population}_groups_{test_mode}_eyettention_group_emb_"
            f"{atten_type}_newloss_fold{fold_indx}.pth",
        )
        if os.path.exists(current_path):
            return current_path

    if more is None:
        if test_mode == "subject":
            ckpt_name = (
                f"CELoss_{dataset_name}_baseline_all_groups_all_"
                f"{test_mode}_eyettention_{atten_type}_newloss_fold{fold_indx}.pth"
            )
        else:
            ckpt_name = (
                f"CELoss_{dataset_name}_baseline_all_{test_mode}_"
                f"eyettention_{atten_type}_newloss_fold{fold_indx}.pth"
            )
        return os.path.join(save_data_folder, ckpt_name)

    ckpt_name = (
        f"CELoss_{dataset_name}_{routing}_routing_{more}_"
        f"{train_population}_groups_{test_mode}_eyettention_"
        f"{atten_type}_newloss_fold{fold_indx}.pth"
    )

    return os.path.join(save_data_folder, ckpt_name)


def get_original_result_path(save_data_folder,
      dataset,
      routing,
      more,
      train_population,
      test_mode,
      atten_type,
      fold_indx):

    """
    Used only to load original training normalisation stats if available.
    These were saved during the original all-population evaluation.
    """
    dataset_name = dataset.upper()
    if more == "group_emb":
        return os.path.join(
            save_data_folder,
            f"res_{dataset_name}_baseline_routing_group_emb_"
            f"{train_population}_groups_all_test_{test_mode}_"
            f"eyettention_group_emb_{atten_type}_newloss_fold{fold_indx}.pickle",
        )

    

    if more is None:
        if test_mode == "subject":
            res_name = (
                f"res_{dataset_name}_baseline_all_groups_all_{test_mode}_"
                f"eyettention_{atten_type}_Fold{fold_indx}.pickle"
            )
        else:
            res_name = (
                f"res_{dataset_name}_baseline_all_{test_mode}_"
                f"eyettention_{atten_type}_Fold{fold_indx}.pickle"
            )
        return os.path.join(save_data_folder, res_name)

    res_name = (
          f"res_{dataset_name}_{routing}_routing_{more}_"
          f"{train_population}_groups_all_test_{test_mode}_"
          f"eyettention_{atten_type}_newloss_fold{fold_indx}.pickle"
      )

    return os.path.join(save_data_folder, res_name)


def load_or_compute_norm_stats(
    save_data_folder,
    dataset,
    routing,
    more,
    train_population,
    test_mode,
    atten_type,
    fold_indx,
    train_dataloader_fn,
    device,
):
    """
    Prefer original training stats from the previous training/eval run.
    If not found, compute them from the train split deterministically.
    """

    res_path = get_original_result_path(
        save_data_folder, dataset, routing, more, train_population, test_mode, atten_type, fold_indx
    )

    if os.path.exists(res_path):
        print(f"Loading norm stats from: {res_path}")
        with open(res_path, "rb") as f:
            old_res = pickle.load(f)

        fix_dur_mean = old_res["fix_dur_mean"]
        fix_dur_std = old_res["fix_dur_std"]
        landing_pos_mean = old_res["landing_pos_mean"]
        landing_pos_std = old_res["landing_pos_std"]
        sn_word_len_mean = old_res["sn_word_len_mean"]
        sn_word_len_std = old_res["sn_word_len_std"]

    else:
        print("Original stats pickle not found. Computing stats from train split.")
        train_dataloader = train_dataloader_fn()
        fix_dur_mean, fix_dur_std = calculate_mean_std(
            dataloader=train_dataloader,
            feat_key="sp_fix_dur",
            padding_value=0,
            scale=1000,
        )
        landing_pos_mean, landing_pos_std = calculate_mean_std(
            dataloader=train_dataloader,
            feat_key="sp_landing_pos",
            padding_value=0,
        )
        sn_word_len_mean, sn_word_len_std = calculate_mean_std(
            dataloader=train_dataloader,
            feat_key="sn_word_len",
        )

    return (
        fix_dur_mean.to(device) if torch.is_tensor(fix_dur_mean) else torch.tensor(fix_dur_mean).to(device),
        fix_dur_std.to(device) if torch.is_tensor(fix_dur_std) else torch.tensor(fix_dur_std).to(device),
        landing_pos_mean.to(device) if torch.is_tensor(landing_pos_mean) else torch.tensor(landing_pos_mean).to(device),
        landing_pos_std.to(device) if torch.is_tensor(landing_pos_std) else torch.tensor(landing_pos_std).to(device),
        sn_word_len_mean.to(device) if torch.is_tensor(sn_word_len_mean) else torch.tensor(sn_word_len_mean).to(device),
        sn_word_len_std.to(device) if torch.is_tensor(sn_word_len_std) else torch.tensor(sn_word_len_std).to(device),
    )


def model_test(
    decoder,
    query,
    group_split,
    train_population,
    test_population,
    more,
    save_data_folder,
    device,
):

    if args.dataset == 'copco':
        cf = {
            "model_pretrained": "vesteinn/DanskBERT",
            "lr": 1e-3,
            "window": 1,
            "max_grad_norm": 10,
            "n_epochs": 1000,
            "n_folds": 5,
            "dataset": "copco",
            "decoder_routing": decoder,
            "query_routing": query,
            "window_width_group0": None,
            "window_width_group1": None,
            "atten_type": "local-g",
            "batch_size": 256,
            "group_split": group_split,
            "train_population": train_population,
            "test_population": test_population,
            "more": more,
            "max_sn_len": 120,
            "max_sn_token": 200,
            "max_sp_len": 140,
            "max_sp_token": 390,
            "norm_type": "z-score",
            "earlystop_patience": 20,
            "max_pred_len": 120,
        }

    elif args.dataset == 'celer':
        cf = {
            "model_pretrained": "bert-base-cased",
            "lr": 1e-3,
            "window": 1,
            "max_grad_norm": 10,
            "n_epochs": 1000,
            "n_folds": 5,
            "dataset": "celer",
            "decoder_routing": decoder,
            "query_routing": query,
            "window_width_group0": None,
            "window_width_group1": None,
            "atten_type": "local-g",
            "batch_size": 256,
            "group_split": group_split,
            "train_population": train_population,
            "test_population": test_population,
            "more": more,
            "max_sn_len": 110,
            "max_sn_token": 170,
            "max_sp_len": 150,
            "max_sp_token": 395,
            "norm_type": "z-score",
            "earlystop_patience": 20,
            "max_pred_len": 110,
        }

    test_mode = args.test_mode
    dataset = args.dataset
    n_folds = 5


    atten_type = "local-g"
    scanpath_gen_flag = False
    routing = get_routing_name(decoder, query)
    routing_label = "baseline" if more in {None, "group_emb"} else routing
    more_label = "baseline" if more is None else more

    le = LabelEncoder()
    le.fit(np.append(np.arange(-cf["max_sn_len"] + 3, cf["max_sn_len"] - 1), cf["max_sn_len"] - 1))

    word_info_df, _, eyemovement_df = load_corpus(cf["dataset"])


    sn_list = np.unique(word_info_df.sentenceid.values).tolist()

    reader_list = get_reader_list(train_population)

    # Split training&test sets by text or reader, depending on configuration
    if test_mode == 'text':


        print('Start evaluating on new sentences.')
        split_list = sn_list
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=0)
        outer_iter = kf.split(split_list)
        y_split = None


    elif test_mode == 'subject':
        print('Start evaluating on new readers.')
        reader_list = get_reader_list(train_population)
        split_list = reader_list
        kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=0)
        y_split = strat_labels_from_utils(split_list, cf["group_split"])
        outer_iter = kf.split(np.zeros(len(split_list)), y_split)


    tokenizer = AutoTokenizer.from_pretrained(cf["model_pretrained"], fast=True)

    all_rows = []

    sp_dnn_list = []
    sp_human_list = []
    sent_id_list = []
    decoder_gate_weights_list = []
    query_gate_weights_list = []
    sent_id_batch_list = []
    sub_id_batch_list = []
    group_id_batch_list = []
    fold_batch_list = []

    dataset_name = dataset.upper()

    for fold_indx, (train_idx, test_idx) in enumerate(outer_iter):
        print("\n" + "=" * 90)
        print(
            f"{more_label} | {routing_label} | train={train_population} | "
            f"test={test_population} | fold={fold_indx}"
        )

        list_train = [split_list[i] for i in train_idx]
        list_test = [split_list[i] for i in test_idx]

        # kf_val = KFold(n_splits=cf["n_folds"], shuffle=True, random_state=0)  # holds only for the new text training/test settings

        if test_mode == "subject":
            # Validation split must also be reader-stratified.
            y_train = y_split[train_idx]
            kf_val = StratifiedKFold(n_splits=cf["n_folds"], shuffle=True, random_state=0)
            train_index, val_index = next(kf_val.split(np.zeros(len(list_train)), y_train))
        else:
            kf_val = KFold(n_splits=cf["n_folds"], shuffle=True, random_state=0)
            train_index, val_index = next(kf_val.split(list_train))
        list_train_net = [list_train[i] for i in train_index]
        list_val_net = [list_train[i] for i in val_index]


        if test_mode == "text":
            # New sentence setting: split sentences; keep the training readers fixed.
            sn_list_train = list_train_net
            sn_list_val = list_val_net
            sn_list_test = list_test

            reader_list_train = reader_list
            reader_list_val = reader_list
            reader_list_test = get_test_reader_list(test_population, reader_list)

        elif test_mode == "subject":
            # New reader setting: split readers; use all sentences in train/val/test.
            reader_list_train = list_train_net
            reader_list_val = list_val_net
            reader_list_test = list_test

            sn_list_train = sn_list
            sn_list_val = sn_list
            sn_list_test = sn_list

        dataset_cls = copcodataset if args.dataset == 'copco' else celerdataset

        dataset_test = dataset_cls(
            word_info_df,
            eyemovement_df,
            cf,
            reader_list_test,
            sn_list_test,
            tokenizer,
        )

        def build_train_dataloader():
            dataset_train = dataset_cls(
                word_info_df,
                eyemovement_df,
                cf,
                reader_list_train,
                sn_list_train,
                tokenizer,
            )
            return DataLoader(
                dataset_train,
                batch_size=cf["batch_size"],
                shuffle=False,
                drop_last=False,
            )

        test_dataloader = DataLoader(
            dataset_test,
            batch_size=cf["batch_size"],
            shuffle=False,
            drop_last=False,
        )

        (
            fix_dur_mean,
            fix_dur_std,
            landing_pos_mean,
            landing_pos_std,
            sn_word_len_mean,
            sn_word_len_std,
        ) = load_or_compute_norm_stats(
            save_data_folder,
            dataset,
            routing,
            more,
            train_population,
            test_mode,
            atten_type,
            fold_indx,
            build_train_dataloader,
            device,
        )

        dnn = EyettentionGroupEmbedding(cf) if more == "group_emb" else MoRe(cf)

        ckpt_path = get_checkpoint_path(
            save_data_folder,
            dataset,
            routing,
            more,
            train_population,
            test_mode,
            atten_type,
            fold_indx
        )

        if not os.path.exists(ckpt_path):
            print(f"WARNING: checkpoint not found, skipping:\n{ckpt_path}")
            continue

        print(f"Loading checkpoint: {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location="cpu")
        if routing is None and more is None:
            incompatible = dnn.load_state_dict(state_dict, strict=False)
            allowed_legacy_missing = {
                "gate_bias0.weight",
                "gate_bias512.weight",
                "gate_bias256.weight",
                "query_gate_bias.weight",
            }
            missing_keys = [
                key for key in incompatible.missing_keys
                if key not in allowed_legacy_missing
            ]
            unexpected_keys = list(incompatible.unexpected_keys)
            if missing_keys or unexpected_keys:
                raise RuntimeError(
                    "Baseline checkpoint is incompatible with the selected model variant. "
                    f"Missing keys: {missing_keys}. Unexpected keys: {unexpected_keys}."
                )
            if incompatible.missing_keys:
                print(
                    "WARNING: legacy baseline checkpoint is missing gate-bias keys; "
                    "using current zero-initialized values for "
                    f"{sorted(incompatible.missing_keys)}"
                )
        else:
            dnn.load_state_dict(state_dict)
        dnn.to(device)
        dnn.eval()

        res_llh = []
        n_scanpaths_fold = 0
        test_ll_by_gid = {}
        gid_name_map = group_id_to_name(cf)

        for batchh in test_dataloader:
            with torch.no_grad():
                sn_input_ids_test = batchh["sn_input_ids"].to(device)
                sn_attention_mask_test = batchh["sn_attention_mask"].to(device)
                word_ids_sn_test = batchh["word_ids_sn"].to(device)
                sn_word_len_test = batchh["sn_word_len"].to(device)

                sp_input_ids_test = batchh["sp_input_ids"].to(device)
                word_ids_sp_test = batchh["word_ids_sp"].to(device)

                sp_pos_test = batchh["sp_pos"].to(device)
                sp_landing_pos_test = batchh["sp_landing_pos"].to(device)
                sp_fix_dur_test = (batchh["sp_fix_dur"] / 1000).to(device)

                mask = ~torch.eq(sp_fix_dur_test, 0)

                sp_fix_dur_test = (sp_fix_dur_test - fix_dur_mean) / fix_dur_std * mask
                sp_landing_pos_test = (sp_landing_pos_test - landing_pos_mean) / landing_pos_std * mask
                sn_word_len_test = (sn_word_len_test - sn_word_len_mean) / sn_word_len_std

                sp_fix_dur_test = torch.nan_to_num(sp_fix_dur_test)
                sp_landing_pos_test = torch.nan_to_num(sp_landing_pos_test)
                sn_word_len_test = torch.nan_to_num(sn_word_len_test)

                group_id_test = batchh["group_id"].to(device).long()

                dnn_out_test = dnn(
                    sn_emd=sn_input_ids_test,
                    sn_mask=sn_attention_mask_test,
                    sp_emd=sp_input_ids_test,
                    sp_pos=sp_pos_test,
                    word_ids_sn=word_ids_sn_test,
                    word_ids_sp=word_ids_sp_test,
                    sp_fix_dur=sp_fix_dur_test,
                    sp_landing_pos=sp_landing_pos_test,
                    sn_word_len=sn_word_len_test,
                    group_id=group_id_test,
                )

                m = nn.Softmax(dim=2)
                dnn_out_test = m(dnn_out_test).detach().to("cpu").numpy()

                pad_mask_test, label_test = load_label(sp_pos_test, cf, le, "cpu")
                res_batch = eval_log_llh(dnn_out_test, label_test, pad_mask_test)
                res_llh.append(np.array(res_batch))

                batch_ll = np.asarray(res_batch, dtype=float)
                batch_gid = group_id_test.detach().cpu().numpy().astype(int)

                for gid in np.unique(batch_gid):
                    test_ll_by_gid.setdefault(int(gid), []).append(
                        batch_ll[batch_gid == gid]
                    )


                n_scanpaths_fold += len(res_batch)

                if scanpath_gen_flag:
                    if args.dataset == "celer":
                        sent_id_list.extend(batchh["sent_id"])
                        sent_id_batch_list.append(batchh["sent_id"])
                    else:
                        sent_id_list.extend(batchh["sent_id"].tolist())
                        sent_id_batch_list.append(batchh["sent_id"].tolist())
                    sub_id_batch_list.append(batchh["sub_id"])
                    group_id_batch_list.append(batchh["group_id"].tolist())

                    sn_len = (
                        torch.max(torch.nan_to_num(word_ids_sn_test), dim=1)[0] + 1 - 2
                    ).detach().to("cpu").numpy()

                    sp_dnn, _, decoder_gate_weights, query_gate_weights = dnn.scanpath_generation(
                        sn_emd=sn_input_ids_test,
                        sn_mask=sn_attention_mask_test,
                        word_ids_sn=word_ids_sn_test,
                        sn_word_len=sn_word_len_test,
                        le=le,
                        max_pred_len=cf["max_pred_len"],
                        group_id=group_id_test,
                    )

                    decoder_gate_weights_list.append(decoder_gate_weights)
                    query_gate_weights_list.append(query_gate_weights)
                    fold_batch_list.append(fold_indx)

                    sp_dnn, sp_human = prepare_scanpath(
                        sp_dnn.detach().to("cpu").numpy(),
                        sn_len,
                        sp_pos_test,
                        cf,
                    )

                    sp_dnn_list.extend(sp_dnn)
                    sp_human_list.extend(sp_human)

        if len(res_llh) == 0:
            print("No test results for this fold.")
            continue

        res_llh = np.concatenate(res_llh).ravel()
        fold_mean_ll = float(np.mean(res_llh))
        fold_std_ll = float(np.std(res_llh))

        print(f"Fold {fold_indx} mean test LL: {fold_mean_ll}")

        print(f"Fold {fold_indx} n scanpaths: {n_scanpaths_fold}")

        test_ll_by_group = {}

        for gid, chunks in test_ll_by_gid.items():
            if chunks:
                group_name = gid_name_map.get(int(gid), f"gid_{int(gid)}")
                test_ll_by_group[group_name] = np.concatenate(chunks).ravel()



        fold_result = {
            "test_ll": res_llh,
            "test_ll_by_group": test_ll_by_group,
            "test_ll_mean_by_group": {
                name: float(values.mean())
                for name, values in test_ll_by_group.items()
            },
            "test_count_by_group": {
                name: int(values.size)
                for name, values in test_ll_by_group.items()
            },
            "fix_dur_mean": fix_dur_mean.detach().to("cpu"),
            "fix_dur_std": fix_dur_std.detach().to("cpu"),
            "landing_pos_mean": landing_pos_mean.detach().to("cpu"),
            "landing_pos_std": landing_pos_std.detach().to("cpu"),
            "sn_word_len_mean": sn_word_len_mean.detach().to("cpu"),
            "sn_word_len_std": sn_word_len_std.detach().to("cpu"),
        }
        # dataset_name = dataset.upper()

        if more is None:
            res_name = (
                f"res_{dataset_name}_baseline_{train_population}_groups_"
                f"{test_population}_test_{test_mode}_eyettention_{atten_type}_newloss_fold{fold_indx}.pickle"
            )
        elif more == "group_emb":
            res_name = (
                f"res_{dataset_name}_baseline_routing_group_emb_{train_population}_groups_"
                f"{test_population}_test_{test_mode}_eyettention_group_emb_"
                f"{atten_type}_newloss_fold{fold_indx}.pickle"
            )
        else:
            res_name = (
                f"res_{dataset_name}_{routing}_routing_{more}_{train_population}_groups_"
                f"{test_population}_test_{test_mode}_eyettention_{atten_type}_newloss_fold{fold_indx}.pickle"
            )
        res_path = os.path.join(save_data_folder, res_name)

        with open(res_path, "wb") as handle:
            pickle.dump(fold_result, handle, protocol=pickle.HIGHEST_PROTOCOL)

        all_rows.append(
            {
                "more": more_label,
                "routing": routing_label,
                "decoder": decoder,
                "query": query,
                "train_population": train_population,
                "test_population": test_population,
                "group_split": group_split,
                "fold": fold_indx,
                "mean_test_ll": fold_mean_ll,
                "std_test_ll": fold_std_ll,
                "n_scanpaths": n_scanpaths_fold,
                "checkpoint_path": ckpt_path,
                "result_path": res_path,
            }
        )
        if test_mode == "subject":
            for gid, chunks in test_ll_by_gid.items():
                if not chunks:
                    continue

                group_ll = np.concatenate(chunks).ravel()
                group_name = gid_name_map.get(int(gid), f"gid_{int(gid)}")

                all_rows.append({
                    "more": more_label,
                    "routing": routing_label,
                    "decoder": decoder,
                    "query": query,
                    "train_population": train_population,
                    "test_population": group_name,
                    "group_split": group_split,
                    "fold": fold_indx,
                    "mean_test_ll": float(group_ll.mean()),
                    "std_test_ll": float(group_ll.std()),
                    "n_scanpaths": int(group_ll.size),
                    "checkpoint_path": ckpt_path,
                    "result_path": res_path,
                })


    if scanpath_gen_flag:
        scanpath_dic = {
            "sp_dnn": sp_dnn_list,
            "sp_human": sp_human_list,
            "sent_ids": sent_id_list,
            "decoder_gate_weights": decoder_gate_weights_list,
            "query_gate_weights": query_gate_weights_list,
            "sent_id_batches": sent_id_batch_list,
            "sub_id_batches": sub_id_batch_list,
            "group_id_batches": group_id_batch_list,
            "fold_batches": fold_batch_list,
        }

        if more is None:
            scanpath_name = (
                f"{dataset_name}_baseline_{train_population}_groups_"
                f"test_{test_population}_scanpath_generation_eyettention_{test_mode}_{atten_type}.pickle"
            )
        elif more == "group_emb":
            scanpath_name = (
                f"{dataset_name}_baseline_routing_group_emb_{train_population}_groups_"
                f"test_{test_population}_scanpath_generation_eyettention_group_emb_"
                f"{test_mode}_{atten_type}.pickle"
            )
        else:
            scanpath_name = (
                f"{dataset_name}_{routing}_routing_{more}_{train_population}_groups_"
                f"test_{test_population}_scanpath_generation_eyettention_{test_mode}_{atten_type}.pickle"
            )
        scanpath_path = os.path.join(save_data_folder, scanpath_name)

        with open(scanpath_path, "wb") as handle:
            pickle.dump(scanpath_dic, handle, protocol=pickle.HIGHEST_PROTOCOL)

        for row in all_rows:
            row["scanpath_path"] = scanpath_path

    return all_rows


if __name__ == "__main__":
    more_folder = {
        None: "baseline",
        "group_emb": "eyettention_group_emb",
        "more_hard": "hard",
        "more_hard_shared": "hard_shared",
        "more_soft": "soft",
        "more_soft_shared": "soft_shared",
    }

    routing_configs = [
        {"decoder": False, "query": True, "routing": "query"},
        {"decoder": True, "query": False, "routing": "decoder"},
        {"decoder": True, "query": True, "routing": "full"},
    ]
    more_cli_map = {
        "baseline": None,
        "hard": "more_hard",
        "hard_shared": "more_hard_shared",
        "soft": "more_soft",
        "soft_shared": "more_soft_shared",
    }
    routing_cli_map = {conf["routing"]: conf for conf in routing_configs}
    baseline_routing_config = {"decoder": False, "query": False, "routing": "baseline"}

    if args.dataset == 'copco':
        # if args.test_mode == 'subject':
        #     train_settings = [
        #         {
        #             "train_population": "all",
        #             "group_split": "L1_dysl_L2",
        #             "subfolder": "",
        #             "test_populations": ["all"],
        #         },
        #         {
        #             "train_population": "L1, dyslexic",
        #             "group_split": "dyslexic",
        #             "subfolder": "l1_dysl",
        #             # "subfolder": "",
        #             # "test_populations": ["L1", "dyslexic"],
        #             "test_populations": ["all"]
        #         },
        #         {
        #             "train_population": "non-dyslexic",
        #             "group_split": "L1",
        #             "subfolder": "l1_l2",
        #             # "subfolder": "",
        #             "test_populations": ["all"]
        #             # "test_populations": ["L1", "L2"],
        #         },
        #     ]
        # elif args.test_mode == 'text':
        train_settings = [
            {
                "split_name": "all",
                "train_population": "all",
                "group_split": "L1_dysl_L2",
                "subfolder": "",
                "test_populations": ["all", "L1", "dyslexic", "L2"],
            },
            {
                "split_name": "l1_dysl",
                "train_population": "L1, dyslexic",
                "group_split": "dyslexic",
                "subfolder": "l1_dysl",
                # "subfolder": "",
                "test_populations": ["all", "L1", "dyslexic"],
                # "test_populations": ["all"]
            },
            {
                "split_name": "l1_l2",
                "train_population": "non-dyslexic",
                "group_split": "L1",
                "subfolder": "l1_l2",
                # "subfolder": "",
                "test_populations": ["all", "L1", "L2"]
                # "test_populations": ["L1", "L2"],
            },
            {
                "split_name": "l1_dysl_sev_dysl_nsev",
                "train_population": "L1, dysl_sev, dysl_nsev",
                "group_split": "L1_dysl_sev_dysl_nsev",
                "subfolder": "l1_dysl_sev_dysl_nsev",
                "test_populations": ["all", "L1", "dysl_sev", "dysl_nsev"],
            },
        ]

    elif args.dataset == 'celer':

        # if args.test_mode == 'text':

        train_settings = [
            {
                "split_name": "l1_l2",
                "train_population": "all",
                "group_split": "L1_L2",
                "subfolder": "L1_L2",
                "test_populations": ["all", "L1", "L2", "L2_high","L2_low"],
            },
            {
                "split_name": "l1_l2h_l2l",
                "train_population": "all",
                "group_split": "L1_L2h_L2l",
                "subfolder": "L1_L2h_L2l",
                "test_populations": ["all", "L1", "L2", "L2_high",'L2_low'],
            }
        ]
        # elif args.test_mode == 'subject':
        #
        #     train_settings = [
        #         {
        #             "train_population": "all",
        #             "group_split": "L1_L2",
        #             "subfolder": "L1_L2",
        #             "test_populations": ["all"],
        #         },
        #         {
        #             "train_population": "all",
        #             "group_split": "L1_L2h_L2l",
        #             "subfolder": "L1_L2h_L2l",
        #             "test_populations": ["all"],
        #         }
        #     ]

    def parse_csv_filter(raw_value, allowed_values, label):
        if raw_value == "none":
            return []
        if raw_value == "all":
            return list(allowed_values)
        values = [value.strip() for value in raw_value.split(",") if value.strip()]
        unknown = sorted(set(values) - set(allowed_values))
        if unknown:
            raise ValueError(f"Unknown {label}: {unknown}. Allowed: {list(allowed_values)}")
        return values

    def parse_split_filter(raw_value, allowed_values):
        if raw_value == "all" and "all" in allowed_values:
            return ["all"]
        return parse_csv_filter(raw_value, allowed_values, "split")

    more_names = parse_csv_filter(args.more, more_cli_map.keys(), "more setting")
    selected_more = [
        (more_cli_map[name], more_folder[more_cli_map[name]], name)
        for name in more_names
    ]
    if args.include_group_embedding_baseline and not any(more == "group_emb" for more, _, _ in selected_more):
        selected_more.append(("group_emb", more_folder["group_emb"], "eyettention_group_emb"))
    if args.model_variant == "reduced" and any(more == "group_emb" for more, _, _ in selected_more):
        raise ValueError("group_emb baseline is currently supported with --model_variant full.")
    routing_names = parse_csv_filter(args.routings, routing_cli_map.keys(), "routing")
    selected_routings = [routing_cli_map[name] for name in routing_names]
    split_names = parse_split_filter(
        args.splits,
        [setting["split_name"] for setting in train_settings],
    )
    selected_settings = [
        setting for setting in train_settings if setting["split_name"] in split_names
    ]

    if args.test_mode == "subject":
        for setting in selected_settings:
            setting["test_populations"] = ["all"]
    elif requested_test_populations is not None:
        for setting in selected_settings:
            available = set(setting["test_populations"])
            unknown = requested_test_populations - available
            if unknown:
                raise ValueError(
                    "Unknown test populations for "
                    f"{args.dataset}/{setting['group_split']}: {sorted(unknown)}. "
                    f"Available: {setting['test_populations']}"
                )
            setting["test_populations"] = [
                population
                for population in setting["test_populations"]
                if population in requested_test_populations
            ]

    if args.gpus:
        gpu_ids = [gpu.strip() for gpu in args.gpus.split(",") if gpu.strip()]
        if not gpu_ids:
            raise ValueError("--gpus must contain at least one GPU id")

        jobs = []
        for more, _, more_name in selected_more:
            for setting in selected_settings:
                routing_iter = [baseline_routing_config] if more in {None, "group_emb"} else selected_routings
                for rconf in routing_iter:
                    suffix = f"_{more_name}_{setting['split_name']}_{rconf['routing']}"
                    cmd = [
                        sys.executable,
                        os.path.abspath(__file__),
                        "--test_mode",
                        args.test_mode,
                        "--dataset",
                        args.dataset,
                        "--model_variant",
                        args.model_variant,
                        "--gpu",
                        "{gpu}",
                        "--base_folder",
                        base_folder,
                        "--splits",
                        setting["split_name"],
                        "--output_suffix",
                        suffix,
                    ]
                    if more == "group_emb":
                        cmd.extend(["--more", "none", "--include_group_embedding_baseline"])
                    else:
                        cmd.extend(["--more", more_name])
                    if more not in {None, "group_emb"}:
                        cmd.extend(["--routings", rconf["routing"]])
                    if args.test_populations:
                        cmd.extend(["--test_populations", args.test_populations])
                    jobs.append((cmd, suffix))

        log_dir = os.path.join(base_folder, "logs")
        os.makedirs(log_dir, exist_ok=True)
        running = []
        next_job = 0
        failed = []

        while next_job < len(jobs) or running:
            while next_job < len(jobs) and len(running) < len(gpu_ids):
                gpu = gpu_ids[next_job % len(gpu_ids)]
                cmd, suffix = jobs[next_job]
                rendered_cmd = [part.format(gpu=gpu) for part in cmd]
                log_path = os.path.join(log_dir, f"population_eval{suffix}.log")
                print(" ".join(rendered_cmd))
                print(f"log: {log_path}")
                log_handle = open(log_path, "w")
                proc = subprocess.Popen(
                    rendered_cmd,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                )
                running.append((proc, log_handle, suffix, log_path))
                next_job += 1

            completed_index = None
            for index, (proc, log_handle, suffix, log_path) in enumerate(running):
                code = proc.poll()
                if code is not None:
                    log_handle.close()
                    if code != 0:
                        failed.append((suffix, code, log_path))
                    completed_index = index
                    break

            if completed_index is not None:
                running.pop(completed_index)
            else:
                time.sleep(30)

        if failed:
            failures = "\n".join(
                f"{suffix}: exit code {code}, log {log_path}"
                for suffix, code, log_path in failed
            )
            raise RuntimeError(f"Population evaluation failed:\n{failures}")

        csv_paths = [
            os.path.join(
                base_folder,
                f"{args.dataset}_population_eval_summary_all_all_{args.test_mode}{suffix}.csv",
            )
            for _, suffix in jobs
        ]
        summary_parts = [
            pd.read_csv(path) for path in csv_paths if os.path.exists(path)
        ]
        if summary_parts:
            summary_df = pd.concat(summary_parts, ignore_index=True)
            summary_df.to_csv(OUT_CSV, index=False)
            aggregate_csv = os.path.join(
                base_folder,
                f"{args.dataset}_population_eval_summary_aggregated_all_all_{args.test_mode}{args.output_suffix}.csv",
            )
            agg_df = (
                summary_df
                .groupby(
                    ["more", "routing", "train_population", "test_population", "group_split"],
                    as_index=False,
                )
                .agg(
                    mean_test_ll=("mean_test_ll", "mean"),
                    std_across_folds=("mean_test_ll", "std"),
                    n_folds=("fold", "nunique"),
                )
            )
            agg_df["se_across_folds"] = agg_df["std_across_folds"] / np.sqrt(agg_df["n_folds"])
            agg_df.to_csv(aggregate_csv, index=False)
            print(f"Saved combined summary CSV: {OUT_CSV}")
            print(f"Saved combined aggregate CSV: {aggregate_csv}")
        sys.exit(0)

    device = get_device(GPU)
    all_summary_rows = []

    for more, folder, _ in selected_more:
        for setting in selected_settings:
            if setting["subfolder"] == "":
                save_data_folder = os.path.join(base_folder, folder)
            else:
                save_data_folder = os.path.join(base_folder, folder, setting["subfolder"])

            routing_iter = [baseline_routing_config] if more in {None, "group_emb"} else selected_routings
            for rconf in routing_iter:
                for test_population in setting["test_populations"]:
                    rows = model_test(
                        decoder=rconf["decoder"],
                        query=rconf["query"],
                        group_split=setting["group_split"],
                        train_population=setting["train_population"],
                        test_population=test_population,
                        more=more,
                        save_data_folder=save_data_folder,
                        device=device,
                    )

                    all_summary_rows.extend(rows)

                    summary_df = pd.DataFrame(all_summary_rows)
                    summary_df.to_csv(OUT_CSV, index=False)
                    print(f"Updated summary CSV: {OUT_CSV}")

    summary_df = pd.DataFrame(all_summary_rows)


    fold_csv = OUT_CSV
    summary_df.to_csv(fold_csv, index=False)

    aggregate_csv = os.path.join(
        base_folder,
        f"{args.dataset}_population_eval_summary_aggregated_all_all_{args.test_mode}{args.output_suffix}.csv",
    )

    if len(summary_df) > 0:
        agg_df = (
            summary_df
            .groupby(["more", "routing", "train_population", "test_population", "group_split"], as_index=False)
            .agg(
                mean_test_ll=("mean_test_ll", "mean"),
                std_across_folds=("mean_test_ll", "std"),
                n_folds=("fold", "nunique"),
                total_scanpaths=("n_scanpaths", "sum"),
            )
        )
        agg_df["se_across_folds"] = agg_df["std_across_folds"] / np.sqrt(agg_df["n_folds"])
        agg_df.to_csv(aggregate_csv, index=False)
        print(f"Saved aggregate CSV: {aggregate_csv}")
