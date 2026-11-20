from utils_2 import *
from sklearn.model_selection import KFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from transformers import AutoTokenizer
from model import EyettentionGroupEmbedding, MoRe
from model_reduced_params import MoRe_reduced as MoReReduced
from sklearn.preprocessing import LabelEncoder
from collections import deque
import pickle
import argparse
from sklearn.model_selection import StratifiedKFold


torch.set_num_threads(1)
torch.set_num_interop_threads(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='run MoRe on CopCo dataset')
    parser.add_argument(
        '--test_mode',
        help='New Sentence Split: text, New Reader Split: subject',
        type=str,
        default='subject'
    )
    parser.add_argument(
        '--atten_type',
        help='attention type: global, local, local-g',
        type=str,
        default='local-g'
    )
    parser.add_argument(
        '--save_data_folder',
        help='folder path for saving results',
        type=str,
        # default='./results/CopCo/dyslexia/more_models_old/hard'
    )
    parser.add_argument(
        '--scanpath_gen_flag',
        help='whether to generate scanpath',
        type=int,
        default=1
    )
    parser.add_argument(
        '--max_pred_len',
        help='if scanpath_gen_flag is True, you can determine the longest scanpath that you want to generate, which should depend on the sentence length',
        type=int,
        default=120
    )

    parser.add_argument(
        "--more",
        choices=["more_hard", "more_soft", "more_hard_shared", "more_soft_shared"],
        default=None,
        help="MoRe setting"
    )


    parser.add_argument(
        "--group_embedding_baseline",
        action="store_true",
        help="Train Eyettention with a learned reader-group embedding instead of MoRe."
    )



    parser.add_argument(
        "--decoder",
        action="store_true",
        help="Use decoder routing"
    )

    parser.add_argument(
        "--query",
        action="store_true",
        help="Use query routing"
    )

    parser.add_argument(
        '--group_split',
        help='select how the groups are split for MoRe, for CopCo the options are: '
             'L1 - the data is split into L1 and L2 readers (dyslexic population is excluded)'
             'dyslexic - the data is split into L1 and dyslexic readers (L2 population is excluded)'
             'L1_dysl_L2'
             ' - the data is split into L1, L2 and dyslexic groups, the routing is 3-ways',
        type=str,

    )

    parser.add_argument(
        '--train_population',
        help='select the groups on which the model is trained,:'
             'for CopCo: all, L1, L2, dys, (L1, dyslexic), non-dyslexic',
        type=str,
    )

    parser.add_argument(
        '--test_population',
        help='select the groups for which the scanpath are generated at test time and on which the model is evaluated,:'
             'for CopCo: all, L1, L2, dysl',
        type=str,
    )
    parser.add_argument(
        "--model_variant",
        choices=["reduced", "full"],
        default="full",
        help="Use the reduced-parameter model or the original full model.", )


    parser.add_argument(
        '--gpu',
        help='gpu index',
        type=int,
        default=1
    )

    args = parser.parse_args()

    gpu = args.gpu

    # use FastTokenizer lead to warning -> The current process just got forked
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_default_tensor_type('torch.FloatTensor')
    availbl = torch.cuda.is_available()
    print(torch.cuda.is_available())
    if availbl:
        device = f'cuda:{gpu}'
        torch.cuda.set_device(gpu)
    else:
        device = 'cpu'
    print(device)


    cf = {
        "model_pretrained": "vesteinn/DanskBERT",
        "lr": 1e-3,
        "window": 1,
        "max_grad_norm": 10,
        "n_epochs": 1000,
        # "n_epochs": 2,
        "n_folds": 5,
        "dataset": 'copco',
        'decoder_routing': False if args.group_embedding_baseline else args.decoder,
        'query_routing': False if args.group_embedding_baseline else args.query,
        "window_width_group0":None,
        "window_width_group1":None,
        "atten_type": args.atten_type,
        # "batch_size": 256,
        "batch_size": 256,
        "group_split":args.group_split,
        'train_population': args.train_population,
        'test_population': args.test_population,
        "more": None if args.group_embedding_baseline else args.more,
        "max_sn_len": 120,  # max number of words in a sentence, include start token and end token
        "max_sn_token": 200,  # maximum number of tokens a sentence includes. include start token and end token
        "max_sp_len": 140,  # max number of words in a scanpath, include start token and end token
        "max_sp_token": 390,  # maximum number of tokens a scanpath includes. include start token and end token
        "norm_type": 'z-score',
        "earlystop_patience": 20,
        "max_pred_len": args.max_pred_len,
    }

    if args.group_embedding_baseline:
        routing = "baseline"
        model_name = "eyettention_group_emb"
        more_name = "group_emb"
    elif args.decoder and not args.query:
        routing = "decoder"
        model_name = "MoRe"
        more_name = args.more
    elif not args.decoder and args.query:
        routing = "query"
        model_name = "MoRe"
        more_name = args.more
    elif args.decoder and args.query:
        routing = "full"
        model_name = "MoRe"
        more_name = args.more
    else:
        routing = None
        model_name = "MoRe"
        more_name = args.more

    ############################

    # these function is relevant for training/test in new subject settings

    def strat_labels_from_utils(reader_list, group_split):
        """In case the new reader setting is used, it's needed to ensure that the readers from each group appear in the final test set for evaluation
        on each reader group and overall on all the groups. For this the stratified test set with readers from each group is created for each fold, no readers overlap
        across the folds"""

        reader_set = set(reader_list)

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


    def group_id_to_name(cf):
        '''At evaluation the test metrics per group are computed-> map the group id back to the group name'''

        gs = cf.get("group_split", None)
        if gs == "L1_dysl_L2":
            # gid 2 = L2, gid 1 = L1 dyslexic, gid 0 = L1 non-dys
            return {0: "L1_non_dys", 1: "L1_dys", 2: "L2"}
        elif gs == "L1_dysl_sev_dysl_nsev":
            return {0: "dysl_sev", 1: "dysl_nsev", 2: "L1_non_dys"}
        elif gs == "L1":
            # usually: 0 = L1, 1 = L2

            return {1: "L1", 0: "L2"}
        elif gs == "dyslexic":
            # 0 = non-dys, 1 = dys
            return {0: "non_dyslexic", 1: "dyslexic"}
        else:
            return {}


    def reader_group_counts(reader_ids, group_split):
        """Return reader counts per group label for sanity-checking the subject split."""
        y = strat_labels_from_utils(reader_ids, group_split)
        gid_name_map = group_id_to_name({"group_split": group_split})
        unique, counts = np.unique(y, return_counts=True)
        return {gid_name_map.get(int(gid), f"gid_{int(gid)}"): int(count)
                for gid, count in zip(unique, counts)}


    def print_reader_split_summary(fold_indx, list_train_net, list_val_net, list_test, group_split):
        """Print the reader-level composition of the train/val/test split."""
        print(f"\nReader split summary for fold {fold_indx}:")
        print("  train:", reader_group_counts(list_train_net, group_split))
        print("  val:  ", reader_group_counts(list_val_net, group_split))
        print("  test: ", reader_group_counts(list_test, group_split))


    def assert_no_reader_overlap(list_train_net, list_val_net, list_test):
        """check if a reader appears in more than one split."""
        train_set = set(list_train_net)
        val_set = set(list_val_net)
        test_set = set(list_test)
        assert train_set.isdisjoint(val_set), "Reader overlap between train and validation splits."
        assert train_set.isdisjoint(test_set), "Reader overlap between train and test splits."
        assert val_set.isdisjoint(test_set), "Reader overlap between validation and test splits."


    def assert_all_groups_present(split_name, reader_ids, group_split):
        """stop if  a split is missing one of the groups defined by group_split."""
        labels = strat_labels_from_utils(reader_ids, group_split)
        present = set(np.unique(labels).astype(int).tolist())
        expected = set(np.unique(strat_labels_from_utils(reader_list, group_split)).astype(int).tolist())
        missing = expected - present
        if missing:
            gid_name_map = group_id_to_name({"group_split": group_split})
            missing_names = [gid_name_map.get(int(gid), f"gid_{int(gid)}") for gid in sorted(missing)]
            raise ValueError(f"{split_name} split is missing groups: {missing_names}")


    #Encode the label into interger categories, setting the exclusive category 'cf["max_sn_len"]-1' as the end sign
    le = LabelEncoder()
    le.fit(np.append(np.arange(-cf["max_sn_len"]+3, cf["max_sn_len"]-1), cf["max_sn_len"]-1))
    #le.classes_

    #load corpus
    word_info_df, _, eyemovement_df = load_corpus(cf["dataset"])

    #only use native speaker

    #Make list with reader index
    if args.train_population == 'all':
        reader_list = load_copco_participant_group('all')
    elif args.train_population == 'L1, dyslexic':
        reader_list = load_copco_participant_group('L1, dyslexic')
    elif args.train_population == 'L1, dysl_sev, dysl_nsev':
        reader_list = load_copco_participant_group('L1, dysl_sev, dysl_nsev')
    elif args.train_population == 'non-dyslexic':
        reader_list = load_copco_participant_group('non-dyslexic')
    elif args.train_population == 'L1':
        reader_list = load_copco_participant_group('L1')
    elif args.train_population == 'L2':
        reader_list = load_copco_participant_group('L2')
    elif args.train_population in ['dyslexic', 'dysl', 'dys']:
        reader_list = load_copco_participant_group('dyslexic')
    else:
        reader_list = None
        raise KeyError('The reader list is missing or train_population is not supported.')

    print(reader_list)

    #Make list with sentence index
    sn_list = np.unique(word_info_df.sentenceid.values).tolist()

    # print(f'sentence list: {sn_list}')


    # Split training&test sets by text or reader, depending on configuration
    if args.test_mode == 'text':
        print('Start evaluating on new sentences.')
        split_list = sn_list
    elif args.test_mode == 'subject':
        print('Start evaluating on new readers.')
        split_list = reader_list

    n_folds = cf["n_folds"]

    if args.test_mode == "subject":
        if cf["group_split"] is None:
            raise ValueError("For --test_mode subject, please pass --group_split.")
        if args.test_population not in [None, "all"]:
            print("WARNING: In --test_mode subject, --test_population is not used to filter readers. "
                  "The model is evaluated on the stratified held-out readers, and group-wise metrics are saved instead.")
        print("\nAvailable readers by group before splitting:", reader_group_counts(reader_list, cf["group_split"]))
        available_labels = strat_labels_from_utils(reader_list, cf["group_split"])
        _, available_counts = np.unique(available_labels, return_counts=True)
        if available_counts.min() < n_folds:
            raise ValueError(
                f"The smallest reader group has only {available_counts.min()} readers, "
                f"but n_folds={n_folds}. Reduce n_folds or change the grouping."
            )

        y_split = strat_labels_from_utils(split_list, cf["group_split"])
        kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=0)
        outer_iter = kf.split(np.zeros(len(split_list)), y_split)
    else:
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=0)
        outer_iter = kf.split(split_list)

    fold_indx = 0

    # for scanpath generation
    sp_dnn_list = []
    sp_human_list = []
    sent_id_list = []
    decoder_gate_weights_list = []
    query_gate_weights_list = []
    sent_id_batch_list = []
    sub_id_batch_list = []
    group_id_batch_list = []
    fold_batch_list = []

    for train_idx, test_idx in outer_iter:  # outer iteration is used because we need to ensure the stratified split for test set for subj
        loss_dict = {'val_loss': [], 'train_loss': [], 'test_ll': [], 'test_AUC': []}
        list_train = [split_list[i] for i in train_idx]
        list_test = [split_list[i] for i in test_idx]

        if args.test_mode == "subject":
            # stratify within the training readers too
            y_train = y_split[train_idx]  # labels aligned with list_train
            kf_val = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=0)
            train_index, val_index = next(kf_val.split(np.zeros(len(list_train)), y_train))
        else:
            kf_val = KFold(n_splits=n_folds, shuffle=True, random_state=0)
            train_index, val_index = next(kf_val.split(list_train))
        list_train_net = [list_train[i] for i in train_index]
        list_val_net = [list_train[i] for i in val_index]

        if args.test_mode == "subject":
            assert_no_reader_overlap(list_train_net, list_val_net, list_test)
            assert_all_groups_present("test", list_test, cf["group_split"])
            print_reader_split_summary(fold_indx, list_train_net, list_val_net, list_test, cf["group_split"])
            loss_dict["reader_split"] = {
                "train_readers": list_train_net,
                "val_readers": list_val_net,
                "test_readers": list_test,
                "train_group_counts": reader_group_counts(list_train_net, cf["group_split"]),
                "val_group_counts": reader_group_counts(list_val_net, cf["group_split"]),
                "test_group_counts": reader_group_counts(list_test, cf["group_split"]),
            }

        if args.test_mode == 'text':
            sn_list_train = list_train_net
            sn_list_val = list_val_net
            sn_list_test = list_test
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
                raise KeyError('The requested test_population is not supported.')



        elif args.test_mode == 'subject':
            reader_list_train = list_train_net
            reader_list_val = list_val_net
            reader_list_test = list_test
            sn_list_train, sn_list_val, sn_list_test = sn_list, sn_list, sn_list

        # initialize tokenizer
        tokenizer = AutoTokenizer.from_pretrained(cf['model_pretrained'], fast=True)
        # Preparing batch data
        dataset_train = copcodataset(word_info_df, eyemovement_df, cf, reader_list_train, sn_list_train, tokenizer)
        train_dataloaderr = DataLoader(dataset_train, batch_size=cf["batch_size"], shuffle=True, drop_last=True)

        dataset_val = copcodataset(word_info_df, eyemovement_df, cf, reader_list_val, sn_list_val, tokenizer)
        val_dataloaderr = DataLoader(dataset_val, batch_size=cf["batch_size"], shuffle=False, drop_last=True)

        dataset_test = copcodataset(word_info_df, eyemovement_df, cf, reader_list_test, sn_list_test, tokenizer)
        test_dataloaderr = DataLoader(dataset_test, batch_size=cf["batch_size"], shuffle=False, drop_last=False)

        # z-score normalization for gaze features
        fix_dur_mean, fix_dur_std = calculate_mean_std(dataloader=train_dataloaderr, feat_key="sp_fix_dur", padding_value=0,
                                                       scale=1000)
        landing_pos_mean, landing_pos_std = calculate_mean_std(dataloader=train_dataloaderr, feat_key="sp_landing_pos",
                                                               padding_value=0)
        sn_word_len_mean, sn_word_len_std = calculate_mean_std(dataloader=train_dataloaderr, feat_key="sn_word_len")

        # load model
        if args.group_embedding_baseline:
            model_cls = EyettentionGroupEmbedding
        elif args.model_variant == 'full':
            model_cls = MoRe
        elif args.model_variant == 'reduced':
            model_cls = MoReReduced
        dnn = model_cls(cf)

        # training
        episode = 0
        optimizer = Adam(dnn.parameters(), lr=cf["lr"])
        dnn.train()
        dnn.to(device)
        av_score = deque(maxlen=100)
        old_score = 1e10
        save_ep_couter = 0
        print('Start training')
        for episode_i in range(episode, cf["n_epochs"] + 1):
            dnn.train()
            print('episode:', episode_i)
            counter = 0
            for batchh in train_dataloaderr:
                counter += 1
                batchh.keys()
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

                # normalize gaze features
                mask = ~torch.eq(sp_fix_dur, 0)
                sp_fix_dur = (sp_fix_dur - fix_dur_mean) / fix_dur_std * mask
                sp_landing_pos = (sp_landing_pos - landing_pos_mean) / landing_pos_std * mask
                sp_fix_dur = torch.nan_to_num(sp_fix_dur)
                sp_landing_pos = torch.nan_to_num(sp_landing_pos)
                sn_word_len = (sn_word_len - sn_word_len_mean) / sn_word_len_std
                sn_word_len = torch.nan_to_num(sn_word_len)

                # zero old gradients
                optimizer.zero_grad()

                # get the group id for routing for the batch
                group_id = batchh['group_id'].to(device).long()

                # predict output with DNN
                dnn_out= dnn(sn_emd=sn_input_ids,
                                             sn_mask=sn_attention_mask,
                                             sp_emd=sp_input_ids,
                                             sp_pos=sp_pos,
                                             word_ids_sn=word_ids_sn,
                                             word_ids_sp=word_ids_sp,
                                             sp_fix_dur=sp_fix_dur,
                                             sp_landing_pos=sp_landing_pos,
                                             sn_word_len=sn_word_len,
                                             group_id=group_id)


                dnn_out = dnn_out.permute(0, 2, 1)  # [batch, dec_o_dim, step]

                # prepare label and mask
                pad_mask, label = load_label(sp_pos, cf, le, device)
                # print (label)
                loss = nn.CrossEntropyLoss(reduction="none")
                prediction_loss = torch.mean(torch.masked_select(loss(dnn_out, label), ~pad_mask))
                batch_error = prediction_loss

                # backpropagate loss
                batch_error.backward()
                # clip gradients
                gradient_clipping(dnn, cf["max_grad_norm"])

                # learn
                optimizer.step()
                av_score.append(batch_error.to('cpu').detach().numpy())
                print('counter:', counter)
                print('\rSample {}\tAverage Error: {:.10f} '.format(counter, np.mean(av_score)), end=" ")
            loss_dict['train_loss'].append(np.mean(av_score))

            val_loss = []
            dnn.eval()
            for batchh in val_dataloaderr:
                with torch.no_grad():
                    sn_input_ids_val = batchh["sn_input_ids"].to(device)
                    sn_attention_mask_val = batchh["sn_attention_mask"].to(device)
                    word_ids_sn_val = batchh["word_ids_sn"].to(device)
                    sn_word_len_val = batchh["sn_word_len"].to(device)

                    sp_input_ids_val = batchh["sp_input_ids"].to(device)
                    sp_attention_mask_val = batchh["sp_attention_mask"].to(device)
                    word_ids_sp_val = batchh["word_ids_sp"].to(device)

                    sp_pos_val = batchh["sp_pos"].to(device)
                    sp_landing_pos_val = batchh["sp_landing_pos"].to(device)
                    sp_fix_dur_val = (batchh["sp_fix_dur"] / 1000).to(device)

                    # normalize gaze features
                    mask = ~torch.eq(sp_fix_dur_val, 0)
                    sp_fix_dur_val = (sp_fix_dur_val - fix_dur_mean) / fix_dur_std * mask
                    sp_landing_pos_val = (sp_landing_pos_val - landing_pos_mean) / landing_pos_std * mask
                    sp_fix_dur_val = torch.nan_to_num(sp_fix_dur_val)
                    sp_landing_pos_val = torch.nan_to_num(sp_landing_pos_val)
                    sn_word_len_val = (sn_word_len_val - sn_word_len_mean) / sn_word_len_std
                    sn_word_len_val = torch.nan_to_num(sn_word_len_val)
                    group_id_val = batchh["group_id"].to(device).long()

                    dnn_out_val  = dnn(sn_emd=sn_input_ids_val,
                                                         sn_mask=sn_attention_mask_val,
                                                         sp_emd=sp_input_ids_val,
                                                         sp_pos=sp_pos_val,
                                                         word_ids_sn=word_ids_sn_val,
                                                         word_ids_sp=word_ids_sp_val,
                                                         sp_fix_dur=sp_fix_dur_val,
                                                         sp_landing_pos=sp_landing_pos_val,
                                                         sn_word_len=sn_word_len_val,
                                                         group_id=group_id_val)
                    if isinstance(dnn_out_val, tuple):
                        dnn_out_val = dnn_out_val[0]
                    dnn_out_val = dnn_out_val.permute(0, 2, 1)  # [batch, dec_o_dim, step

                    # prepare label and mask
                    pad_mask_val, label_val = load_label(sp_pos_val, cf, le, device)
                    batch_error_val = torch.mean(torch.masked_select(loss(dnn_out_val, label_val), ~pad_mask_val))
                    val_loss.append(batch_error_val.detach().to('cpu').numpy())
            print('\nvalidation loss is {} \n'.format(np.mean(val_loss)))
            loss_dict['val_loss'].append(np.mean(val_loss))

            if np.mean(val_loss) < old_score:
                # save model if val loss is smallest
                torch.save(
                    dnn.state_dict(),
                    os.path.join(
                        args.save_data_folder,
                        f"CELoss_COPCO_{routing}_routing_{more_name}_{args.train_population}_groups_"
                        f"{args.test_mode}_{model_name}_{args.atten_type}_newloss_fold{fold_indx}.pth",
                    ),
                )
                old_score = np.mean(val_loss)
                print('\nsaved model state dict\n')
                save_ep_couter = episode_i
            else:
                # early stopping
                if episode_i - save_ep_couter >= cf["earlystop_patience"]:
                    break

        # evaluation
        dnn.eval()
        res_llh = []
        dnn.load_state_dict(torch.load(os.path.join(args.save_data_folder,
                                                    f'CELoss_COPCO_{routing}_routing_{more_name}_{args.train_population}_groups_{args.test_mode}_{model_name}_{args.atten_type}_newloss_fold{fold_indx}.pth'),
                                       map_location='cpu'))
        dnn.to(device)
        batch_indx = 0
        gid_name_map = group_id_to_name(cf)
        test_ll_by_gid = {}  # group_id -> list of per-sample log-likelihood arrays
        for batchh in test_dataloaderr:
            with torch.no_grad():
                batch_sent_ids = batchh["sent_id"].tolist()
                batch_sub_ids = batchh["sub_id"]
                batch_group_ids = batchh["group_id"].tolist()
                sent_id_list.extend(batch_sent_ids)
                sent_id_batch_list.append(batch_sent_ids)
                sub_id_batch_list.append(batch_sub_ids)
                group_id_batch_list.append(batch_group_ids)
                if bool(args.scanpath_gen_flag):
                    fold_batch_list.append(fold_indx)

                sn_input_ids_test = batchh["sn_input_ids"].to(device)
                sn_attention_mask_test = batchh["sn_attention_mask"].to(device)
                word_ids_sn_test = batchh["word_ids_sn"].to(device)
                sn_word_len_test = batchh["sn_word_len"].to(device)

                sp_input_ids_test = batchh["sp_input_ids"].to(device)
                sp_attention_mask_test = batchh["sp_attention_mask"].to(device)
                word_ids_sp_test = batchh["word_ids_sp"].to(device)

                sp_pos_test = batchh["sp_pos"].to(device)
                sp_landing_pos_test = batchh["sp_landing_pos"].to(device)
                sp_fix_dur_test = (batchh["sp_fix_dur"] / 1000).to(device)

                # normalize gaze features
                mask = ~torch.eq(sp_fix_dur_test, 0)
                sp_fix_dur_test = (sp_fix_dur_test - fix_dur_mean) / fix_dur_std * mask
                sp_landing_pos_test = (sp_landing_pos_test - landing_pos_mean) / landing_pos_std * mask
                sp_fix_dur_test = torch.nan_to_num(sp_fix_dur_test)
                sp_landing_pos_test = torch.nan_to_num(sp_landing_pos_test)
                sn_word_len_test = (sn_word_len_test - sn_word_len_mean) / sn_word_len_std
                sn_word_len_test = torch.nan_to_num(sn_word_len_test)

                group_id_test = batchh["group_id"].to(device).long()
                dnn_out_test = dnn(sn_emd=sn_input_ids_test,
                                                       sn_mask=sn_attention_mask_test,
                                                       sp_emd=sp_input_ids_test,
                                                       sp_pos=sp_pos_test,
                                                       word_ids_sn=word_ids_sn_test,
                                                       word_ids_sp=word_ids_sp_test,
                                                       sp_fix_dur=sp_fix_dur_test,
                                                       sp_landing_pos=sp_landing_pos_test,
                                                       sn_word_len=sn_word_len_test, group_id=group_id_test)
                if isinstance(dnn_out_test, tuple):
                    dnn_out_test = dnn_out_test[0]

                # We do not use nn.CrossEntropyLoss here to calculate the likelihood because it combines nn.LogSoftmax and nn.NLL,
                # while nn.LogSoftmax returns a log value based on e, we want 2 instead
                # m = nn.LogSoftmax(dim=2) -- base e, we want base 2
                m = nn.Softmax(dim=2)
                dnn_out_test = m(dnn_out_test).detach().to('cpu').numpy()

                # prepare label and mask
                pad_mask_test, label_test = load_label(sp_pos_test, cf, le, 'cpu')
                pred = dnn_out_test.argmax(axis=2)
                # compute log likelihood for the batch samples
                res_batch = eval_log_llh(dnn_out_test, label_test, pad_mask_test)
                res_llh.append(np.array(res_batch))

                # Group-wise evaluation is computed only within the current held-out test fold.
                # This preserves the new-reader setting and avoids leakage from training readers.
                batch_ll = np.asarray(res_batch, dtype=float)
                batch_gid = group_id_test.detach().cpu().numpy().astype(int)
                for gid in np.unique(batch_gid):
                    test_ll_by_gid.setdefault(int(gid), []).append(batch_ll[batch_gid == gid])

                if bool(args.scanpath_gen_flag) == True:
                    sn_len = (torch.max(torch.nan_to_num(word_ids_sn_test), dim=1)[0] + 1 - 2).detach().to(
                        'cpu').numpy()

                    sp_dnn,_, decoder_gate_weights, query_gate_weights = dnn.scanpath_generation(
                        sn_emd=sn_input_ids_test,
                        sn_mask=sn_attention_mask_test,
                        word_ids_sn=word_ids_sn_test,
                        sn_word_len=sn_word_len_test,
                        le=le,
                        max_pred_len=cf['max_pred_len'],
                        group_id=group_id_test
                    )

                    decoder_gate_weights_list.append(decoder_gate_weights)
                    query_gate_weights_list.append(query_gate_weights)

                    sp_dnn, sp_human = prepare_scanpath(
                        sp_dnn.detach().to('cpu').numpy(),
                        sn_len,
                        sp_pos_test,
                        cf
                    )

                    sp_dnn_list.extend(sp_dnn)
                    sp_human_list.extend(sp_human)

                batch_indx += 1

        res_llh = np.concatenate(res_llh).ravel()
        loss_dict['test_ll'].append(res_llh)
        loss_dict["test_ll_mean"] = float(res_llh.mean())
        loss_dict["test_nll_mean"] = float((-res_llh).mean())

        test_ll_by_group = {}
        test_ll_mean_by_group = {}
        test_nll_mean_by_group = {}
        test_count_by_group = {}

        for gid, chunks in test_ll_by_gid.items():
            if len(chunks) == 0:
                continue
            arr = np.concatenate(chunks).ravel()
            name = gid_name_map.get(int(gid), f"gid_{int(gid)}")
            test_ll_by_group[name] = arr
            test_ll_mean_by_group[name] = float(arr.mean())
            test_nll_mean_by_group[name] = float((-arr).mean())
            test_count_by_group[name] = int(arr.size)

        loss_dict["test_ll_by_group"] = test_ll_by_group
        loss_dict["test_ll_mean_by_group"] = test_ll_mean_by_group
        loss_dict["test_nll_mean_by_group"] = test_nll_mean_by_group
        loss_dict["test_count_by_group"] = test_count_by_group

        loss_dict['fix_dur_mean'] = fix_dur_mean
        loss_dict['fix_dur_std'] = fix_dur_std
        loss_dict['landing_pos_mean'] = landing_pos_mean
        loss_dict['landing_pos_std'] = landing_pos_std
        loss_dict['sn_word_len_mean'] = sn_word_len_mean
        loss_dict['sn_word_len_std'] = sn_word_len_std
        print('\nTest likelihood is {} \n'.format(np.mean(res_llh)))
        print('Test NLL is {} \n'.format((-res_llh).mean()))
        print('Group-wise test NLL:', test_nll_mean_by_group, '\n')

        # save results
        with open(
                os.path.join(
                    args.save_data_folder,
                    f"res_COPCO_{routing}_routing_{more_name}_{args.train_population}_groups_"
                    f"{args.test_population}_test_{args.test_mode}_{model_name}_"
                    f"{args.atten_type}_newloss_fold{fold_indx}.pickle",
                ),
                'wb') as handle:
            pickle.dump(loss_dict, handle, protocol=pickle.HIGHEST_PROTOCOL)
        fold_indx += 1

    if bool(args.scanpath_gen_flag) == True:
        # save results
        # dic = {"sp_dnn": sp_dnn_list, "sp_human": sp_human_list}
        dic = {"sp_dnn": sp_dnn_list,
               "sp_human": sp_human_list,
               "sent_ids": sent_id_list,
               "decoder_gate_weights": decoder_gate_weights_list,
                "query_gate_weights": query_gate_weights_list,
               "sent_id_batches": sent_id_batch_list,
                "sub_id_batches": sub_id_batch_list,
                "group_id_batches": group_id_batch_list,
               "fold_batches": fold_batch_list,}
        with open(os.path.join(args.save_data_folder,
                               f'COPCO_{routing}_routing_{more_name}_{args.train_population}_groups_test_{args.test_population}_scanpath_generation_{model_name}_{args.test_mode}_{args.atten_type}.pickle'),
                  'wb') as handle:
            pickle.dump(dic, handle, protocol=pickle.HIGHEST_PROTOCOL)
