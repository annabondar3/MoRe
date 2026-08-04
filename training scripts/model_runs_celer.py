
from utils_2 import *
from sklearn.model_selection import KFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from transformers import AutoTokenizer
from model import MoRe
import model as model_module
from sklearn.preprocessing import LabelEncoder
from collections import deque
import pickle
import argparse

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='run MoRe on CELER dataset')
    parser.add_argument(
        '--test_mode',
        help='New Sentence Split: text, New Reader Split: subject',
        type=str,
        default='text'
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
        # default='./results/CELER/dyslexia/more_models_old/hard'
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
        default=150
    )

    parser.add_argument(
        "--more",
        choices=["more_hard", "more_soft", "more_hard_shared", "more_soft_shared"],
        default=None,
        help="MoRe setting"
    )

    parser.add_argument(
        "--use_balanced_more",
        action="store_true",
        help="Use MoRe_balanced with the auxiliary router overlap loss."
    )

    parser.add_argument(
        "--expert_balance_lambda",
        type=float,
        default=0.0,
        help="Weight for the MoRe_balanced auxiliary router overlap loss."
    )

    parser.add_argument("--expert_balance_beta_max", type=float, default=0.95)
    parser.add_argument("--expert_balance_beta_min", type=float, default=0.8)
    parser.add_argument("--expert_balance_beta_decay", type=float, default=0.999)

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
        help='select how the groups are split for MoRe, for CELER the options are: '
             'L1_L2 - the data is split into L1 and L2 readers'
             'L1,L2h,L2l- the data is split into L1, L2 high proficiency, L2 low proficiency groups, the routing is 3-ways',
        type=str,
    )

    parser.add_argument(
        '--train_population',
        help='select the groups on which the model is trained,:'
             'for CELER: all (the models are always trained on all the readers)',
        type=str,
    )

    parser.add_argument(
        '--test_population',
        help='select the groups for which the scanpath are generated at test time and on which the model is evaluated,:'
             'for CELER: all, L1, L2, L2_low, L2_high',
        type=str,
    )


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
        "model_pretrained": "bert-base-cased",
        "lr": 1e-3,
        "window": 1,
        "max_grad_norm": 10,
        "n_epochs": 1000,
        # "n_epochs": 2,
        "n_folds": 5,
        "dataset": 'celer',
        'decoder_routing': args.decoder,
        'query_routing':args.query,
        "window_width_group0":None,
        "window_width_group1":None,
        "atten_type": args.atten_type,
        # "batch_size": 256,
        "batch_size": 256,
        "group_split":args.group_split,
        'train_population': args.train_population,
        'test_population': args.test_population,
        "more":args.more,
        "max_sn_len": 110,  # max number of words in a sentence, include start token and end token
        "max_sn_token": 170,  # maximum number of tokens a sentence includes. include start token and end token
        "max_sp_len": 150,  # max number of words in a scanpath, include start token and end token
        "max_sp_token": 395,  # maximum number of tokens a scanpath includes. include start token and end token
        "norm_type": 'z-score',
        "earlystop_patience": 20,
        "max_pred_len": args.max_pred_len,
        "expert_balance_lambda": args.expert_balance_lambda,
        "expert_balance_beta_max": args.expert_balance_beta_max,
        "expert_balance_beta_min": args.expert_balance_beta_min,
        "expert_balance_beta_decay": args.expert_balance_beta_decay,
    }

    if args.decoder and not args.query:
        routing = "decoder"
    elif not args.decoder and args.query:
        routing = "query"
    elif args.decoder and args.query:
        routing = "full"
    else:
        routing = None

    ############################

    # these function is relevant for training/test in new subject settings
    def strat_labels_from_utils(reader_list, group_split):
        """In case the new reader setting is used, it's needed to ensure that the readers from each group appear in the final test set for evaluation
                on each reader group and overall on all the groups. For this the stratified test set with readers from each group is created for each fold, no readers overlap
                across the folds"""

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
            elif group_split == "L1,L2h,L2l":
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
        '''At evaluation the test metrics per group are computed-> map the group id back to the group name'''

        gs = cf.get("group_split", None)
        if gs == "L1,L2h,L2l":
            # gid 2 = L2_low, gid 1 = L2_high, gid 0 = L1
            return {0: "L1", 1: "L2_high", 2: "L2_low"}
        elif gs == "L1_L2":
            return {1: "L1", 0: "L2"}
        else:
            raise ValueError(gs)
        #########################################


    #Encode the label into interger categories, setting the exclusive category 'cf["max_sn_len"]-1' as the end sign
    le = LabelEncoder()
    le.fit(np.append(np.arange(-cf["max_sn_len"]+3, cf["max_sn_len"]-1), cf["max_sn_len"]-1))
    #le.classes_

    #load corpus
    word_info_df, _, eyemovement_df = load_corpus(cf["dataset"])


    # for celer in all the training settings all the reader groups (all the readers are used)
    #Make list with reader index
    if args.train_population == 'all':
        reader_list = load_celer_participant_group('all')
    # elif args.train_population == 'L1, dyslexic':
    #     reader_list = load_celer_participant_group('L1, dyslexic')
    # elif args.train_population == 'non-dyslexic':
    #     reader_list = load_celer_participant_group('non-dyslexic')
    else:
        reader_list= None
        raise KeyError ('The reader list is missing')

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
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=0)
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



    for train_idx, test_idx in kf.split(split_list):
        loss_dict = {'val_loss': [], 'train_loss': [], 'test_ll': [], 'test_AUC': []}
        list_train = [split_list[i] for i in train_idx]
        list_test = [split_list[i] for i in test_idx]

        # create train validation split for training the models:
        kf_val = KFold(n_splits=n_folds, shuffle=True, random_state=0)
        for train_index, val_index in kf_val.split(list_train):
            # we only evaluate a single fold
            break
        list_train_net = [list_train[i] for i in train_index]
        list_val_net = [list_train[i] for i in val_index]

        if args.test_mode == 'text':
            sn_list_train = list_train_net
            sn_list_val = list_val_net
            sn_list_test = list_test
            reader_list_train, reader_list_val = reader_list, reader_list

            if cf['test_population'] == 'all':
                reader_list_test = reader_list

            elif cf['test_population'] == 'L1':
                reader_list_test = load_celer_participant_group('L1')

            elif cf['test_population'] == 'L2':
                reader_list_test = load_celer_participant_group('L2')

            elif cf['test_population'] == 'L2_high':
                reader_list_test = load_celer_participant_group('L2_high')

            elif cf['test_population'] == 'L2_low':
                reader_list_test = load_celer_participant_group('L2_low')



        elif args.test_mode == 'subject':
            reader_list_train = list_train_net
            reader_list_val = list_val_net
            reader_list_test = list_test
            sn_list_train, sn_list_val, sn_list_test = sn_list, sn_list, sn_list

        # initialize tokenizer
        tokenizer = AutoTokenizer.from_pretrained(cf['model_pretrained'], fast=True)
        # Preparing batch data
        dataset_train = celerdataset(word_info_df, eyemovement_df, cf, reader_list_train, sn_list_train, tokenizer)
        train_dataloaderr = DataLoader(dataset_train, batch_size=cf["batch_size"], shuffle=True, drop_last=True)

        dataset_val = celerdataset(word_info_df, eyemovement_df, cf, reader_list_val, sn_list_val, tokenizer)
        val_dataloaderr = DataLoader(dataset_val, batch_size=cf["batch_size"], shuffle=False, drop_last=True)

        dataset_test = celerdataset(word_info_df, eyemovement_df, cf, reader_list_test, sn_list_test, tokenizer)
        test_dataloaderr = DataLoader(dataset_test, batch_size=cf["batch_size"], shuffle=False, drop_last=False)

        # z-score normalization for gaze features
        fix_dur_mean, fix_dur_std = calculate_mean_std(dataloader=train_dataloaderr, feat_key="sp_fix_dur", padding_value=0,
                                                       scale=1000)
        landing_pos_mean, landing_pos_std = calculate_mean_std(dataloader=train_dataloaderr, feat_key="sp_landing_pos",
                                                               padding_value=0)
        sn_word_len_mean, sn_word_len_std = calculate_mean_std(dataloader=train_dataloaderr, feat_key="sn_word_len")

        # load model
        model_cls = model_module.MoRe_balanced if args.use_balanced_more else MoRe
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
                expert_balance_loss = None
                if isinstance(dnn_out, tuple):
                    dnn_out, expert_balance_loss = dnn_out

                dnn_out = dnn_out.permute(0, 2, 1)  # [batch, dec_o_dim, step]

                # prepare label and mask
                pad_mask, label = load_label(sp_pos, cf, le, device)
                # print (label)
                loss = nn.CrossEntropyLoss(reduction="none")
                prediction_loss = torch.mean(torch.masked_select(loss(dnn_out, label), ~pad_mask))
                batch_error = prediction_loss
                if expert_balance_loss is not None:
                    batch_error = batch_error + args.expert_balance_lambda * expert_balance_loss

                # backpropagate loss
                batch_error.backward()
                # clip gradients
                gradient_clipping(dnn, cf["max_grad_norm"])

                # learn
                optimizer.step()
                av_score.append(batch_error.to('cpu').detach().numpy())
                # print('counter:', counter)
                # print('\rSample {}\tAverage Error: {:.10f} '.format(counter, np.mean(av_score)), end=" ")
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
                torch.save(dnn.state_dict(),
                           '{}/CELoss_CELER_{}_routing_{}_{}_groups_{}_MoRe_{}_newloss_fold{}.pth'.format( args.save_data_folder,routing,args.more,args.train_population,
                                                                                                      args.test_mode,
                                                                                                      args.atten_type,
                                                                                                      fold_indx))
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
                                                    f'CELoss_CELER_{routing}_routing_{args.more}_{args.train_population}_groups_{args.test_mode}_MoRe_{args.atten_type}_newloss_fold{fold_indx}.pth'),
                                       map_location='cpu'))
        dnn.to(device)
        batch_indx = 0
        for batchh in test_dataloaderr:
            with torch.no_grad():
                sent_id_list.extend(batchh["sent_id"])
                sent_id_batch_list.append(batchh["sent_id"])
                # sub_id_batch_list.append(batchh["sub_id"].tolist())
                sub_id_batch_list.append(batchh["sub_id"])
                group_id_batch_list.append(batchh["group_id"].tolist())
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

                if bool(args.scanpath_gen_flag) == True:
                    # sent_id_list.extend(batchh["sent_id"])
                    # sent_id_batch_list.append(batchh["sent_id"])
                    # sub_id_batch_list.append(batchh["sub_id"])
                    # group_id_batch_list.append(batchh["group_id"].tolist())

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
                    fold_batch_list.append(fold_indx)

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
        loss_dict['fix_dur_mean'] = fix_dur_mean
        loss_dict['fix_dur_std'] = fix_dur_std
        loss_dict['landing_pos_mean'] = landing_pos_mean
        loss_dict['landing_pos_std'] = landing_pos_std
        loss_dict['sn_word_len_mean'] = sn_word_len_mean
        loss_dict['sn_word_len_std'] = sn_word_len_std
        print('\nTest likelihood is {} \n'.format(np.mean(res_llh)))

        # save results
        with open(
                '{}/res_CELER_{}_routing_{}_{}_groups_{}_test_{}_MoRe_{}_newloss_fold{}.pickle'.format(args.save_data_folder,
                                                                                                      routing, args.more,
                                                                                                      args.train_population, args.test_population,
                                                                                                      args.test_mode,
                                                                                                      args.atten_type,
                                                                                                      fold_indx),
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
                               f'CELER_{routing}_routing_{args.more}_{args.train_population}_groups_test_{args.test_population}_scanpath_generation_MoRe_{args.test_mode}_{args.atten_type}.pickle'),
                  'wb') as handle:
            pickle.dump(dic, handle, protocol=pickle.HIGHEST_PROTOCOL)
