import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.nn.functional as F
import numpy as np
from torch.nn.functional import cross_entropy, softmax
from transformers import AutoConfig, AutoModel


class MoRe(nn.Module):
    def __init__(self, cf):
        # inherit from nn
        super().__init__()

        # define the attributes for the model
        self.cf = cf
        self.window_width = cf["window"]  # D
        self.atten_type = cf["atten_type"]
        self.hidden_size = 128
        self.more = cf["more"]  # can be:
        # more_hard - hard routing, 1 expert per group
        # more_soft - soft routing, every expert per token
        # more_hard_shared = hard routed, 1 expert per group, 1 shared expert
        # more_soft_shared = soft routed, every expert per token, 1 shared expert

        self.window_width_group0 = cf["window_width_group0"]
        self.window_width_group1 = cf["window_width_group1"]
        self.decoder_routing = cf["decoder_routing"]
        self.query_routing = cf["query_routing"]

        # self.num_groups = 3 if self.all_groups_routing else 2
        # self.num_gate_out = self.num_groups

        # for 3 groups routing
        if cf["group_split"] in {"L1_dysl_L2", "L1_dysl_sev_dysl_nsev", "L1_L2h_L2l"} and self.more is not None:
            self.all_groups_routing = True
        else:
            self.all_groups_routing = False

        # number of routed groups == number of gate outputs (2 or 3)
        self.num_groups = 3 if self.all_groups_routing else 2
        self.num_gate_out = self.num_groups

        # # learned reader-group embedding used by the soft routers
        # # This replaces the previous group-specific logit-bias embeddings.
        # # self.reader_group_emb_dim = 32
        # # self.reader_group_embedding = nn.Embedding(self.num_groups, self.reader_group_emb_dim)
        # if self.more in {"more_soft", "more_soft_shared"}:
        #     self.reader_group_emb_dim = 32
        #     self.reader_group_embedding = nn.Embedding(
        #         self.num_groups,
        #         self.reader_group_emb_dim
        #     )
        # else:
        #     self.reader_group_emb_dim = 0
        #
        # if self.more in {"more_hard", "more_hard_shared"} and cf["group_split"] in {"L1_dysl_L2", "L1_L2h_L2l"}:
        #     self.gate_bias0 = nn.Embedding(self.num_groups, self.num_gate_out)
        #     self.gate_bias512 = nn.Embedding(self.num_groups, self.num_gate_out)
        #     self.gate_bias256 = nn.Embedding(self.num_groups, self.num_gate_out)
        #     self.query_gate_bias = nn.Embedding(self.num_groups, self.num_gate_out)
        #
        #     nn.init.zeros_(self.gate_bias0.weight)
        #     nn.init.zeros_(self.gate_bias512.weight)
        #     nn.init.zeros_(self.gate_bias256.weight)
        #     nn.init.zeros_(self.query_gate_bias.weight)
        # elif self.more in {"more_hard", "more_hard_shared"} and cf["group_split"] not in {"L1_dysl_L2", "L1_L2h_L2l"}:
        #     self.reader_group_emb_dim = 32
        #     self.reader_group_embedding = nn.Embedding(
        #         self.num_groups,
        #         self.reader_group_emb_dim)

        # Soft models: current architecture uses reader-group embeddings
        if self.more in {"more_soft", "more_soft_shared"}:
            self.reader_group_emb_dim = 32
            self.reader_group_embedding = nn.Embedding(
                self.num_groups,
                self.reader_group_emb_dim
            )

        # Hard 2-group checkpoints were saved with reader_group_embedding (not used in the model)
        elif self.more in {"more_hard", "more_hard_shared"} and cf["group_split"] in {"dyslexic", "L1", "L1_L2"}:
            self.reader_group_emb_dim = 32
            self.reader_group_embedding = nn.Embedding(
                self.num_groups,
                self.reader_group_emb_dim
            )

        # Hard 3-group checkpoints were saved with old gate-bias parameters.
        elif self.more in {"more_hard", "more_hard_shared"} and cf["group_split"] in {"L1_dysl_L2", "L1_dysl_sev_dysl_nsev", "L1_L2h_L2l"}:
            self.reader_group_emb_dim = 0

            self.gate_bias0 = nn.Embedding(self.num_groups, self.num_gate_out)
            self.gate_bias512 = nn.Embedding(self.num_groups, self.num_gate_out)
            self.gate_bias256 = nn.Embedding(self.num_groups, self.num_gate_out)
            self.query_gate_bias = nn.Embedding(self.num_groups, self.num_gate_out)

            nn.init.zeros_(self.gate_bias0.weight)
            nn.init.zeros_(self.gate_bias512.weight)
            nn.init.zeros_(self.gate_bias256.weight)
            nn.init.zeros_(self.query_gate_bias.weight)

        else:
            # self.reader_group_emb_dim = 0
            self.reader_group_emb_dim = 32
            self.reader_group_embedding = nn.Embedding(
                self.num_groups,
                self.reader_group_emb_dim
            )



        # Word-Sequence Encoder
        # load config for the pretrained encoder
        encoder_config = AutoConfig.from_pretrained(self.cf["model_pretrained"])
        encoder_config.output_hidden_states = True

        # determine the CLS token id
        cfg = encoder_config

        start_id = getattr(cfg, "cls_token_id", None)
        if start_id is None:
            start_id = getattr(cfg, "bos_token_id", None)
        if start_id is None:
            start_id = getattr(cfg, "sep_token_id", None)
        if start_id is None:
            start_id = getattr(cfg, "eos_token_id", None)
        if start_id is None:
            start_id = getattr(cfg, "pad_token_id", None)

        if start_id is None:
            raise ValueError(
                "Could not determine a start token id. "
                "Pass it explicitly (e.g., from tokenizer.cls_token_id/bos_token_id)."
            )

        self.start_token_id = int(start_id)

        # load the pretrained encoder model
        self.encoder = AutoModel.from_pretrained(self.cf["model_pretrained"], config=encoder_config)

        # set the model to eval mode (dropout turned off)
        self.encoder.eval()

        # freeze the parameters in encoder model
        for param in self.encoder.parameters():
            param.requires_grad = False

        self.embedding_dropout = nn.Dropout(0.4)
        self.encoder_lstm = nn.LSTM(
            input_size=768,
            hidden_size=int(self.hidden_size / 2),
            num_layers=8,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )

        # Fixation-Sequence Encoder
        self.position_embeddings = nn.Embedding(
            encoder_config.max_position_embeddings,
            encoder_config.hidden_size,
        )
        self.LayerNorm = nn.LayerNorm(
            encoder_config.hidden_size,
            eps=encoder_config.layer_norm_eps,
        )

        # Decoder LSTM cells
        self.decoder_cell1 = nn.LSTMCell(768 + 2, self.hidden_size)
        self.decoder_cell2 = nn.LSTMCell(self.hidden_size, self.hidden_size)
        self.decoder_cell3 = nn.LSTMCell(self.hidden_size, self.hidden_size)
        self.decoder_cell4 = nn.LSTMCell(self.hidden_size, self.hidden_size)
        self.decoder_cell5 = nn.LSTMCell(self.hidden_size, self.hidden_size)
        self.decoder_cell6 = nn.LSTMCell(self.hidden_size, self.hidden_size)
        self.decoder_cell7 = nn.LSTMCell(self.hidden_size, self.hidden_size)
        self.decoder_cell8 = nn.LSTMCell(self.hidden_size, self.hidden_size)
        self.dropout_LSTM = nn.Dropout(0.2)

        ################# DEFINE THE EXPERTS FOR QUERY ROUTING ######################
        if self.more is not None and self.query_routing == True:
            self.attn_experts = nn.ModuleList(
                [
                    nn.Linear(self.hidden_size, self.hidden_size + 1),  # group 0
                    nn.Linear(self.hidden_size, self.hidden_size + 1),  # group 1
                    nn.Linear(self.hidden_size, self.hidden_size + 1),  # shared expert
                    nn.Linear(self.hidden_size, self.hidden_size + 1),  # group 2 for 3-group routing
                ]
            )

        # Soft query router now takes [ht ; reader_group_embedding]
        if self.more in {"more_soft", "more_soft_shared"} and self.query_routing == True:
            query_router_input_dim = self.hidden_size + self.reader_group_emb_dim
            self.gated_unit = nn.Sequential(
                nn.Linear(query_router_input_dim, self.hidden_size),
                nn.ReLU(),
                nn.Linear(self.hidden_size, self.num_gate_out),
            )

        if (
            self.more is None
            or self.more == "more_hard_shared"
            or self.more == "more_soft_shared"
            or self.more == "more_hard"
            or self.more == "more_soft"
        ):
            self.attn = nn.Linear(self.hidden_size, self.hidden_size + 1)

        # Decoder and decoder routing
        self.dropout_dense = nn.Dropout(0.2)

        self.decoder_dense = nn.Sequential(
            self.dropout_dense,
            nn.Linear(self.hidden_size * 2 + 1, 512),
            nn.ReLU(),
            self.dropout_dense,
            nn.Linear(512, 256),
            nn.ReLU(),
            self.dropout_dense,
            nn.Linear(256, 256),
            nn.ReLU(),
            self.dropout_dense,
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, self.cf["max_sn_len"] * 2 - 3),
        )

        if self.more in {"more_hard_shared", "more_hard"}:
            self.decoder_dense_1 = nn.Sequential(
                self.dropout_dense,
                nn.Linear(self.hidden_size * 2 + 1, 512),
                nn.ReLU(),
                self.dropout_dense,
                nn.Linear(512, 256),
                nn.ReLU(),
                self.dropout_dense,
                nn.Linear(256, 256),
                nn.ReLU(),
                self.dropout_dense,
                nn.Linear(256, 256),
                nn.ReLU(),
                nn.Linear(256, self.cf["max_sn_len"] * 2 - 3),
            )

            self.decoder_dense_2 = nn.Sequential(
                self.dropout_dense,
                nn.Linear(self.hidden_size * 2 + 1, 512),
                nn.ReLU(),
                self.dropout_dense,
                nn.Linear(512, 256),
                nn.ReLU(),
                self.dropout_dense,
                nn.Linear(256, 256),
                nn.ReLU(),
                self.dropout_dense,
                nn.Linear(256, 256),
                nn.ReLU(),
                nn.Linear(256, self.cf["max_sn_len"] * 2 - 3),
            )

            if self.all_groups_routing == True:
                self.decoder_dense_3 = nn.Sequential(
                    self.dropout_dense,
                    nn.Linear(self.hidden_size * 2 + 1, 512),
                    nn.ReLU(),
                    self.dropout_dense,
                    nn.Linear(512, 256),
                    nn.ReLU(),
                    self.dropout_dense,
                    nn.Linear(256, 256),
                    nn.ReLU(),
                    self.dropout_dense,
                    nn.Linear(256, 256),
                    nn.ReLU(),
                    nn.Linear(256, self.cf["max_sn_len"] * 2 - 3),
                )

        elif self.more in {"more_soft_shared", "more_soft"}:
            H0 = self.hidden_size * 2 + 1
            out_dim = self.cf["max_sn_len"] * 2 - 3
            dims = [H0, 512, 256, 256, 256, out_dim]
            L = len(dims) - 1

            # experts
            self.dec0 = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(L)])
            self.dec1 = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(L)])
            self.decS = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(L)])

            if self.all_groups_routing == True:
                self.dec2 = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(L)])

            # Soft decoder gates now take [h ; reader_group_embedding]
            self.gate0 = nn.Sequential(
                nn.Linear(H0 + self.reader_group_emb_dim, 512),
                nn.ReLU(),
                nn.Linear(512, self.num_gate_out),
            )

            self.gate512 = nn.Sequential(
                nn.Linear(512 + self.reader_group_emb_dim, 256),
                nn.ReLU(),
                nn.Linear(256, self.num_gate_out),
            )

            self.gate256 = nn.Sequential(
                nn.Linear(256 + self.reader_group_emb_dim, 128),
                nn.ReLU(),
                nn.Linear(128, self.num_gate_out),
            )

        # for scanpath generation
        self.softmax = nn.Softmax(dim=1)

    def pool_subword_to_word(self, subword_emb, word_ids_sn, target, pool_method="sum"):
        if target == "sn":
            max_len = self.cf["max_sn_len"]
        elif target == "sp":
            max_len = self.cf["max_sp_len"] - 1

        merged_word_emb = torch.empty(subword_emb.shape[0], 0, 768).to(subword_emb.device)

        for word_idx in range(max_len):
            word_mask = (word_ids_sn == word_idx).unsqueeze(2).repeat(1, 1, 768)

            if pool_method == "sum":
                pooled_word_emb = torch.sum(subword_emb * word_mask, 1).unsqueeze(1)
            elif pool_method == "mean":
                pooled_word_emb = torch.mean(subword_emb * word_mask, 1).unsqueeze(1)

            merged_word_emb = torch.cat([merged_word_emb, pooled_word_emb], dim=1)

        mask_word = torch.sum(merged_word_emb, 2).bool()
        return merged_word_emb, mask_word

    def encode(self, sn_emd, sn_mask, word_ids_sn, sn_word_len):
        outputs = self.encoder(input_ids=sn_emd, attention_mask=sn_mask)

        hidden_rep_orig = outputs[0]
        pooled_rep = outputs[1]

        if word_ids_sn != None:
            merged_word_emb, sn_mask_word = self.pool_subword_to_word(
                hidden_rep_orig,
                word_ids_sn,
                target="sn",
                pool_method="sum",
            )
        else:
            merged_word_emb, sn_mask_word = hidden_rep_orig, None

        hidden_rep = self.embedding_dropout(merged_word_emb)

        x, (hn, hc) = self.encoder_lstm(hidden_rep, None)

        x = torch.cat((x, sn_word_len[:, :, None]), dim=2)
        return x, sn_mask_word

    def cross_attention(self, ht, hs, sn_mask, cur_word_index, group_id=None):
        query_gate_p = None

        ####### QUERY ROUTING ###########
        if self.more is not None and self.all_groups_routing == False and self.query_routing == True:
            if group_id != None and self.more == "more_hard":
                q0 = self.attn_experts[0](ht.unsqueeze(1))
                q1 = self.attn_experts[1](ht.unsqueeze(1))
                g = group_id.view(-1, 1, 1).float()
                q = q0 * (1 - g) + q1 * g
                attn_prod = torch.matmul(q, hs.permute(0, 2, 1))

            elif group_id != None and self.more == "more_hard_shared":
                q0 = self.attn_experts[0](ht.unsqueeze(1)) * 0.5
                q1 = self.attn_experts[1](ht.unsqueeze(1)) * 0.5
                q_shared = self.attn_experts[2](ht.unsqueeze(1)) * 0.5

                g = group_id.view(-1, 1, 1).float()
                q = q0 * (1 - g) + q1 * g + q_shared

                attn_prod = torch.matmul(q, hs.permute(0, 2, 1))

            elif group_id != None and self.more == "more_soft":
                q0 = self.attn_experts[0](ht.unsqueeze(1))
                q1 = self.attn_experts[1](ht.unsqueeze(1))

                reader_vec = self.reader_group_embedding(group_id.view(-1).long())
                gate_input = torch.cat([ht, reader_vec], dim=-1)
                gate_logits = self.gated_unit(gate_input)

                p = torch.softmax(gate_logits, dim=-1)
                query_gate_p = p
                p0 = p[:, 0].view(-1, 1, 1)
                p1 = p[:, 1].view(-1, 1, 1)

                q = p0 * q0 + p1 * q1
                attn_prod = torch.matmul(q, hs.permute(0, 2, 1))

            elif group_id != None and self.more == "more_soft_shared":
                q0 = self.attn_experts[0](ht.unsqueeze(1))
                q1 = self.attn_experts[1](ht.unsqueeze(1))

                reader_vec = self.reader_group_embedding(group_id.view(-1).long())
                gate_input = torch.cat([ht, reader_vec], dim=-1)
                gate_logits = self.gated_unit(gate_input)

                p = torch.softmax(gate_logits, dim=-1)
                query_gate_p = p
                p0 = p[:, 0].view(-1, 1, 1)
                p1 = p[:, 1].view(-1, 1, 1)

                q_routed = p0 * q0 + p1 * q1
                q_shared = self.attn_experts[2](ht.unsqueeze(1))

                q = q_shared + q_routed
                attn_prod = torch.matmul(q, hs.permute(0, 2, 1))

        elif self.more is not None and self.all_groups_routing == True and self.query_routing == True:
            if group_id != None and self.more == "more_hard":
                q0 = self.attn_experts[0](ht.unsqueeze(1))
                q1 = self.attn_experts[1](ht.unsqueeze(1))
                q2 = self.attn_experts[3](ht.unsqueeze(1))

                gid = group_id.view(-1).long()
                m0 = (gid == 0).float().view(-1, 1, 1)
                m1 = (gid == 1).float().view(-1, 1, 1)
                m2 = (gid == 2).float().view(-1, 1, 1)

                q = q0 * m0 + q1 * m1 + q2 * m2
                attn_prod = torch.matmul(q, hs.permute(0, 2, 1))

            elif group_id != None and self.more == "more_hard_shared":
                q0 = self.attn_experts[0](ht.unsqueeze(1)) * 0.5
                q1 = self.attn_experts[1](ht.unsqueeze(1)) * 0.5
                q2 = self.attn_experts[3](ht.unsqueeze(1)) * 0.5
                q_shared = self.attn_experts[2](ht.unsqueeze(1)) * 0.5

                gid = group_id.view(-1).long()
                m0 = (gid == 0).float().view(-1, 1, 1)
                m1 = (gid == 1).float().view(-1, 1, 1)
                m2 = (gid == 2).float().view(-1, 1, 1)

                q = (q0 * m0 + q1 * m1 + q2 * m2) + q_shared
                attn_prod = torch.matmul(q, hs.permute(0, 2, 1))

            elif group_id != None and self.more == "more_soft":
                q0 = self.attn_experts[0](ht.unsqueeze(1))
                q1 = self.attn_experts[1](ht.unsqueeze(1))
                q2 = self.attn_experts[3](ht.unsqueeze(1))

                reader_vec = self.reader_group_embedding(group_id.view(-1).long())
                gate_input = torch.cat([ht, reader_vec], dim=-1)
                gate_logits = self.gated_unit(gate_input)

                p = torch.softmax(gate_logits, dim=-1)
                query_gate_p = p
                p0 = p[:, 0].view(-1, 1, 1)
                p1 = p[:, 1].view(-1, 1, 1)
                p2 = p[:, 2].view(-1, 1, 1)

                q = p0 * q0 + p1 * q1 + p2 * q2
                attn_prod = torch.matmul(q, hs.permute(0, 2, 1))

            elif group_id != None and self.more == "more_soft_shared":
                q0 = self.attn_experts[0](ht.unsqueeze(1))
                q1 = self.attn_experts[1](ht.unsqueeze(1))
                q2 = self.attn_experts[3](ht.unsqueeze(1))

                reader_vec = self.reader_group_embedding(group_id.view(-1).long())
                gate_input = torch.cat([ht, reader_vec], dim=-1)
                gate_logits = self.gated_unit(gate_input)

                p = torch.softmax(gate_logits, dim=-1)
                query_gate_p = p
                p0 = p[:, 0].view(-1, 1, 1)
                p1 = p[:, 1].view(-1, 1, 1)
                p2 = p[:, 2].view(-1, 1, 1)

                q_routed = p0 * q0 + p1 * q1 + p2 * q2
                q_shared = self.attn_experts[2](ht.unsqueeze(1))

                q = q_shared + q_routed
                attn_prod = torch.matmul(q, hs.permute(0, 2, 1))

        else:
            attn_prod = torch.matmul(self.attn(ht.unsqueeze(1)), hs.permute(0, 2, 1))

        ########## ATTENTION ##########
        if self.atten_type == "global":
            attn_prod = attn_prod + (~sn_mask).unsqueeze(1) * -1e9
            att_weight = softmax(attn_prod, dim=2)

        else:
            if (
                group_id is not None
                and self.more is not None
                and self.window_width_group0 is not None
                and self.window_width_group1 is not None
            ):
                aligned_position = cur_word_index

                ww = torch.full_like(aligned_position, int(self.window_width), dtype=torch.long)

                if (group_id is not None) and (self.more is not None):
                    gid = group_id.long()
                    ww0 = torch.full_like(ww, int(self.window_width_group0))
                    ww1 = torch.full_like(ww, int(self.window_width_group1))
                    ww = torch.where(gid == 0, ww0, ww1)

                    left = torch.where(
                        aligned_position - ww >= 0,
                        aligned_position - ww,
                        torch.zeros_like(aligned_position),
                    )

                    right = torch.where(
                        aligned_position + ww <= self.cf["max_sn_len"] - 1,
                        aligned_position + ww,
                        torch.full_like(aligned_position, self.cf["max_sn_len"] - 1),
                    )

                    sen_seq = torch.arange(self.cf["max_sn_len"])[None, :].expand(
                        sn_mask.shape[0],
                        self.cf["max_sn_len"],
                    ).to(sn_mask.device)

                    outside_win_mask = (sen_seq < left.unsqueeze(1)) + (sen_seq > right.unsqueeze(1))

                    attn_prod = attn_prod + (~sn_mask + outside_win_mask).unsqueeze(1) * -1e9
                    att_weight = softmax(attn_prod, dim=2)

                    if self.atten_type == "local-g":
                        sigma2 = torch.square((ww.float() / 2.0).unsqueeze(1)).clamp_min(1e-6)
                        gauss_factor = torch.exp(
                            -torch.square(sen_seq.float() - aligned_position.unsqueeze(1).float())
                            / (2.0 * sigma2)
                        )
                        att_weight = att_weight * gauss_factor.unsqueeze(1)

            else:
                aligned_position = cur_word_index

                left = torch.where(
                    aligned_position - self.window_width >= 0,
                    aligned_position - self.window_width,
                    0,
                )
                right = torch.where(
                    aligned_position + self.window_width <= self.cf["max_sn_len"] - 1,
                    aligned_position + self.window_width,
                    self.cf["max_sn_len"] - 1,
                )

                sen_seq = torch.arange(self.cf["max_sn_len"])[None, :].expand(
                    sn_mask.shape[0],
                    self.cf["max_sn_len"],
                ).to(sn_mask.device)

                outside_win_mask = (sen_seq < left.unsqueeze(1)) + (sen_seq > right.unsqueeze(1))
                attn_prod = attn_prod + (~sn_mask + outside_win_mask).unsqueeze(1) * -1e9

                att_weight = softmax(attn_prod, dim=2)

                if self.atten_type == "local-g":
                    gauss = lambda s: torch.exp(
                        -torch.square(s - aligned_position.unsqueeze(1))
                        / (2 * torch.square(torch.tensor(self.window_width / 2)))
                    )
                    gauss_factor = gauss(sen_seq)
                    att_weight = att_weight * gauss_factor.unsqueeze(1)

        return att_weight, query_gate_p

    def decode(
        self,
        sp_emd,
        sn_mask,
        sp_pos,
        enc_out,
        sp_fix_dur,
        sp_landing_pos,
        word_ids_sp,
        group_id=None,
        return_decoder_gates=False,
        return_router_probs=False,
    ):
        hn = torch.zeros(8, sp_emd.shape[0], self.hidden_size).to(sp_emd.device)
        hc = torch.zeros(8, sp_emd.shape[0], self.hidden_size).to(sp_emd.device)

        hx, cx = hn[0, :, :], hc[0, :, :]
        hx2, cx2 = hn[1, :, :], hc[1, :, :]
        hx3, cx3 = hn[2, :, :], hc[2, :, :]
        hx4, cx4 = hn[3, :, :], hc[3, :, :]
        hx5, cx5 = hn[4, :, :], hc[4, :, :]
        hx6, cx6 = hn[5, :, :], hc[5, :, :]
        hx7, cx7 = hn[6, :, :], hc[6, :, :]
        hx8, cx8 = hn[7, :, :], hc[7, :, :]

        dec_emb_in = self.encoder.get_input_embeddings()(sp_emd[:, :-1])

        if word_ids_sp is not None:
            sp_merged_word_emd, sp_mask_word = self.pool_subword_to_word(
                dec_emb_in,
                word_ids_sp[:, :-1],
                target="sp",
                pool_method="sum",
            )
        else:
            sp_merged_word_emd, sp_mask_word = dec_emb_in, None

        position_embeddings = self.position_embeddings(sp_pos[:, :-1])
        dec_emb_in = sp_merged_word_emd + position_embeddings
        dec_emb_in = self.LayerNorm(dec_emb_in)
        dec_emb_in = dec_emb_in.permute(1, 0, 2)
        dec_emb_in = self.embedding_dropout(dec_emb_in)

        if sp_landing_pos is not None:
            dec_emb_in = torch.cat((dec_emb_in, sp_landing_pos.permute(1, 0)[:-1, :, None]), dim=2)

        if sp_fix_dur is not None:
            dec_emb_in = torch.cat((dec_emb_in, sp_fix_dur.permute(1, 0)[:-1, :, None]), dim=2)

        output = []
        decoder_gate_weights = []
        query_router_probs = []
        decoder_router_probs = []

        for i in range(dec_emb_in.shape[0]):
            hx, cx = self.decoder_cell1(dec_emb_in[i], (hx, cx))
            hx2, cx2 = self.decoder_cell2(self.dropout_LSTM(hx), (hx2, cx2))
            hx3, cx3 = self.decoder_cell3(self.dropout_LSTM(hx2), (hx3, cx3))
            hx4, cx4 = self.decoder_cell4(self.dropout_LSTM(hx3), (hx4, cx4))
            hx5, cx5 = self.decoder_cell5(self.dropout_LSTM(hx4), (hx5, cx5))
            hx6, cx6 = self.decoder_cell6(self.dropout_LSTM(hx5), (hx6, cx6))
            hx7, cx7 = self.decoder_cell7(self.dropout_LSTM(hx6), (hx7, cx7))
            hx8, cx8 = self.decoder_cell8(self.dropout_LSTM(hx7), (hx8, cx8))

            att_weight, query_gate_p = self.cross_attention(
                ht=hx8,
                hs=enc_out,
                sn_mask=sn_mask,
                cur_word_index=sp_pos[:, i],
                group_id=group_id,
            )
            if return_router_probs and query_gate_p is not None:
                query_router_probs.append(query_gate_p)

            context = torch.matmul(att_weight, enc_out)

            hc = torch.cat([context.squeeze(1), hx8], dim=1)

            ################## DECODER ROUTING ##########################################################
            if self.decoder_routing and group_id is not None and self.more in {"more_hard", "more_hard_shared"}:
                gid = group_id.view(-1).long()

                out0 = self.decoder_dense_1(hc)
                out1 = self.decoder_dense_2(hc)

                if self.all_groups_routing == True:
                    out2 = self.decoder_dense_3(hc)

                    m0 = (gid == 0).float().unsqueeze(1)
                    m1 = (gid == 1).float().unsqueeze(1)
                    m2 = (gid == 2).float().unsqueeze(1)

                    out = out0 * m0 + out1 * m1 + out2 * m2
                else:
                    gid01 = (gid == 1).float().unsqueeze(1)
                    out = out0 * (1.0 - gid01) + out1 * gid01

                if self.more == "more_hard_shared":
                    out_shared = self.decoder_dense(hc)
                    result = out + out_shared
                else:
                    result = out


            elif self.decoder_routing and self.more in {"more_soft", "more_soft_shared"}:
                h = hc
                L = len(self.dec0)

                if group_id is None:
                    raise ValueError("group_id must be provided for soft decoder routing.")
                gid = group_id.view(-1).long()
                if self.reader_group_emb_dim > 0:
                    reader_vec = self.reader_group_embedding(gid)
                else:
                    reader_vec = None
                decoder_gate_weights_this_timestep = []
                decoder_router_probs_this_timestep = []
                for li in range(L):
                    if reader_vec is not None:
                        gate_input = torch.cat([h, reader_vec], dim=-1)
                    else:
                        gate_input = h
                    if li == 0:

                        gate_logits = self.gate0(gate_input)
                        if hasattr(self, "gate_bias0"):
                            gate_logits = gate_logits + self.gate_bias0(gid)
                    elif li == 1:
                        gate_logits = self.gate512(gate_input)
                        if hasattr(self, "gate_bias512"):
                            gate_logits = gate_logits + self.gate_bias512(gid)
                    else:
                        gate_logits = self.gate256(gate_input)
                        if hasattr(self, "gate_bias256"):
                            gate_logits = gate_logits + self.gate_bias256(gid)
                    p = torch.softmax(gate_logits, dim=-1)
                    if return_router_probs:
                        decoder_router_probs_this_timestep.append(p)
                    if return_decoder_gates:
                        decoder_gate_weights_this_timestep.append(p.detach().cpu())
                    if self.all_groups_routing == True:
                        p0, p1, p2 = p[:, 0:1], p[:, 1:2], p[:, 2:3]
                        h0 = self.dec0[li](h)
                        h1 = self.dec1[li](h)
                        h2 = self.dec2[li](h)
                        h_mix = p0 * h0 + p1 * h1 + p2 * h2
                    else:
                        p0, p1 = p[:, 0:1], p[:, 1:2]
                        h0 = self.dec0[li](h)
                        h1 = self.dec1[li](h)
                        h_mix = p0 * h0 + p1 * h1
                    if self.more == "more_soft_shared":
                        h_mix = h_mix + self.decS[li](h)
                    if li < L - 1:
                        h = self.dropout_dense(F.relu(h_mix))
                    else:
                        h = h_mix
                if return_decoder_gates:
                    decoder_gate_weights.append(

                        torch.stack(decoder_gate_weights_this_timestep, dim=1)

                    )
                if return_router_probs:
                    decoder_router_probs.append(torch.stack(decoder_router_probs_this_timestep, dim=1))
                result = h

            else:
                result = self.decoder_dense(hc)

            output.append(result)

        output = torch.stack(output, dim=0)
        output = output.permute(1, 0, 2)


        # to track the probabilities assigned by the routers in diff layers
        if return_router_probs:
            router_probs = {
                "query": torch.stack(query_router_probs, dim=1) if len(query_router_probs) > 0 else None,
                "decoder": torch.stack(decoder_router_probs, dim=1) if len(decoder_router_probs) > 0 else None,
            }
            return output, router_probs

        if return_decoder_gates:
            if len(decoder_gate_weights) > 0:
                decoder_gate_weights = torch.stack(decoder_gate_weights, dim=1)
            else:
                decoder_gate_weights = None

            return output, decoder_gate_weights

        return output

    def forward(
        self,
        sn_emd,
        sn_mask,
        sp_emd,
        sp_pos,
        word_ids_sn,
        word_ids_sp,
        sp_fix_dur,
        sp_landing_pos,
        sn_word_len,
        group_id=None,
        return_decoder_gates=False,
        return_router_probs=False,
    ):
        x, sn_mask_word = self.encode(sn_emd, sn_mask, word_ids_sn, sn_word_len)

        if sn_mask_word is None:
            sn_mask = torch.Tensor.bool(sn_mask)
            pred = self.decode(
                sp_emd,
                sn_mask,
                sp_pos,
                x,
                sp_fix_dur,
                sp_landing_pos,
                word_ids_sp,
                group_id=group_id,
                return_decoder_gates=return_decoder_gates,
                return_router_probs=return_router_probs,
            )
        else:
            pred = self.decode(
                sp_emd,
                sn_mask_word,
                sp_pos,
                x,
                sp_fix_dur,
                sp_landing_pos,
                word_ids_sp,
                group_id=group_id,
                return_decoder_gates=return_decoder_gates,
                return_router_probs=return_router_probs,
            )

        return pred

    def scanpath_generation(
        self,
        sn_emd,
        sn_mask,
        word_ids_sn,
        sn_word_len,
        le,
        max_pred_len=60,
        group_id=None,
    ):
        enc_out, sn_mask_word = self.encode(sn_emd, sn_mask, word_ids_sn, sn_word_len)

        if sn_mask_word is None:
            sn_mask = torch.Tensor.bool(sn_mask)
        else:
            sn_mask = sn_mask_word

        sn_len = torch.sum(sn_mask, axis=1) - 2

        hn = torch.zeros(8, sn_emd.shape[0], self.hidden_size).to(sn_emd.device)
        hc = torch.zeros(8, sn_emd.shape[0], self.hidden_size).to(sn_emd.device)

        hx, cx = hn[0, :, :], hc[0, :, :]
        hx2, cx2 = hn[1, :, :], hc[1, :, :]
        hx3, cx3 = hn[2, :, :], hc[2, :, :]
        hx4, cx4 = hn[3, :, :], hc[3, :, :]
        hx5, cx5 = hn[4, :, :], hc[4, :, :]
        hx6, cx6 = hn[5, :, :], hc[5, :, :]
        hx7, cx7 = hn[6, :, :], hc[6, :, :]
        hx8, cx8 = hn[7, :, :], hc[7, :, :]

        dec_in_start = torch.full(
            (sn_mask.shape[0],),
            self.start_token_id,
            dtype=torch.long,
            device=sn_mask.device,
        )

        dec_emb_in = self.encoder.get_input_embeddings()(dec_in_start)

        start_pos = torch.zeros(sn_mask.shape[0]).to(sn_mask.device)
        position_embeddings = self.position_embeddings(start_pos.long())
        dec_emb_in = dec_emb_in + position_embeddings
        dec_emb_in = self.LayerNorm(dec_emb_in)

        dec_in = torch.cat((dec_emb_in, torch.zeros(dec_emb_in.shape[0], 2).to(sn_emd.device)), dim=1)

        output = []
        density_prediction = []
        pred_counter = 0
        query_gate_weights = []
        decoder_gate_weights = []

        output.append(start_pos.long())

        for p in range(max_pred_len - 1):
            hx, cx = self.decoder_cell1(dec_in, (hx, cx))
            hx2, cx2 = self.decoder_cell2(self.dropout_LSTM(hx), (hx2, cx2))
            hx3, cx3 = self.decoder_cell3(self.dropout_LSTM(hx2), (hx3, cx3))
            hx4, cx4 = self.decoder_cell4(self.dropout_LSTM(hx3), (hx4, cx4))
            hx5, cx5 = self.decoder_cell5(self.dropout_LSTM(hx4), (hx5, cx5))
            hx6, cx6 = self.decoder_cell6(self.dropout_LSTM(hx5), (hx6, cx6))
            hx7, cx7 = self.decoder_cell7(self.dropout_LSTM(hx6), (hx7, cx7))
            hx8, cx8 = self.decoder_cell8(self.dropout_LSTM(hx7), (hx8, cx8))

            att_weight, query_gate_p = self.cross_attention(
                ht=hx8,
                hs=enc_out,
                sn_mask=sn_mask,
                cur_word_index=output[-1],
                group_id=group_id,
            )

            if query_gate_p is not None:
                query_gate_weights.append(query_gate_p.detach().cpu())

            context = torch.matmul(att_weight, enc_out)
            hc = torch.cat([context.squeeze(1), hx8], dim=1)

            ########### decoder routing in scanpath generation ################
            if self.decoder_routing and group_id is not None and self.more in {"more_hard", "more_hard_shared"}:
                gid = group_id.view(-1).long()

                out0 = self.decoder_dense_1(hc)
                out1 = self.decoder_dense_2(hc)

                if self.all_groups_routing == True:
                    out2 = self.decoder_dense_3(hc)

                    m0 = (gid == 0).float().unsqueeze(1)
                    m1 = (gid == 1).float().unsqueeze(1)
                    m2 = (gid == 2).float().unsqueeze(1)

                    out = out0 * m0 + out1 * m1 + out2 * m2
                else:
                    gid01 = (gid == 1).float().unsqueeze(1)
                    out = out0 * (1.0 - gid01) + out1 * gid01

                if self.more == "more_hard_shared":
                    out_shared = self.decoder_dense(hc)
                    result = out + out_shared
                else:
                    result = out

            elif self.decoder_routing and self.more in {"more_soft", "more_soft_shared"}:
                h = hc
                L = len(self.dec0)

                if group_id is None:
                    raise ValueError("group_id must be provided for soft decoder routing with reader-group embeddings.")

                gid = group_id.view(-1).long()
                reader_vec = self.reader_group_embedding(gid)

                decoder_gate_weights_this_timestep = []

                for li in range(L):
                    gate_input = torch.cat([h, reader_vec], dim=-1)

                    if li == 0:
                        gate_logits = self.gate0(gate_input)
                    elif li == 1:
                        gate_logits = self.gate512(gate_input)
                    else:
                        gate_logits = self.gate256(gate_input)

                    p = torch.softmax(gate_logits, dim=-1)
                    decoder_gate_weights_this_timestep.append(p.detach().cpu())

                    if self.all_groups_routing == True:
                        p0, p1, p2 = p[:, 0:1], p[:, 1:2], p[:, 2:3]
                        h0 = self.dec0[li](h)
                        h1 = self.dec1[li](h)
                        h2 = self.dec2[li](h)
                        h_mix = p0 * h0 + p1 * h1 + p2 * h2
                    else:
                        p0, p1 = p[:, 0:1], p[:, 1:2]
                        h0 = self.dec0[li](h)
                        h1 = self.dec1[li](h)
                        h_mix = p0 * h0 + p1 * h1

                    if self.more == "more_soft_shared":
                        h_mix = h_mix + self.decS[li](h)

                    if li < L - 1:
                        h = self.dropout_dense(F.relu(h_mix))
                    else:
                        h = h_mix

                decoder_gate_weights.append(torch.stack(decoder_gate_weights_this_timestep, dim=1))
                result = h

            else:
                result = self.decoder_dense(hc)

            result = self.softmax(result)
            density_prediction.append(result)

            pred_indx = torch.multinomial(result, 1)
            pred_class = [le.classes_[pred_indx[i]] for i in torch.arange(result.shape[0])]
            pred_class = torch.from_numpy(np.array(pred_class)).to(sn_emd.device)

            pred_pos = output[-1] + pred_class

            input_ids = []

            for i in range(pred_pos.shape[0]):
                if pred_pos[i] > sn_len[i]:
                    pred_pos[i] = sn_len[i] + 1
                elif pred_pos[i] < 1:
                    pred_pos[i] = 1

                if word_ids_sn is not None:
                    input_ids.append(sn_emd[i, word_ids_sn[i, :] == pred_pos[i]])
                else:
                    input_ids.append(sn_emd[i, pred_pos[i]])

            output.append(pred_pos)

            pred_counter += 1

            if word_ids_sn is not None:
                dec_emb_in = torch.empty(0, 768).to(sn_emd.device)
                for id in input_ids:
                    dec_emb_in = torch.cat(
                        [
                            dec_emb_in,
                            torch.sum(self.encoder.get_input_embeddings()(id), axis=0)[None, :],
                        ],
                        dim=0,
                    )
            else:
                input_ids = torch.stack(input_ids)
                dec_emb_in = self.encoder.get_input_embeddings()(input_ids)

            position_embeddings = self.position_embeddings(output[-1])
            dec_emb_in = dec_emb_in + position_embeddings
            dec_emb_in = self.LayerNorm(dec_emb_in)

            dec_in = torch.cat((dec_emb_in, torch.zeros(dec_emb_in.shape[0], 2).to(sn_emd.device)), dim=1)

        output = torch.stack(output, dim=0)

        if len(query_gate_weights) > 0:
            query_gate_weights = torch.stack(query_gate_weights, dim=1)
        else:
            query_gate_weights = None

        if len(decoder_gate_weights) > 0:
            decoder_gate_weights = torch.stack(decoder_gate_weights, dim=1)
        else:
            decoder_gate_weights = None

        return output.permute(1, 0), density_prediction, decoder_gate_weights, query_gate_weights


class EyettentionGroupEmbedding(MoRe):
    """Eyettention baseline conditioned on a learned reader-group embedding w/o moe layers."""

    def __init__(self, cf):
        baseline_cf = dict(cf)
        baseline_cf["more"] = None
        baseline_cf["decoder_routing"] = False
        baseline_cf["query_routing"] = False
        super().__init__(baseline_cf)

        self.more = None
        self.decoder_routing = False
        self.query_routing = False
        self.all_groups_routing = baseline_cf.get("group_split") in {"L1_dysl_L2", "L1_dysl_sev_dysl_nsev", "L1_L2h_L2l"}
        self.num_groups = 3 if self.all_groups_routing else 2
        self.reader_group_emb_dim = int(baseline_cf.get("reader_group_emb_dim", 32))
        self.reader_group_embedding = nn.Embedding(self.num_groups, self.reader_group_emb_dim)

        self.attn = nn.Linear(self.hidden_size + self.reader_group_emb_dim, self.hidden_size + 1)
        self.decoder_dense = nn.Sequential(
            self.dropout_dense,
            nn.Linear(self.hidden_size * 2 + 1 + self.reader_group_emb_dim, 512),
            nn.ReLU(),
            self.dropout_dense,
            nn.Linear(512, 256),
            nn.ReLU(),
            self.dropout_dense,
            nn.Linear(256, 256),
            nn.ReLU(),
            self.dropout_dense,
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, self.cf["max_sn_len"] * 2 - 3),
        )

    def _reader_group_vec(self, group_id):
        if group_id is None:
            raise ValueError("group_id must be provided for EyettentionGroupEmbedding.")
        return self.reader_group_embedding(group_id.view(-1).long())

    def cross_attention(self, ht, hs, sn_mask, cur_word_index, group_id=None):
        reader_vec = self._reader_group_vec(group_id)
        query_input = torch.cat([ht, reader_vec], dim=-1)
        attn_prod = torch.matmul(self.attn(query_input).unsqueeze(1), hs.permute(0, 2, 1))

        if self.atten_type == "global":
            attn_prod = attn_prod + (~sn_mask).unsqueeze(1) * -1e9
            att_weight = softmax(attn_prod, dim=2)

        else:
            aligned_position = cur_word_index

            left = torch.where(
                aligned_position - self.window_width >= 0,
                aligned_position - self.window_width,
                0,
            )
            right = torch.where(
                aligned_position + self.window_width <= self.cf["max_sn_len"] - 1,
                aligned_position + self.window_width,
                self.cf["max_sn_len"] - 1,
            )

            sen_seq = torch.arange(self.cf["max_sn_len"])[None, :].expand(
                sn_mask.shape[0],
                self.cf["max_sn_len"],
            ).to(sn_mask.device)

            outside_win_mask = (sen_seq < left.unsqueeze(1)) + (sen_seq > right.unsqueeze(1))
            attn_prod = attn_prod + (~sn_mask + outside_win_mask).unsqueeze(1) * -1e9
            att_weight = softmax(attn_prod, dim=2)

            if self.atten_type == "local-g":
                gauss = lambda s: torch.exp(
                    -torch.square(s - aligned_position.unsqueeze(1))
                    / (2 * torch.square(torch.tensor(self.window_width / 2)))
                )
                gauss_factor = gauss(sen_seq)
                att_weight = att_weight * gauss_factor.unsqueeze(1)

        return att_weight, None

    def decode(
        self,
        sp_emd,
        sn_mask,
        sp_pos,
        enc_out,
        sp_fix_dur,
        sp_landing_pos,
        word_ids_sp,
        group_id=None,
        return_decoder_gates=False,
        return_router_probs=False,
    ):
        reader_vec = self._reader_group_vec(group_id)

        hn = torch.zeros(8, sp_emd.shape[0], self.hidden_size).to(sp_emd.device)
        hc = torch.zeros(8, sp_emd.shape[0], self.hidden_size).to(sp_emd.device)

        hx, cx = hn[0, :, :], hc[0, :, :]
        hx2, cx2 = hn[1, :, :], hc[1, :, :]
        hx3, cx3 = hn[2, :, :], hc[2, :, :]
        hx4, cx4 = hn[3, :, :], hc[3, :, :]
        hx5, cx5 = hn[4, :, :], hc[4, :, :]
        hx6, cx6 = hn[5, :, :], hc[5, :, :]
        hx7, cx7 = hn[6, :, :], hc[6, :, :]
        hx8, cx8 = hn[7, :, :], hc[7, :, :]

        dec_emb_in = self.encoder.get_input_embeddings()(sp_emd[:, :-1])

        if word_ids_sp is not None:
            sp_merged_word_emd, sp_mask_word = self.pool_subword_to_word(
                dec_emb_in,
                word_ids_sp[:, :-1],
                target="sp",
                pool_method="sum",
            )
        else:
            sp_merged_word_emd, sp_mask_word = dec_emb_in, None

        position_embeddings = self.position_embeddings(sp_pos[:, :-1])
        dec_emb_in = sp_merged_word_emd + position_embeddings
        dec_emb_in = self.LayerNorm(dec_emb_in)
        dec_emb_in = dec_emb_in.permute(1, 0, 2)
        dec_emb_in = self.embedding_dropout(dec_emb_in)

        if sp_landing_pos is not None:
            dec_emb_in = torch.cat((dec_emb_in, sp_landing_pos.permute(1, 0)[:-1, :, None]), dim=2)

        if sp_fix_dur is not None:
            dec_emb_in = torch.cat((dec_emb_in, sp_fix_dur.permute(1, 0)[:-1, :, None]), dim=2)

        output = []
        for i in range(dec_emb_in.shape[0]):
            hx, cx = self.decoder_cell1(dec_emb_in[i], (hx, cx))
            hx2, cx2 = self.decoder_cell2(self.dropout_LSTM(hx), (hx2, cx2))
            hx3, cx3 = self.decoder_cell3(self.dropout_LSTM(hx2), (hx3, cx3))
            hx4, cx4 = self.decoder_cell4(self.dropout_LSTM(hx3), (hx4, cx4))
            hx5, cx5 = self.decoder_cell5(self.dropout_LSTM(hx4), (hx5, cx5))
            hx6, cx6 = self.decoder_cell6(self.dropout_LSTM(hx5), (hx6, cx6))
            hx7, cx7 = self.decoder_cell7(self.dropout_LSTM(hx6), (hx7, cx7))
            hx8, cx8 = self.decoder_cell8(self.dropout_LSTM(hx7), (hx8, cx8))

            att_weight, _ = self.cross_attention(
                ht=hx8,
                hs=enc_out,
                sn_mask=sn_mask,
                cur_word_index=sp_pos[:, i],
                group_id=group_id,
            )
            context = torch.matmul(att_weight, enc_out)
            hc_dense = torch.cat([context.squeeze(1), hx8, reader_vec], dim=1)
            output.append(self.decoder_dense(hc_dense))

        output = torch.stack(output, dim=0)
        output = output.permute(1, 0, 2)

        if return_router_probs:
            return output, {"query": None, "decoder": None}
        if return_decoder_gates:
            return output, None
        return output

    def scanpath_generation(
        self,
        sn_emd,
        sn_mask,
        word_ids_sn,
        sn_word_len,
        le,
        max_pred_len=60,
        group_id=None,
    ):
        reader_vec = self._reader_group_vec(group_id)
        enc_out, sn_mask_word = self.encode(sn_emd, sn_mask, word_ids_sn, sn_word_len)

        if sn_mask_word is None:
            sn_mask = torch.Tensor.bool(sn_mask)
        else:
            sn_mask = sn_mask_word

        sn_len = torch.sum(sn_mask, axis=1) - 2

        hn = torch.zeros(8, sn_emd.shape[0], self.hidden_size).to(sn_emd.device)
        hc = torch.zeros(8, sn_emd.shape[0], self.hidden_size).to(sn_emd.device)

        hx, cx = hn[0, :, :], hc[0, :, :]
        hx2, cx2 = hn[1, :, :], hc[1, :, :]
        hx3, cx3 = hn[2, :, :], hc[2, :, :]
        hx4, cx4 = hn[3, :, :], hc[3, :, :]
        hx5, cx5 = hn[4, :, :], hc[4, :, :]
        hx6, cx6 = hn[5, :, :], hc[5, :, :]
        hx7, cx7 = hn[6, :, :], hc[6, :, :]
        hx8, cx8 = hn[7, :, :], hc[7, :, :]

        dec_in_start = torch.full(
            (sn_mask.shape[0],),
            self.start_token_id,
            dtype=torch.long,
            device=sn_mask.device,
        )

        dec_emb_in = self.encoder.get_input_embeddings()(dec_in_start)
        start_pos = torch.zeros(sn_mask.shape[0]).to(sn_mask.device)
        position_embeddings = self.position_embeddings(start_pos.long())
        dec_emb_in = self.LayerNorm(dec_emb_in + position_embeddings)
        dec_in = torch.cat((dec_emb_in, torch.zeros(dec_emb_in.shape[0], 2).to(sn_emd.device)), dim=1)

        output = [start_pos.long()]
        density_prediction = []

        for p in range(max_pred_len - 1):
            hx, cx = self.decoder_cell1(dec_in, (hx, cx))
            hx2, cx2 = self.decoder_cell2(self.dropout_LSTM(hx), (hx2, cx2))
            hx3, cx3 = self.decoder_cell3(self.dropout_LSTM(hx2), (hx3, cx3))
            hx4, cx4 = self.decoder_cell4(self.dropout_LSTM(hx3), (hx4, cx4))
            hx5, cx5 = self.decoder_cell5(self.dropout_LSTM(hx4), (hx5, cx5))
            hx6, cx6 = self.decoder_cell6(self.dropout_LSTM(hx5), (hx6, cx6))
            hx7, cx7 = self.decoder_cell7(self.dropout_LSTM(hx6), (hx7, cx7))
            hx8, cx8 = self.decoder_cell8(self.dropout_LSTM(hx7), (hx8, cx8))

            att_weight, _ = self.cross_attention(
                ht=hx8,
                hs=enc_out,
                sn_mask=sn_mask,
                cur_word_index=output[-1],
                group_id=group_id,
            )

            context = torch.matmul(att_weight, enc_out)
            hc_dense = torch.cat([context.squeeze(1), hx8, reader_vec], dim=1)
            result = self.softmax(self.decoder_dense(hc_dense))
            density_prediction.append(result)

            pred_indx = torch.multinomial(result, 1)
            pred_class = [le.classes_[pred_indx[i]] for i in torch.arange(result.shape[0])]
            pred_class = torch.from_numpy(np.array(pred_class)).to(sn_emd.device)
            pred_pos = output[-1] + pred_class

            input_ids = []
            for i in range(pred_pos.shape[0]):
                if pred_pos[i] > sn_len[i]:
                    pred_pos[i] = sn_len[i] + 1
                elif pred_pos[i] < 1:
                    pred_pos[i] = 1

                if word_ids_sn is not None:
                    input_ids.append(sn_emd[i, word_ids_sn[i, :] == pred_pos[i]])
                else:
                    input_ids.append(sn_emd[i, pred_pos[i]])

            output.append(pred_pos)

            if word_ids_sn is not None:
                dec_emb_in = torch.empty(0, 768).to(sn_emd.device)
                for input_id in input_ids:
                    dec_emb_in = torch.cat(
                        [
                            dec_emb_in,
                            torch.sum(self.encoder.get_input_embeddings()(input_id), axis=0)[None, :],
                        ],
                        dim=0,
                    )
            else:
                input_ids = torch.stack(input_ids)
                dec_emb_in = self.encoder.get_input_embeddings()(input_ids)

            position_embeddings = self.position_embeddings(output[-1])
            dec_emb_in = self.LayerNorm(dec_emb_in + position_embeddings)
            dec_in = torch.cat((dec_emb_in, torch.zeros(dec_emb_in.shape[0], 2).to(sn_emd.device)), dim=1)

        output = torch.stack(output, dim=0)
        return output.permute(1, 0), density_prediction, None, None




