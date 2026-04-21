import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.nn.functional as F
import numpy as np
from torch.nn.functional import cross_entropy,softmax
from transformers import AutoConfig, AutoModel

class Eyettention(nn.Module):
    def __init__(self, cf):
        #inherit from nn
        super().__init__()

        #define the attributes for the model
        self.cf = cf
        self.window_width = cf["window"] #D
        self.atten_type = cf["atten_type"]
        self.hidden_size = 128
        self.more = cf["more"] # can be:
                                    # more_hard - hard routing, 1 expert per group
                                    # more_soft - soft routing, 1 expert per token
                                    # more_hard_shared = hard routed, 1 expert per group, 1 shared expert
                                    #  more_soft_shared = soft routed, 1 expert per token, 1 shared expert





        # if self.more!=None:
        self.window_width_group0=cf["window_width_group0"]
        self.window_width_group1 = cf["window_width_group1"]
        self.decoder_routing = cf["decoder_routing"]
        self.query_routing = cf['query_routing']
        # for 3 groups routing

        if cf["group_split"] in {"L1_dysl_L2", "L1,L2h,L2l"}  and self.more!=None:
            self.all_groups_routing = True
        else:
            self.all_groups_routing = False



        # --- Group-conditioned gate bias (learned) for soft and soft shared routing ---
        # number of routed groups == number of gate outputs (2 or 3)
        self.num_groups = 3 if self.all_groups_routing else 2
        self.num_gate_out = self.num_groups

        # bias for the routing in the decoder
        self.gate_bias0 = nn.Embedding(self.num_groups, self.num_gate_out)
        self.gate_bias512 = nn.Embedding(self.num_groups, self.num_gate_out)
        self.gate_bias256 = nn.Embedding(self.num_groups, self.num_gate_out)

        #bias for the routing of the query gate
        self.query_gate_bias = nn.Embedding(self.num_groups, self.num_gate_out)

        # all the weights are 0 at the beginning
        nn.init.zeros_(self.gate_bias0.weight)
        nn.init.zeros_(self.gate_bias512.weight)
        nn.init.zeros_(self.gate_bias256.weight)
        nn.init.zeros_(self.query_gate_bias.weight)

        #Word-Sequence Encoder
        #load config for the pretrained encoder
        encoder_config = AutoConfig.from_pretrained(self.cf["model_pretrained"])
        encoder_config.output_hidden_states=True


        #determine the CLS token id (101 used in the original model does not correspond to the one in DanskBert)
        # self.start_token_id = (
        #     getattr(encoder_config, "cls_token_id", None)
        #     if getattr(encoder_config, "cls_token_id", None) is not None
        #     else getattr(encoder_config, "bos_token_id")
        # )
        cfg = encoder_config  # or self.encoder.config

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

        #load the pretrained encoder model
        self.encoder = AutoModel.from_pretrained(self.cf["model_pretrained"], config = encoder_config)
        # set the model to eval mode (dropout turned off)
        self.encoder.eval()
        #freeze the parameters in encoder model
        for param in self.encoder.parameters():
            param.requires_grad = False

        self.embedding_dropout = nn.Dropout(0.4)
        self.encoder_lstm = nn.LSTM(input_size = 768, #encoder embedding size
                                    hidden_size = int(self.hidden_size/2), #outputs are concatenated from forward and backward directions -> to achieve 128 hidden size
                                    num_layers = 8,
                                    batch_first=True, # the output is in form (batch, seq_len, feature)
                                    bidirectional=True,
                                    dropout=0.2)

        #Fixation-Sequence Encoder
        self.position_embeddings = nn.Embedding(encoder_config.max_position_embeddings, encoder_config.hidden_size)
        self.LayerNorm = nn.LayerNorm(encoder_config.hidden_size, eps=encoder_config.layer_norm_eps) #eps is a small constant to avoid division by 0

        #The scanpath is generated in an autoregressive manner, the output of the previous timestep is fed to the input of the next time step.
        #So we use decoder cells and loop over all timesteps.
        #initialize eight decoder cells
        self.decoder_cell1 = nn.LSTMCell(768+2, self.hidden_size) #first layer input size = #encoder embedding size + two fixation attributes:landing position and fixation duration
        self.decoder_cell2 = nn.LSTMCell(self.hidden_size, self.hidden_size)
        self.decoder_cell3 = nn.LSTMCell(self.hidden_size, self.hidden_size)
        self.decoder_cell4 = nn.LSTMCell(self.hidden_size, self.hidden_size)
        self.decoder_cell5 = nn.LSTMCell(self.hidden_size, self.hidden_size)
        self.decoder_cell6 = nn.LSTMCell(self.hidden_size, self.hidden_size)
        self.decoder_cell7 = nn.LSTMCell(self.hidden_size, self.hidden_size)
        self.decoder_cell8 = nn.LSTMCell(self.hidden_size, self.hidden_size)
        self.dropout_LSTM = nn.Dropout(0.2)

        #Cross-Attention
        # a projection layer that maps the fixation-encoder hidden state into the same dimensional space as the word-sequence encoder vectors
        # the weights are applied to the fixation embedding vector and conceptually this matrix aligns different dimensions of the word vector with the fixation embedding vector (puts the querry and the key into a comparable space)
        # W_a in the paper

        # if the mixture of readers is not applied (baseline eyettention)
        #################DEFINE THE EXPERTS FOR QUERY ROUTING######################
        # if the mixture of readers is applied

        # if self.more is not None and self.query_routing==True:
        if self.more is not None and self.query_routing==True:
            self.attn_experts = nn.ModuleList([nn.Linear(self.hidden_size, self.hidden_size + 1), # used for group 0
                                               nn.Linear(self.hidden_size, self.hidden_size + 1), # used for group 1
                                               nn.Linear(self.hidden_size, self.hidden_size + 1), # in case the shared expert is used this MLP is called
                                               nn.Linear(self.hidden_size, self.hidden_size + 1), # in case the model processes the data from all the speakers
                                                                                                # for copco the groups are dyslexic L1, non-dyslexic L1, non-dyslexic L2
                                           ])

        if self.more == "more_soft" and self.query_routing==True:
            self.gated_unit = nn.Sequential(nn.Linear(self.hidden_size, self.hidden_size),
                                            nn.ReLU(),
                                            nn.Linear(self.hidden_size, 2))
            if self.all_groups_routing == True:
                self.gated_unit = nn.Sequential(nn.Linear(self.hidden_size, self.hidden_size),
                                                nn.ReLU(),
                                                nn.Linear(self.hidden_size, 3))


        if self.more == "more_soft_shared" and self.query_routing==True:
            self.gated_unit = nn.Sequential(nn.Linear(self.hidden_size, self.hidden_size),
                                            nn.ReLU(),
                                            nn.Linear(self.hidden_size, 2))
            if self.all_groups_routing == True:
                self.gated_unit = nn.Sequential(nn.Linear(self.hidden_size, self.hidden_size),
                                                nn.ReLU(),
                                                nn.Linear(self.hidden_size, 3))

        #######################################

        if self.more is None or self.more == "more_hard_shared" or self.more == "more_soft_shared" or self.more == "more_hard" or self.more=="more_soft":
            self.attn = nn.Linear(self.hidden_size, self.hidden_size + 1)  # +1 account for the word length feature


        #Decoder
        #initialize five dense layers
        self.dropout_dense = nn.Dropout(0.2)

        # if self.more == "more_hard_shared" or self.more is None:
        self.decoder_dense = nn.Sequential(
                             self.dropout_dense,
                             nn.Linear(self.hidden_size*2+1, 512),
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
                             nn.Linear(256, self.cf["max_sn_len"]*2-3), #number of output classes
        )


        if self.more in {"more_hard_shared", "more_hard"}:
            # for more routing
            #for one group id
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
                nn.Linear(256, self.cf["max_sn_len"] * 2 - 3),  # number of output classes
            )

            # for another group id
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
                nn.Linear(256, self.cf["max_sn_len"] * 2 - 3),  # number of output classes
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
                )  # number of output classes

        elif self.more in {"more_soft_shared", "more_soft"}:
            #hidden representation
            H0 = self.hidden_size * 2 + 1
            out_dim = self.cf["max_sn_len"] * 2 - 3
            dims = [H0, 512, 256, 256, 256, out_dim] # dimensions of the decoder units
            L = len(dims) - 1

            # experts
            self.dec0 = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(L)])
            self.dec1 = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(L)])
            self.decS = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(L)])  # only used for soft_shared

            if self.all_groups_routing == True:
                self.dec2 = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(L)])  # only used if 3 froups are routed

            ## todo: change the output dimension to the number of groups (to be able to route 4 group, etc.)
            # 3 gates matching layer input dims
            self.gate0 = nn.Sequential(nn.Linear(H0, 512), nn.ReLU(), nn.Linear(512, 2))
            self.gate512 = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 2))
            self.gate256 = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 2))

            if self.all_groups_routing == True:
                self.gate0 = nn.Sequential(nn.Linear(H0, 512), nn.ReLU(), nn.Linear(512, 3))
                self.gate512 = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 3))
                self.gate256 = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 3))

        # self.decoder_gated_unit = nn.Sequential(nn.Linear(self.hidden_size * 2 + 1, 512),
        #                                         nn.ReLU(),
        #                                         nn.Linear(512, 2))

        # self.gated_unit = nn.Sequential(nn.Linear(self.hidden_size, 128),
        #                                         nn.ReLU(),
        #                                         nn.Linear(128, 2))

        #for scanpath generation
        self.softmax = nn.Softmax(dim=1)  #apply softmax across the first dimension

    def pool_subword_to_word(self, subword_emb, word_ids_sn, target, pool_method='sum'):
        # batching computing
        # Pool word encoder token (subword) to word level
        # if pooling the word embedding from the subtokens
        if target == 'sn':
            max_len = self.cf["max_sn_len"] #CLS and SEP included
        # pooling the scanpath sequence??
        elif target == 'sp':
            max_len = self.cf["max_sp_len"] - 1 #do not account the 'SEP' token

        # create an empty tensor for a word  # subword_emb.device - move the tensor to the same device as the subword embedding
        merged_word_emb = torch.empty(subword_emb.shape[0], 0, 768).to(subword_emb.device) # subword_emb.shape[0] - batch size, 0 - sequence length, 768 - embedding dimesion

        #iterate over the word positions
        for word_idx in range(max_len): #maximum number of words in the sentence (not tokenised)
            # (word_ids_sn == word_idx) - mark the subtoken positions that belong to the word
            word_mask = (word_ids_sn == word_idx).unsqueeze(2).repeat(1, 1, 768)
            #pooling method -> sum
            if pool_method=='sum': # subword_emb * word_mask - zero out the token vectors that do not belong to the current word
                # sum the vectors over all the token positions for this word
                pooled_word_emb = torch.sum(subword_emb * word_mask, 1).unsqueeze(1) #[batch, 1, 768]
            elif pool_method=='mean':
                pooled_word_emb = torch.mean(subword_emb * word_mask, 1).unsqueeze(1) #[batch, 1, 768]
            # because difference sentences are of different length, all of them are padded to the max length, so some word embeddings are padding
            merged_word_emb = torch.cat([merged_word_emb, pooled_word_emb], dim=1)
        # create the word vectors sequence, mark which position is real and which is not
        mask_word = torch.sum(merged_word_emb, 2).bool()
        return merged_word_emb, mask_word


    def encode(self, sn_emd, sn_mask, word_ids_sn, sn_word_len):
        #Word-Sequence Encoder

        # feed the token ids to the model, attention mask informs the model which tokens are padding
        outputs = self.encoder(input_ids=sn_emd, attention_mask=sn_mask)

        # extract the contextualised token level embeddings from the encoder
        hidden_rep_orig= outputs[0]
        # CLS token embedding (is not given by hugging face for every encoder)
        pooled_rep = outputs[1]

        if word_ids_sn != None:
            # Pool bert subword to word level for english corpus
            merged_word_emb, sn_mask_word = self.pool_subword_to_word(hidden_rep_orig,
                                                                        word_ids_sn,
                                                                        target='sn',
                                                                        pool_method='sum')
        else:#no pooling for Chinese corpus
            merged_word_emb, sn_mask_word = hidden_rep_orig, None

        # apply dropout to the embeddings (zero out some parts of the embedding)
        hidden_rep = self.embedding_dropout(merged_word_emb)

        # x - one output per time step(per word)
        # hn - the last hidden state for each layer (out of 8 of them) - forward direction
        # hc - the last hidden state for each layer (out of 8 of them)  - backward direction
        x, (hn, hc) = self.encoder_lstm(hidden_rep, None)

        #concatenate with the word length feature
        x = torch.cat((x, sn_word_len[:, :, None]), dim=2)
        return x, sn_mask_word


    def cross_attention(self, ht, hs, sn_mask, cur_word_index, group_id =None):
        # General Attention:
        # score(ht,hs) = (ht^T)(Wa)hs
        # hs is the output from word-Sequence Encoder
        # ht is the previous hidden state from Fixation-Sequence Encoder
        # self.attn(o): [batch, step, units]

        #######QUERY ROUTING###########
        ## hard routing
        # if the readers are split into 2 groups and the group label is given-> compute the more_models separately for each group via hard routing
        if self.more is not None and self.all_groups_routing== False and self.query_routing==True:
            if group_id!=None and self.more=='more_hard' :

                q0 = self.attn_experts[0](ht.unsqueeze(1))
                q1 = self.attn_experts[1](ht.unsqueeze(1))
                g = group_id.view(-1, 1, 1).float()
                q = q0 * (1 - g) + q1 * g
                attn_prod = torch.matmul(q, hs.permute(0, 2, 1))

            elif group_id !=None and self.more == 'more_hard_shared':

                q0 = self.attn_experts[0](ht.unsqueeze(1))*0.5
                q1 = self.attn_experts[1](ht.unsqueeze(1))*0.5
                q_shared = self.attn_experts[2](ht.unsqueeze(1))*0.5

                g = group_id.view(-1, 1, 1).float()
                q = q0 * (1 - g) + q1 * g + q_shared

                attn_prod = torch.matmul(q, hs.permute(0, 2, 1))

            # soft routing
            elif group_id != None and self.more == 'more_soft'  :  # learned routing (no label needed)

                # expert projections
                q0 = self.attn_experts[0](ht.unsqueeze(1))  # [B, 1, D]
                q1 = self.attn_experts[1](ht.unsqueeze(1))  # [B, 1, D]

                # gate decides mixture weights
                gate_logits = self.gated_unit(ht)  # [B, 2]
                gate_logits = gate_logits + self.query_gate_bias(group_id.long())  # [B, 2]

                p = torch.softmax(gate_logits, dim=-1)  # [B, 2]
                p0 = p[:, 0].view(-1, 1, 1)  # [B, 1, 1]
                p1 = p[:, 1].view(-1, 1, 1)  # [B, 1, 1]

                # soft mixture of experts
                q = p0 * q0 + p1 * q1  # [B, 1, D]

                attn_prod = torch.matmul(q, hs.permute(0, 2, 1))  # [B, 1, T]

            elif group_id != None and self.more == 'more_soft_shared':

                # routed experts
                q0 = self.attn_experts[0](ht.unsqueeze(1))  # [B, 1, D]
                q1 = self.attn_experts[1](ht.unsqueeze(1))  # [B, 1, D]

                # gate -> mixture weights (differentiable)
                gate_logits = self.gated_unit(ht)  # [B, 2]
                gate_logits = gate_logits + self.query_gate_bias(group_id.long())  # [B, 2]
                p = torch.softmax(gate_logits, dim=-1)  # [B, 2]
                p0 = p[:, 0].view(-1, 1, 1)  # [B, 1, 1]
                p1 = p[:, 1].view(-1, 1, 1)  # [B, 1, 1]

                # soft mixture of routed experts
                q_routed = p0 * q0 + p1 * q1  # [B, 1, D]

                # shared expert (always on) — the 3rd expert in the list
                q_shared = self.attn_experts[2](ht.unsqueeze(1))  # [B, 1, D]

                # combine (optionally scale q_routed with alpha if shared dominates)
                q = q_shared + q_routed  # [B, 1, D]

                attn_prod = torch.matmul(q, hs.permute(0, 2, 1))  # [B, 1, T]

        #### Query routing for 3 groups#######
        elif self.more is not None and self.all_groups_routing == True and self.query_routing==True:
            # group_id expected in {0,1,2}
            if group_id != None and self.more == 'more_hard':

                q0 = self.attn_experts[0](ht.unsqueeze(1))  # group 0
                q1 = self.attn_experts[1](ht.unsqueeze(1))  # group 1
                q2 = self.attn_experts[3](ht.unsqueeze(1))  # group 2 (3rd routed expert, expert 4 from the module list)

                gid = group_id.view(-1).long()
                m0 = (gid == 0).float().view(-1, 1, 1)
                m1 = (gid == 1).float().view(-1, 1, 1)
                m2 = (gid == 2).float().view(-1, 1, 1)

                q = q0 * m0 + q1 * m1 + q2 * m2
                attn_prod = torch.matmul(q, hs.permute(0, 2, 1))

            elif group_id != None and self.more == 'more_hard_shared':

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

            elif group_id != None and self.more == 'more_soft':

                q0 = self.attn_experts[0](ht.unsqueeze(1))
                q1 = self.attn_experts[1](ht.unsqueeze(1))
                q2 = self.attn_experts[3](ht.unsqueeze(1))

                gate_logits = self.gated_unit(ht)  # [B, 3]
                gate_logits = gate_logits + self.query_gate_bias(group_id.long())  # [B, 3]
                p = torch.softmax(gate_logits, dim=-1)  # [B, 3]
                p0 = p[:, 0].view(-1, 1, 1)
                p1 = p[:, 1].view(-1, 1, 1)
                p2 = p[:, 2].view(-1, 1, 1)

                q = p0 * q0 + p1 * q1 + p2 * q2
                attn_prod = torch.matmul(q, hs.permute(0, 2, 1))

            elif group_id != None and self.more == 'more_soft_shared':

                q0 = self.attn_experts[0](ht.unsqueeze(1))
                q1 = self.attn_experts[1](ht.unsqueeze(1))
                q2 = self.attn_experts[3](ht.unsqueeze(1))

                gate_logits = self.gated_unit(ht)  # [B, 3]
                gate_logits = gate_logits + self.query_gate_bias(group_id.long())  # [B, 3]
                p = torch.softmax(gate_logits, dim=-1)  # [B, 3]
                p0 = p[:, 0].view(-1, 1, 1)
                p1 = p[:, 1].view(-1, 1, 1)
                p2 = p[:, 2].view(-1, 1, 1)

                q_routed = p0 * q0 + p1 * q1 + p2 * q2
                q_shared = self.attn_experts[2](ht.unsqueeze(1))

                q = q_shared + q_routed
                attn_prod = torch.matmul(q, hs.permute(0, 2, 1))
        ####################################################################################################

        # if the group_id is not given then compute the more_models using the same matrix for all the groups
        # baseline Eyettention or decoder only routing Eyettention
        else:
            # print ('group_id is None')
            # print ('Baseline Eyettention') # for debugging purposes
            attn_prod = torch.matmul(self.attn(ht.unsqueeze(1)), hs.permute(0,2,1)) # [batch, 1, step]




        #ATTENTION##########
        if self.atten_type == 'global':#global attention
            attn_prod += (~sn_mask).unsqueeze(1) * -1e9  # set all the padding positions to very negative numbers
            att_weight = softmax(attn_prod, dim=2)             # [batch, 1, step] #compute attention weights

        else:#local attention
            # current fixated word index
            if group_id is not None and self.more is not None and self.window_width_group0 is not None and self.window_width_group1 is not None:

                aligned_position = cur_word_index
                ############## WINDOWS TUNING ######################################
                # initialise the default window for everyone
                ww = torch.full_like(aligned_position, int(self.window_width), dtype=torch.long)

                if (group_id is not None) and (self.more is not None):
                    gid = group_id.long()  # [B]
                    ww0 = torch.full_like(ww, int(self.window_width_group0))
                    ww1 = torch.full_like(ww, int(self.window_width_group1))
                    ww = torch.where(gid == 0, ww0, ww1)  # [B]

                    # Get window borders
                    # Get window borders (per sample)
                    left = torch.where(
                        aligned_position - ww >= 0,
                        aligned_position - ww,
                        torch.zeros_like(aligned_position)
                    )

                    right = torch.where(
                        aligned_position + ww <= self.cf["max_sn_len"] - 1,
                        aligned_position + ww,
                        torch.full_like(aligned_position, self.cf["max_sn_len"] - 1)
                    )

                    # create a sequence of word positions
                    sen_seq = torch.arange(self.cf["max_sn_len"])[None, :].expand(
                        sn_mask.shape[0], self.cf["max_sn_len"]
                    ).to(sn_mask.device)

                    # mask out the words outside the window
                    outside_win_mask = (sen_seq < left.unsqueeze(1)) + (sen_seq > right.unsqueeze(1))

                    attn_prod += (~sn_mask + outside_win_mask).unsqueeze(1) * -1e9
                    att_weight = softmax(attn_prod, dim=2)  # [B, 1, T]

                    if self.atten_type == 'local-g':  # local attention with Gaussian Kernel
                        # per-sample sigma based on ww
                        sigma2 = torch.square((ww.float() / 2.0).unsqueeze(1)).clamp_min(1e-6)  # [B,1]
                        gauss_factor = torch.exp(
                            -torch.square(sen_seq.float() - aligned_position.unsqueeze(1).float()) / (2.0 * sigma2)
                        )  # [B, T]
                        att_weight = att_weight * gauss_factor.unsqueeze(1)

            #################################################################################################################

            else:
                aligned_position = cur_word_index
                # Get window borders
                left = torch.where(aligned_position - self.window_width >= 0, aligned_position - self.window_width, 0)
                right = torch.where(aligned_position + self.window_width <= self.cf["max_sn_len"]-1, aligned_position + self.window_width, self.cf["max_sn_len"]-1)

                #exclude padding tokens
                #only consider words in the window
                # create a sequence of word positions
                sen_seq = torch.arange(self.cf["max_sn_len"])[None,:].expand(sn_mask.shape[0],self.cf["max_sn_len"]).to(sn_mask.device)
                # mask out the words outside the window
                outside_win_mask = (sen_seq < left.unsqueeze(1)) +  (sen_seq > right.unsqueeze(1))
                attn_prod += (~sn_mask + outside_win_mask).unsqueeze(1) * -1e9 # set them to very negative values
                # compute attention weights
                att_weight = softmax(attn_prod, dim=2)             # [batch, 1, step]

                if self.atten_type == 'local-g': # local attention with Gaussian Kernel
                    gauss = lambda s: torch.exp(-torch.square(s - aligned_position.unsqueeze(1)) / (2 * torch.square(torch.tensor(self.window_width / 2))))
                    gauss_factor = gauss(sen_seq)
                    att_weight = att_weight * gauss_factor.unsqueeze(1)

        return att_weight

    def decode(self, sp_emd, sn_mask, sp_pos, enc_out, sp_fix_dur, sp_landing_pos, word_ids_sp, group_id=None):
        # Fixation-Sequence Encoder + Decoder
        # Initialize hidden state and cell state with zeros,
        hn = torch.zeros(8, sp_emd.shape[0], self.hidden_size).to(sp_emd.device)
        hc = torch.zeros(8, sp_emd.shape[0], self.hidden_size).to(sp_emd.device)
        hx, cx = hn[0,:,:], hc[0,:,:]
        hx2, cx2 = hn[1,:,:], hc[1,:,:]
        hx3, cx3 = hn[2,:,:], hc[2,:,:]
        hx4, cx4 = hn[3,:,:], hc[3,:,:]
        hx5, cx5 = hn[4,:,:], hc[4,:,:]
        hx6, cx6 = hn[5,:,:], hc[5,:,:]
        hx7, cx7 = hn[6,:,:], hc[6,:,:]
        hx8, cx8 = hn[7,:,:], hc[7,:,:]

        dec_emb_in = self.encoder.get_input_embeddings()(sp_emd[:, :-1])
        if word_ids_sp is not None:
            # Pool bert subword to word level for English corpus
            sp_merged_word_emd, sp_mask_word = self.pool_subword_to_word(dec_emb_in,
                                                                            word_ids_sp[:,:-1],
                                                                            target='sp',
                                                                            pool_method='sum')
        else:#no pooling for Chinese corpus
            sp_merged_word_emd, sp_mask_word = dec_emb_in, None

        #add positional embeddings
        position_embeddings = self.position_embeddings(sp_pos[:, :-1])
        dec_emb_in = sp_merged_word_emd+position_embeddings
        dec_emb_in = self.LayerNorm(dec_emb_in)
        dec_emb_in = dec_emb_in.permute(1,0,2)      # [step, n, emb_dim]
        dec_emb_in = self.embedding_dropout(dec_emb_in)

        #concatenate two additional gaze features
        if sp_landing_pos is not None:
            dec_emb_in = torch.cat((dec_emb_in, sp_landing_pos.permute(1,0)[:-1, :, None]), dim=2)

        if sp_fix_dur is not None:
            dec_emb_in = torch.cat((dec_emb_in, sp_fix_dur.permute(1,0)[:-1, :, None]), dim=2)

        #Predict output for each time step in turn
        output = []
        #save attention scores for visualization
        atten_weights_batch = torch.empty(sp_emd.shape[0], 0, self.cf["max_sn_len"]).to(sp_emd.device)
        for i in range(dec_emb_in.shape[0]):
            hx, cx = self.decoder_cell1(dec_emb_in[i], (hx, cx))     # [batch, units]
            hx2, cx2 = self.decoder_cell2(self.dropout_LSTM(hx), (hx2, cx2))
            hx3, cx3 = self.decoder_cell3(self.dropout_LSTM(hx2), (hx3, cx3))
            hx4, cx4 = self.decoder_cell4(self.dropout_LSTM(hx3), (hx4, cx4))
            hx5, cx5 = self.decoder_cell5(self.dropout_LSTM(hx4), (hx5, cx5))
            hx6, cx6 = self.decoder_cell6(self.dropout_LSTM(hx5), (hx6, cx6))
            hx7, cx7 = self.decoder_cell7(self.dropout_LSTM(hx6), (hx7, cx7))
            hx8, cx8 = self.decoder_cell8(self.dropout_LSTM(hx7), (hx8, cx8))

            att_weight = self.cross_attention(ht=hx8,
                                                hs=enc_out,
                                                sn_mask=sn_mask,
                                                cur_word_index=sp_pos[:, i], group_id=group_id)
            atten_weights_batch = torch.cat([atten_weights_batch, att_weight], dim=1)

            context = torch.matmul(att_weight, enc_out)    # [batch, 1, units]

            #Decoder
            hc = torch.cat([context.squeeze(1),hx8],dim=1)      # [batch, units *2]

################## DECODER ROUTING##########################################################

            if self.decoder_routing == True and group_id is not None and self.more in {"more_hard", "more_hard_shared"}:

                gid = group_id.view(-1).long()  # [B]

                out0 = self.decoder_dense_1(hc)  # [B, C]
                out1 = self.decoder_dense_2(hc)  # [B, C]

                if self.all_groups_routing == True:
                    out2 = self.decoder_dense_3(hc)  # [B, C]

                    m0 = (gid == 0).float().unsqueeze(1)  # [B,1]
                    m1 = (gid == 1).float().unsqueeze(1)  # [B,1]
                    m2 = (gid == 2).float().unsqueeze(1)  # [B,1]

                    out = out0 * m0 + out1 * m1 + out2 * m2
                else:
                    gid01 = (gid == 1).float().unsqueeze(1)  # [B,1]
                    out = out0 * (1.0 - gid01) + out1 * gid01

                if self.more == "more_hard_shared":
                    out_shared = self.decoder_dense(hc)
                    result = out + out_shared
                else:
                    result = out


            elif self.decoder_routing == True and self.more in {"more_soft", "more_soft_shared"}:

                h = hc
                L = len(self.dec0)
                if group_id is not None:
                    gid = group_id.view(-1).long()  # [B]
                else:
                    print('Group id for decoder routing is not provided')

                for li in range(L):

                    if li == 0:
                        gate_logits = self.gate0(h)  # [B,2] or [B,3]
                        if gid is not None:
                            gate_logits = gate_logits + self.gate_bias0(gid)

                    elif li == 1:
                        gate_logits = self.gate512(h)  # [B,2] or [B,3]
                        if gid is not None:
                            gate_logits = gate_logits + self.gate_bias512(gid)

                    else:
                        gate_logits = self.gate256(h)  # [B,2] or [B,3]
                        if gid is not None:
                            gate_logits = gate_logits + self.gate_bias256(gid)
                    p = torch.softmax(gate_logits, dim=-1)  # [B,2] or [B,3]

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
                        h = h_mix  # final logits
                result = h

            else:
                result = self.decoder_dense(hc)                      # [batch, dec_o_dim]
            output.append(result)

        output = torch.stack(output,dim=0)                     # [step, batch, dec_o_dim]
        #output = F.softmax(output, dim=2) # cross entropy in pytorch includes softmax
        return output.permute(1,0,2), atten_weights_batch                           # [batch, step, dec_o_dim]

    ################## DECODER ROUTING##########################################################

    def forward(self, sn_emd, sn_mask, sp_emd, sp_pos, word_ids_sn, word_ids_sp, sp_fix_dur, sp_landing_pos, sn_word_len, group_id=None):
        x, sn_mask_word = self.encode(sn_emd, sn_mask, word_ids_sn, sn_word_len)  # [batch, step, units], [batch, units]

        if sn_mask_word is None:#for Chinese dataset without token pooling
            sn_mask = torch.Tensor.bool(sn_mask)
            pred, atten_weights = self.decode(sp_emd,
                                                sn_mask,
                                                sp_pos,
                                                x,
                                                sp_fix_dur,
                                                sp_landing_pos,
                                                word_ids_sp,group_id=group_id )    # [batch, step, dec_o_dim]

        else:#for English dataset with token pooling
            pred, atten_weights = self.decode(sp_emd,
                                                sn_mask_word,
                                                sp_pos,
                                                x,
                                                sp_fix_dur,
                                                sp_landing_pos,
                                                word_ids_sp, group_id=group_id)    # [batch, step, dec_o_dim]

        return pred, atten_weights


    def scanpath_generation(self, sn_emd,
                                    sn_mask,
                                    word_ids_sn,
                                    sn_word_len,
                                    le,
                                    max_pred_len=60, group_id=None):
        #compute the scan path generated from the model when the first CLS taken is given
        enc_out, sn_mask_word = self.encode(sn_emd, sn_mask, word_ids_sn, sn_word_len)
        if sn_mask_word is None:
            sn_mask = torch.Tensor.bool(sn_mask)
        else:
            sn_mask = sn_mask_word
        sn_len = torch.sum(sn_mask, axis=1)-2

        #decode
        # Initialize hidden state and cell state with zeros,
        hn = torch.zeros(8, sn_emd.shape[0], self.hidden_size).to(sn_emd.device)
        hc = torch.zeros(8, sn_emd.shape[0], self.hidden_size).to(sn_emd.device)
        hx, cx = hn[0,:,:], hc[0,:,:]
        hx2, cx2 = hn[1,:,:], hc[1,:,:]
        hx3, cx3 = hn[2,:,:], hc[2,:,:]
        hx4, cx4 = hn[3,:,:], hc[3,:,:]
        hx5, cx5 = hn[4,:,:], hc[4,:,:]
        hx6, cx6 = hn[5,:,:], hc[5,:,:]
        hx7, cx7 = hn[6,:,:], hc[6,:,:]
        hx8, cx8 = hn[7,:,:], hc[7,:,:]

        #use CLS token (101) as start token
        dec_in_start = torch.full(
            (sn_mask.shape[0],),
            self.start_token_id,
            dtype=torch.long,
            device=sn_mask.device,
        )
        dec_emb_in= self.encoder.get_input_embeddings()(dec_in_start) # [batch, emb_dim]
        #dec_in_start = sp_emd[:, 0]
        #dec_emb_in = self.encoder.embeddings.word_embeddings(dec_in_start) # [batch, emb_dim]

        #add positional embeddings
        start_pos = torch.zeros(sn_mask.shape[0]).to(sn_mask.device)
        position_embeddings = self.position_embeddings(start_pos.long())
        dec_emb_in = dec_emb_in+position_embeddings
        dec_emb_in = self.LayerNorm(dec_emb_in)

        #concatenate two additional gaze features, which are set to zeros for CLS token
        dec_in = torch.cat((dec_emb_in, torch.zeros(dec_emb_in.shape[0],2).to(sn_emd.device)), dim=1)

        #generate fixation one by one in an autoregressive way
        output = []
        density_prediction = []
        pred_counter = 0
        #output.append(sp_pos[:, pred_counter])
        output.append(start_pos.long())
        for p in range(max_pred_len-1):
            hx, cx = self.decoder_cell1(dec_in, (hx, cx))     # [batch, units]
            hx2, cx2 = self.decoder_cell2(self.dropout_LSTM(hx), (hx2, cx2))
            hx3, cx3 = self.decoder_cell3(self.dropout_LSTM(hx2), (hx3, cx3))
            hx4, cx4 = self.decoder_cell4(self.dropout_LSTM(hx3), (hx4, cx4))
            hx5, cx5 = self.decoder_cell5(self.dropout_LSTM(hx4), (hx5, cx5))
            hx6, cx6 = self.decoder_cell6(self.dropout_LSTM(hx5), (hx6, cx6))
            hx7, cx7 = self.decoder_cell7(self.dropout_LSTM(hx6), (hx7, cx7))
            hx8, cx8 = self.decoder_cell8(self.dropout_LSTM(hx7), (hx8, cx8))

            att_weight = self.cross_attention(ht=hx8,
                                                hs=enc_out,
                                                sn_mask=sn_mask,
                                                cur_word_index=output[-1], group_id=group_id)

            context = torch.matmul(att_weight, enc_out)    # [batch, 1, units]
            hc = torch.cat([context.squeeze(1),hx8],dim=1)      # [batch, units *2]




            ########### decoder routing in scapath generation################
            # if the more routing in the decoder is on
            if self.decoder_routing == True and group_id is not None and self.more in {"more_hard", "more_hard_shared"}:

                gid = group_id.view(-1).long()  # [B]

                out0 = self.decoder_dense_1(hc)  # [B, C]
                out1 = self.decoder_dense_2(hc)  # [B, C]

                if self.all_groups_routing == True:
                    out2 = self.decoder_dense_3(hc)  # [B, C]

                    m0 = (gid == 0).float().unsqueeze(1)  # [B,1]
                    m1 = (gid == 1).float().unsqueeze(1)  # [B,1]
                    m2 = (gid == 2).float().unsqueeze(1)  # [B,1]

                    out = out0 * m0 + out1 * m1 + out2 * m2
                else:
                    gid01 = (gid == 1).float().unsqueeze(1)  # [B,1]
                    out = out0 * (1.0 - gid01) + out1 * gid01

                if self.more == "more_hard_shared":
                    out_shared = self.decoder_dense(hc)
                    result = out + out_shared
                else:
                    result = out




            elif self.decoder_routing == True and self.more in {"more_soft", "more_soft_shared"}:
                h = hc
                L = len(self.dec0)
                gid = None
                if group_id is not None:
                    gid = group_id.view(-1).long()  # [B]

                for li in range(L):
                    if li == 0:
                        gate_logits = self.gate0(h)
                        if gid is not None:
                            gate_logits = gate_logits + self.gate_bias0(gid)

                    elif li == 1:
                        gate_logits = self.gate512(h)
                        if gid is not None:
                            gate_logits = gate_logits + self.gate_bias512(gid)
                    else:
                        gate_logits = self.gate256(h)
                        if gid is not None:
                            gate_logits = gate_logits + self.gate_bias256(gid)
                    p = torch.softmax(gate_logits, dim=-1)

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
                result = h
            ########### decoder routing################



            else:
                result = self.decoder_dense(hc) # [batch, dec_o_dim]

            result = self.softmax(result)                   # [batch, dec_o_dim]
            density_prediction.append(result)

            #we can either take argmax or sampling from the output distribution,
            #we do sampling in the paper
            #pred_indx = result.argmax(dim=1)
            #sampling next fixation location according to the distribution
            pred_indx = torch.multinomial(result, 1)
            pred_class = [le.classes_[pred_indx[i]] for i in torch.arange(result.shape[0])]
            pred_class = torch.from_numpy(np.array(pred_class)).to(sn_emd.device)
            #predict fixation word index = last fixation word index + predicted saccade range
            pred_pos = output[-1] + pred_class

            #larger than sentence max length -- set to sentence length+1, i.e. token <'SEP'>
            #prepare the input to the next timestep
            input_ids = []
            for i in range(pred_pos.shape[0]):
                if pred_pos[i] > sn_len[i]:
                    pred_pos[i] = sn_len[i]+1
                elif pred_pos[i] < 1:
                    pred_pos[i] = 1

                if word_ids_sn is not None:
                    input_ids.append(sn_emd[i, word_ids_sn[i,:] == pred_pos[i]])
                else:
                    input_ids.append(sn_emd[i, pred_pos[i]])
            output.append(pred_pos)

            #prepare next timestamp input token
            pred_counter += 1
            if word_ids_sn is not None:
                #merge tokens
                dec_emb_in = torch.empty(0, 768).to(sn_emd.device)
                for id in input_ids:
                    dec_emb_in = torch.cat([dec_emb_in, torch.sum(self.encoder.get_input_embeddings()(id), axis=0)[None,:]], dim=0)

            else:
                input_ids = torch.stack(input_ids)
                dec_emb_in = self.encoder.get_input_embeddings()(input_ids) # [batch, emb_dim]
            #add positional embeddings
            position_embeddings = self.position_embeddings(output[-1])
            dec_emb_in = dec_emb_in+position_embeddings
            dec_emb_in = self.LayerNorm(dec_emb_in)
            #concatenate two additional gaze features
            dec_in = torch.cat((dec_emb_in, torch.zeros(dec_emb_in.shape[0],2).to(sn_emd.device)), dim=1)

        output = torch.stack(output,dim=0)                     # [step, batch]
        return output.permute(1,0),  density_prediction                      # [batch, step]


# class Eyettention_readerID(nn.Module):
#     def __init__(self, cf):
#         super(Eyettention_readerID, self).__init__()
#         self.cf = cf
#         self.window_width = 1 #D
#         self.atten_type = cf["atten_type"]
#         self.hidden_size = 128
#         self.sub_emb_size = cf["subid_emb_size"]
#
#         #Word-Sequence Encoder
#         encoder_config = AutoConfig.from_pretrained(self.cf["model_pretrained"])
#         encoder_config.output_hidden_states=True
#          # initiate Bert with pre-trained weights
#         print("keeping Bert with pre-trained weights")
#         self.encoder = AutoModel.from_pretrained(self.cf["model_pretrained"], config = encoder_config)
#         self.encoder.eval()
#         #freeze the parameters in Bert model
#         for param in self.encoder.parameters():
#             param.requires_grad = False
#
#
#         # self.start_token_id = getattr(self.encoder.config, "cls_token_id", None)
#         # if self.start_token_id is None:
#         #     self.start_token_id = getattr(self.encoder.config, "bos_token_id", None)
#
#
#         self.embedding_dropout = nn.Dropout(0.4)
#         self.encoder_lstm = nn.LSTM(input_size = 768, #BERT embedding size
#                                     hidden_size = int(self.hidden_size/2),
#                                     num_layers = 8,
#                                     batch_first=True,
#                                     bidirectional=True,
#                                     dropout=0.2)
#
#         #Fixation-Sequence Encoder
#         self.position_embeddings = nn.Embedding(encoder_config.max_position_embeddings, encoder_config.hidden_size)
#         self.LayerNorm = nn.LayerNorm(encoder_config.hidden_size, eps=encoder_config.layer_norm_eps)
#         #for reader-specific setting
#         self.sub_embeddings = nn.Embedding(400, self.sub_emb_size)
#
#         #The scanpath is generated in an autoregressive manner, the output of the previous timestep is fed to the input of the next time step.
#         #So we use decoder cells and loop over all timesteps.
#         #initialize eight decoder cells
#         self.decoder_cell1 = nn.LSTMCell(768+2+self.sub_emb_size, self.hidden_size) #first layer input size = #BERT embedding size + two fixation attributes:landing position and fixiation duration
#         self.decoder_cell2 = nn.LSTMCell(self.hidden_size, self.hidden_size)
#         self.decoder_cell3 = nn.LSTMCell(self.hidden_size, self.hidden_size)
#         self.decoder_cell4 = nn.LSTMCell(self.hidden_size, self.hidden_size)
#         self.decoder_cell5 = nn.LSTMCell(self.hidden_size, self.hidden_size)
#         self.decoder_cell6 = nn.LSTMCell(self.hidden_size, self.hidden_size)
#         self.decoder_cell7 = nn.LSTMCell(self.hidden_size, self.hidden_size)
#         self.decoder_cell8 = nn.LSTMCell(self.hidden_size, self.hidden_size)
#         self.dropout_LSTM = nn.Dropout(0.2)
#
#         #Cross-Attention
#         self.attn = nn.Linear(self.hidden_size, self.hidden_size+1) #+1 acoount for the word length feature
#
#         #Decoder
#         #initialize five dense layers
#         self.dropout_dense = nn.Dropout(0.2)
#         if self.more is None or self.more=='more_hard':
#             self.decoder_dense = nn.Sequential(
#                                  self.dropout_dense,
#                                  nn.Linear(self.hidden_size*2+1, 512),
#                                  nn.ReLU(),
#                                  self.dropout_dense,
#                                  nn.Linear(512, 256),
#                                  nn.ReLU(),
#                                  self.dropout_dense,
#                                  nn.Linear(256, 256),
#                                  nn.ReLU(),
#                                  self.dropout_dense,
#                                  nn.Linear(256, 256),
#                                  nn.ReLU(),
#                                  nn.Linear(256, self.cf["max_sn_len"]*2-3), #number of output classes
#         )
#
#         #for scanpath generation
#         self.softmax = nn.Softmax(dim=1)
#
#     def pool_subword_to_word(self, subword_emb, word_ids_sn, target, pool_method='sum'):
#         # batching computing
#         # Pool bert token (subword) to word level
#         if target == 'sn':
#             max_len = self.cf["max_sn_len"] #CLS and SEP included
#         elif target == 'sp':
#             max_len = self.cf["max_sp_len"] - 1 #do not account the 'SEP' token
#
#         merged_word_emb = torch.empty(subword_emb.shape[0], 0, 768).to(subword_emb.device)
#         for word_idx in range(max_len):
#             word_mask = (word_ids_sn == word_idx).unsqueeze(2).repeat(1, 1, 768)
#             #pooling method -> sum
#             if pool_method=='sum':
#                 pooled_word_emb = torch.sum(subword_emb * word_mask, 1).unsqueeze(1) #[batch, 1, 768]
#             elif pool_method=='mean':
#                 pooled_word_emb = torch.mean(subword_emb * word_mask, 1).unsqueeze(1) #[batch, 1, 768]
#             merged_word_emb = torch.cat([merged_word_emb, pooled_word_emb], dim=1)
#
#         mask_word = torch.sum(merged_word_emb, 2).bool()
#         return merged_word_emb, mask_word
#
#
#     def encode(self, sn_emd, sn_mask, word_ids_sn, sn_word_len):
#         #Word-Sequence Encoder
#         outputs = self.encoder(input_ids=sn_emd, attention_mask=sn_mask)
#         hidden_rep_orig, pooled_rep = outputs[0], outputs[1]
#         if word_ids_sn != None:
#             # Pool bert subword to word level for english corpus
#             merged_word_emb, sn_mask_word = self.pool_subword_to_word(hidden_rep_orig,
#                                                                         word_ids_sn,
#                                                                         target='sn',
#                                                                         pool_method='sum')
#         else:#no pooling for Chinese corpus
#             merged_word_emb, sn_mask_word = hidden_rep_orig, None
#
#         hidden_rep = self.embedding_dropout(merged_word_emb)
#         x, (hn, hc) = self.encoder_lstm(hidden_rep, None)
#
#         #concatenate with the word length feature
#         x = torch.cat((x, sn_word_len[:, :, None]), dim=2)
#         return x, sn_mask_word
#
#     def cross_attention(self, ht, hs, sn_mask, cur_word_index):
#         # General Attention:
#         # score(ht,hs) = (ht^T)(Wa)hs
#         # hs is the output from word-Sequence Encoder
#         # ht is the previous hidden state from Fixation-Sequence Encoder
#         # self.attn(o): [batch, step, units]
#         attn_prod = torch.matmul(self.attn(ht.unsqueeze(1)), hs.permute(0,2,1)) # [batch, 1, step]
#         if self.atten_type == 'global':#global attention
#             attn_prod += (~sn_mask).unsqueeze(1) * -1e9
#             att_weight = softmax(attn_prod, dim=2)             # [batch, 1, step]
#
#         else:#local attention
#             # current fixated word index
#             aligned_position = cur_word_index
#             # Get window borders
#             left = torch.where(aligned_position - self.window_width >= 0, aligned_position - self.window_width, 0)
#             right = torch.where(aligned_position + self.window_width <= self.cf["max_sn_len"]-1, aligned_position + self.window_width, self.cf["max_sn_len"]-1)
#
#             #exclude padding tokens
#             #only consider words in the window
#             sen_seq = torch.arange(self.cf["max_sn_len"])[None,:].expand(sn_mask.shape[0],self.cf["max_sn_len"]).to(sn_mask.device)
#             outside_win_mask = (sen_seq < left.unsqueeze(1)) +  (sen_seq > right.unsqueeze(1))
#
#             attn_prod += (~sn_mask + outside_win_mask).unsqueeze(1) * -1e9
#             att_weight = softmax(attn_prod, dim=2)             # [batch, 1, step]
#
#             if self.atten_type == 'local-g': # local attention with Gaussian Kernel
#                 gauss = lambda s: torch.exp(-torch.square(s - aligned_position.unsqueeze(1)) / (2 * torch.square(torch.tensor(self.window_width / 2))))
#                 gauss_factor = gauss(sen_seq)
#                 att_weight = att_weight * gauss_factor.unsqueeze(1)
#
#         return att_weight
#
#     def decode(self, sp_emd, sn_mask, sp_pos, enc_out, sp_fix_dur, sp_landing_pos, word_ids_sp, sub_id):
#         #Fixation-Sequence Encoder + Decoder
#         # Initialize hidden state and cell state with zeros
#         hn = torch.zeros(8, sp_emd.shape[0], self.hidden_size).to(sp_emd.device)
#         hc = torch.zeros(8, sp_emd.shape[0], self.hidden_size).to(sp_emd.device)
#         hx, cx = hn[0,:,:], hc[0,:,:]
#         hx2, cx2 = hn[1,:,:], hc[1,:,:]
#         hx3, cx3 = hn[2,:,:], hc[2,:,:]
#         hx4, cx4 = hn[3,:,:], hc[3,:,:]
#         hx5, cx5 = hn[4,:,:], hc[4,:,:]
#         hx6, cx6 = hn[5,:,:], hc[5,:,:]
#         hx7, cx7 = hn[6,:,:], hc[6,:,:]
#         hx8, cx8 = hn[7,:,:], hc[7,:,:]
#
#         dec_emb_in = self.encoder.get_input_embeddings()(sp_emd[:, :-1])
#         if word_ids_sp is not None:
#             # Pool bert subword to word level for English corpus
#             sp_merged_word_emd, sp_mask_word = self.pool_subword_to_word(dec_emb_in,
#                                                                             word_ids_sp[:,:-1],
#                                                                             target='sp',
#                                                                             pool_method='sum')
#         else:#no pooling for Chinese
#             sp_merged_word_emd, sp_mask_word = dec_emb_in, None
#
#         #add positional embeddings and layer normalization
#         position_embeddings = self.position_embeddings(sp_pos[:, :-1])
#         dec_emb_in = sp_merged_word_emd+position_embeddings
#         dec_emb_in = self.LayerNorm(dec_emb_in)
#         dec_emb_in = dec_emb_in.permute(1,0,2)      # [step, n, emb_dim]
#         dec_emb_in = self.embedding_dropout(dec_emb_in)
#
#         #concatenate two additional gaze features
#         if sp_landing_pos is not None:
#             dec_emb_in = torch.cat((dec_emb_in, sp_landing_pos.permute(1,0)[:-1, :, None]), dim=2)
#
#         if sp_fix_dur is not None:
#             dec_emb_in = torch.cat((dec_emb_in, sp_fix_dur.permute(1,0)[:-1, :, None]), dim=2)
#
#         #concatenate subject id for Eyettention_reader setting
#         if sub_id is not None:
#             dec_emb_in = torch.cat((dec_emb_in, self.sub_embeddings(sub_id).repeat(dec_emb_in.shape[0], 1, 1)), dim=2)
#
#         #Predict output for each time step in turn
#         output = []
#         #save attention scores for visualization
#         atten_weights_batch = torch.empty(sp_emd.shape[0], 0, self.cf["max_sn_len"]).to(sp_emd.device)
#         for i in range(dec_emb_in.shape[0]):
#             hx, cx = self.decoder_cell1(dec_emb_in[i], (hx, cx))     # [batch, units]
#             hx2, cx2 = self.decoder_cell2(self.dropout_LSTM(hx), (hx2, cx2))
#             hx3, cx3 = self.decoder_cell3(self.dropout_LSTM(hx2), (hx3, cx3))
#             hx4, cx4 = self.decoder_cell4(self.dropout_LSTM(hx3), (hx4, cx4))
#             hx5, cx5 = self.decoder_cell5(self.dropout_LSTM(hx4), (hx5, cx5))
#             hx6, cx6 = self.decoder_cell6(self.dropout_LSTM(hx5), (hx6, cx6))
#             hx7, cx7 = self.decoder_cell7(self.dropout_LSTM(hx6), (hx7, cx7))
#             hx8, cx8 = self.decoder_cell8(self.dropout_LSTM(hx7), (hx8, cx8))
#
#             att_weight = self.cross_attention(ht=hx8,
#                                                 hs=enc_out,
#                                                 sn_mask=sn_mask,
#                                                 cur_word_index=sp_pos[:, i])
#             atten_weights_batch = torch.cat([atten_weights_batch, att_weight], dim=1)
#
#             context = torch.matmul(att_weight, enc_out)    # [batch, 1, units]
#
#             #Decoder
#             hc = torch.cat([context.squeeze(1),hx8],dim=1)      # [batch, units *2]
#             result = self.decoder_dense(hc)                      # [batch, dec_o_dim]
#             output.append(result)
#
#         output = torch.stack(output,dim=0)                     # [step, batch, dec_o_dim]
#         #output = F.softmax(output, dim=2) # cross entropy in pytorch includes softmax
#         return output.permute(1,0,2), atten_weights_batch                           # [batch, step, dec_o_dim]
#
#
#     def forward(self, sn_emd, sn_mask, sp_emd, sp_pos, word_ids_sn, word_ids_sp, sp_fix_dur, sp_landing_pos, sn_word_len, sub_id):
#         x, sn_mask_word = self.encode(sn_emd, sn_mask, word_ids_sn, sn_word_len)                  # [batch, step, units], [batch, units]
#
#         if sn_mask_word is None:#for Chinese dataset without token pooling
#             sn_mask = torch.Tensor.bool(sn_mask)
#             pred, atten_weights = self.decode(sp_emd,
#                                                 sn_mask,
#                                                 sp_pos,
#                                                 x,
#                                                 sp_fix_dur,
#                                                 sp_landing_pos,
#                                                 word_ids_sp,
#                                                 sub_id)    # [batch, step, dec_o_dim]
#
#         else:#for English dataset with token pooling
#             pred, atten_weights = self.decode(sp_emd,
#                                                 sn_mask_word,
#                                                 sp_pos,
#                                                 x,
#                                                 sp_fix_dur,
#                                                 sp_landing_pos,
#                                                 word_ids_sp,
#                                                 sub_id)    # [batch, step, dec_o_dim]
#         return pred, atten_weights