from wordfreq import zipf_frequency
import csv
import pandas as pd
import string
import math
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def annotate_surprisal(sentence : str, lang:str):
    if lang in ("da", "danish", "copco"):
        model_name = "KennethTM/gpt2-small-danish"
    elif lang in ("en", "english", "celer"):
        model_name = "gpt2"
    else:
        model_name = "gpt2"

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if not hasattr(annotate_surprisal, "_model_cache"):
        annotate_surprisal._model_cache = {}

    cache_key = (model_name, device)
    if cache_key not in annotate_surprisal._model_cache:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        model = model.to(device)
        model.eval()
        annotate_surprisal._model_cache[cache_key] = (tokenizer, model)
    else:
        tokenizer, model = annotate_surprisal._model_cache[cache_key]

    encoded = tokenizer(
        sentence,
        return_tensors="pt",
        add_special_tokens=False
    )

    input_ids = encoded["input_ids"].to(device)

    with torch.no_grad():
        logits = model(input_ids).logits

    log_probs = torch.log_softmax(
        logits[:, :-1, :],
        dim=-1
    )

    targets = input_ids[:, 1:]

    token_log_probs = log_probs.gather(
        2,
        targets.unsqueeze(-1)
    ).squeeze(-1)

    token_surprisal = (
            -token_log_probs / math.log(2)
    ).squeeze(0).cpu().numpy()

    tokens = tokenizer.convert_ids_to_tokens(
        input_ids.squeeze(0)
    )

    token_surprisal = np.concatenate(
        ([np.nan], token_surprisal)
    )

    word_surprisals = []
    current = []

    for token, surprisal in zip(tokens, token_surprisal):

        if (token.startswith("\u0120") or token.startswith("\u2581")) and current:
            word_surprisals.append(
                np.nan if np.isnan(current).any()
                else sum(current)
            )
            current = []

        if token.startswith("▁") and current:
            word_surprisals.append(
                np.nan if np.isnan(current).any()
                else sum(current)
            )
            current = []

        current.append(surprisal)

    if current:
        word_surprisals.append(
            np.nan if np.isnan(current).any()
            else sum(current)
        )

    return word_surprisals


def annotate_frequency(data_file:str, corpus:str):

    # # the lang is selected based on the dataset: english for celer, danish for copco
    if corpus == 'copco':
        lang = 'da'
        # df with the data to be annotated
        word_df = pd.read_csv(data_file)
        # make a list of sentence ids available in the dataset
        sentence_id_list = word_df['sentenceid'].values.tolist()

        # construct a dict{sent_id:sent}
        dict_sentid_sent = dict(
            map(lambda sent_id: (sent_id, word_df.loc[word_df['sentenceid'] == sent_id, 'sentence'].iloc[0]),
                sentence_id_list))
        # extract the zipf frequency for all the words in the sentences
        word_freq = list(map(lambda sentence_words: list(
            map(lambda word: zipf_frequency(word.strip(string.punctuation), lang, wordlist='best', minimum=0.0),
                sentence_words)), map(lambda value: value.split(), dict_sentid_sent.values())))

        # replace 0s (punctuation) with NaN values
        word_freq = list(map(lambda freq_list: list(map(lambda x: None if x == 0 else x, freq_list)), word_freq))
        word_df['lexical_freq'] = word_freq

        # add surprisal
        ### Semantic Surprisal ###

        # normalize whitespace before computing surprisal
        # this replaces non-breaking spaces with regular spaces
        # and makes surprisal word boundaries match value.split()
        normalized_sentences = list(
            map(lambda sentence: " ".join(str(sentence).split()),
                dict_sentid_sent.values())
        )

        sem_surpisal = list(
            map(lambda sentence: annotate_surprisal(sentence, lang),
                normalized_sentences)
        )
        word_df['surprisal'] = sem_surpisal


    elif corpus == "celer":
        lang = 'en'
        # df with the data to be annotated
        word_df = pd.read_csv(data_file, sep = '\t')
        # extract the list of words from the dataset
        words = list(word_df['IA_LABEL'])
        # directly annotate the word frequency
        word_freq = list(
            map(lambda word: zipf_frequency(str(word).strip(string.punctuation), lang, wordlist='best', minimum=0.0),
                words))
        word_freq = list(map(lambda x: None if x == 0 else x, word_freq))
        word_df['lexical_freq'] = word_freq
        # celer is already annotated with surprisal

    return word_df

# replace with the paths to the word files for copco/celer
data_file = r'copco_word_info.csv'
word_df= annotate_frequency(data_file, 'copco')
word_df.to_csv(data_file)
data_file = 'sent_ia.tsv'
word_df= annotate_frequency(data_file, 'celer')
word_df.to_csv(data_file,sep = '\t')




