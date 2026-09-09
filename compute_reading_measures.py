# This script computes reading measures for the psycholinguistic analysis on MoRe
# TODO: add synthetic corpora (have the same structure, independently from the model used for generation)

import pandas as pd
import argparse
import ast

parser = argparse.ArgumentParser(description='compute reading measures on Copco and CELER human and generated data')
parser.add_argument("--corpus",required=True, help='Specify the corpus, currently the script supports two corpora: CopCo and CELER')
parser.add_argument("--fix_data_file",required=True, help='Specify the path to the file with the fixations')
parser.add_argument("--word_data_file",required=True, help='Specify the path to the file with the sentences')
# # parser.add_argument("--synth",required=True, help='Specify if the corpus is synthetic --> the processing depends on that')
args = parser.parse_args()


def read_files(corpus:str, word_data_file: str, fix_data_file: str):

    if corpus == 'copco':
        word_df = pd.read_csv(word_data_file)
        fix_df = pd.read_csv(fix_data_file)
    elif corpus == 'celer':
        word_df = pd.read_csv(word_data_file, sep='\t')
        fix_df = pd.read_csv(fix_data_file, sep='\t')

    return word_df, fix_df


def read_copco_list(list_value):
    # read a list-valued column from the COPCO word info file
    # nan is replaced with None because ast.literal_eval cannot read nan
    if isinstance(list_value, str):
        return ast.literal_eval(list_value.replace("nan", "None").replace("NaN", "None"))
    return list_value


def compute_reding_measures (corpus, word_df, fix_df):
    """This function computes:
     - first pass regression rate
     - skipping rate
     - first pass fixation count
     - total fixation count
     """
    if corpus == "copco":

        # COPCO word_df is sentence-level:
        # one row = one sentence, WORD_LEN is stored as a list.
        #
        # COPCO fix_df is fixation-level:
        # one row = one fixation, with reader, trial, sentenceid, and wordid.

        # Remove rows without a real sentence id.
        # These cannot be assigned to a sentence-level word row.
        fix_df = fix_df[pd.notna(fix_df["sentenceid"])]

        # Convert ids to numeric so comparisons work correctly.
        fix_df["sentenceid"] = pd.to_numeric(fix_df["sentenceid"], errors="coerce")
        fix_df["wordid"] = pd.to_numeric(fix_df["wordid"], errors="coerce")
        fix_df["CURRENT_FIX_INDEX"] = pd.to_numeric(
            fix_df["CURRENT_FIX_INDEX"],
            errors="coerce",
        )

        word_df["sentenceid"] = pd.to_numeric(word_df["sentenceid"], errors="coerce")

        # Keep only valid word fixations for measure computation.
        # Rows with no wordid are not useful for word-level reading measures.
        fix_valid = fix_df.dropna(
            subset=["sentenceid", "wordid", "CURRENT_FIX_INDEX"]
        )

        fix_valid["sentenceid"] = fix_valid["sentenceid"].astype(int)
        fix_valid["wordid"] = fix_valid["wordid"].astype(int)
        fix_valid["CURRENT_FIX_INDEX"] = fix_valid["CURRENT_FIX_INDEX"].astype(int)

        word_df["sentenceid"] = word_df["sentenceid"].astype(int)

        # Build a new word-level COPCO dataframe.
        # One row = one word for one reader/trial/sentence.
        copco_word_rows = []

        # create the sentence info dictionary in advance
        # the key is the sentence id, the value is the row from the word info file
        sentence_info_dict = {
            sent_info["sentenceid"]: sent_info
            for _, sent_info in word_df.iterrows()
        }

        # add the reader group labels from the fixation file
        reader_group_cols = [col for col in ["dyslexia", "L1"] if col in fix_df.columns]

        # These are the reader/trial/sentence combinations that exist in the fixation file.
        sentence_groups = fix_df[
            ["RECORDING_SESSION_LABEL", "TRIAL_INDEX", "sentenceid"] + reader_group_cols
        ].dropna().drop_duplicates()

        for _, group_row in sentence_groups.iterrows():
            reader_id = group_row["RECORDING_SESSION_LABEL"]
            trial_id = group_row["TRIAL_INDEX"]
            sent_id = int(group_row["sentenceid"])

            # Get the sentence-level word information.
            sent_info = sentence_info_dict.get(sent_id)

            if sent_info is None:
                continue

            # COPCO sentence text gives the actual words
            # split without an explicit separator to also split non-breaking spaces
            words = sent_info["sentence"].split()

            # recompute word lengths from the corrected word split
            # the stored WORD_LEN list can be misaligned because of non-breaking spaces
            word_lens = [len(word) for word in words]

            # lexical frequency and surprisal are stored as lists
            lexical_freqs = read_copco_list(sent_info["lexical_freq"])
            surprisals = read_copco_list(sent_info["surprisal"])

            # assert len(words) == len(word_lens)
            # print(words)
            # print(lexical_freqs)
            # print(len(words))
            # print(len(lexical_freqs))
            # print(len(word_lens))

            # make sure there are no missing values/there is no mismatch
            assert len(words) == len(word_lens)
            assert len(words) == len(lexical_freqs)

            assert len(words) == len(surprisals)


            for word_id, (word, word_len, lexical_freq, surprisal) in enumerate(
                    zip(words, word_lens, lexical_freqs, surprisals)
            ):
                word_row = {
                    "RECORDING_SESSION_LABEL": reader_id,
                    "TRIAL_INDEX": trial_id,
                    "sentenceid": sent_id,
                    "wordid": word_id,
                    "word": word,
                    "WORD_LEN": word_len,
                    "lexical_freq": lexical_freq,
                    "surprisal": surprisal,
                    "n_words": sent_info["n_words"],
                    "speechId": sent_info["speechId"],
                    "paragraphId": sent_info["paragraphId"],
                }

                # add the reader group labels to each word row
                for reader_group_col in reader_group_cols:
                    word_row[reader_group_col] = group_row[reader_group_col]

                copco_word_rows.append(word_row)

        copco_word_df = pd.DataFrame(copco_word_rows)

        # Unique word identifier for COPCO.
        assert not copco_word_df.duplicated(
            ["RECORDING_SESSION_LABEL", "TRIAL_INDEX", "sentenceid", "wordid"]
        ).any()

        sent_word_ids_list = list(zip(
            copco_word_df["RECORDING_SESSION_LABEL"],
            copco_word_df["TRIAL_INDEX"],
            copco_word_df["sentenceid"],
            copco_word_df["wordid"],
        ))

        # Default values follow your CELER logic.
        regressions_dict = dict(map(lambda id_tuple: (id_tuple, 0), sent_word_ids_list))
        first_pass_fix_dict = dict(map(lambda id_tuple: (id_tuple, 0), sent_word_ids_list))
        total_fix_count_dict = {}
        skipping_dict = dict(map(lambda id_tuple: (id_tuple, 0), sent_word_ids_list))

        # Total fixation count per reader/trial/sentence/word.
        counts = fix_valid.value_counts([
            "RECORDING_SESSION_LABEL",
            "TRIAL_INDEX",
            "sentenceid",
            "wordid",
        ])

        # create the scanpath dictionary in advance
        # the key is the reader, trial and sentence id, the value is the ordered list of fixated word ids
        scanpaths = {}
        for scanpath_key, scanpath_df in fix_valid.groupby(
                ["RECORDING_SESSION_LABEL", "TRIAL_INDEX", "sentenceid"]
        ):
            scanpaths[scanpath_key] = (
                scanpath_df
                .sort_values("CURRENT_FIX_INDEX")["wordid"]
                .tolist()
            )

        for key in sent_word_ids_list:
            reader_id, trial_id, sent_id, word_id = key

            total_num_fix = counts.get(key, 0)
            total_fix_count_dict[key] = total_num_fix

            # get the scanpath for the current reader, trial and sentence
            word_sequence = scanpaths.get((reader_id, trial_id, sent_id), [])

            # If the word was never fixated:
            # total fixation count = 0
            # first pass fixation count = 0
            # regression = 0
            # skipped = 1
            if word_id not in word_sequence:
                skipping_dict[key] = 1
                continue

            # First time this word was fixated.
            first_pos = word_sequence.index(word_id)

            # Same skipping logic as CELER:
            # if before this first fixation there was a fixation on a later word,
            # then this word was skipped in first pass.
            previous_words = word_sequence[:first_pos]

            if any(previous_word > word_id for previous_word in previous_words):
                skipping_dict[key] = 1

            # Same first-pass fixation count logic as CELER:
            # count consecutive fixations from the first time this word is fixated.
            # This still allows skipped words to have first_pass_fix_count > 0.
            first_pass_fix_dict[key] = 1

            next_pos = first_pos + 1

            while next_pos < len(word_sequence) and word_sequence[next_pos] == word_id:
                first_pass_fix_dict[key] += 1
                next_pos += 1

            # Regression logic:
            # after leaving this word, if the next different word is smaller,
            # then this word caused a regression.
            if next_pos < len(word_sequence):
                next_word_id = word_sequence[next_pos]

                if next_word_id < word_id:
                    regressions_dict[key] = 1

        # Add scalar reading measures to the new COPCO word-level dataframe.
        copco_word_df["total_fix_count"] = [
            total_fix_count_dict[key] for key in sent_word_ids_list
        ]

        copco_word_df["regression_rate"] = [
            regressions_dict[key] for key in sent_word_ids_list
        ]

        copco_word_df["first_pass_fix_count"] = [
            first_pass_fix_dict[key] for key in sent_word_ids_list
        ]

        copco_word_df["skipping_rate"] = [
            skipping_dict[key] for key in sent_word_ids_list
        ]

        word_df = copco_word_df


    elif corpus =='celer':
    # for celer each row in the sent_ia file --> a separate word annotated with the sentence id, reader id
    # (if a sentence is encountered by multiple readers) --> it is repeated in the file
    # in the sent_fix file --> a separate fixation

        # convert the current fixation interest area values to number -- to compare with the word_id values
        fix_df["CURRENT_FIX_INTEREST_AREA_ID"] = pd.to_numeric(
            fix_df["CURRENT_FIX_INTEREST_AREA_ID"],
            errors="coerce",
        )
        fix_df["CURRENT_FIX_INDEX"] = pd.to_numeric(
            fix_df["CURRENT_FIX_INDEX"],
            errors="coerce",
        )

        # add the reader group labels from the fixation file to the word info file
        if "L2_level" not in fix_df.columns and "L2 level" in fix_df.columns:
            fix_df["L2_level"] = fix_df["L2 level"]

        reader_group_cols = [col for col in ["L1", "L2_level"] if col in fix_df.columns]
        reader_groups = fix_df[
            ["DATA_FILE", "sentenceid"] + reader_group_cols
        ].drop_duplicates()

        # make sure that each reader and sentence has only one group label
        assert not reader_groups.duplicated(["DATA_FILE", "sentenceid"]).any()

        word_df = word_df.merge(
            reader_groups,
            on=["DATA_FILE", "sentenceid"],
            how="left",
        )

        # CELER has no dyslexia group, so assign a negative dyslexia label
        word_df["dyslexia"] = 0

        # make a list with all the reader_id, sentence and word_ids --> unique identifiers
        assert not word_df.duplicated(["DATA_FILE", "sentenceid", "IA_ID"]).any()
        sent_word_ids_list = list(zip(word_df["DATA_FILE"],word_df["sentenceid"],word_df["IA_ID"],))

        # set 0 regressions as a default value --> update in case regressions are found
        regressions_dict = dict(map(lambda id_tuple: (id_tuple,0),sent_word_ids_list))

        # set 0 first pass fixations as a default value --> update in case first pass fix are found
        first_pass_fix_dict = dict(map(lambda id_tuple: (id_tuple, 0), sent_word_ids_list))

        # the dictionary to store total fixation counts
        total_fix_count_dict ={}

        # set skipping rate as a default value --> update in case the word is skipped
        # 1 indicates that the word was skipped, 0 means that the word was fixated in the first pass
        skipping_dict = dict(map(lambda id_tuple: (id_tuple, 0), sent_word_ids_list))

        # keep only fixations which are assigned to a word and have a fixation index
        fix_valid = fix_df.dropna(
            subset=["DATA_FILE", "sentenceid", "CURRENT_FIX_INDEX", "CURRENT_FIX_INTEREST_AREA_ID"]
        )
        fix_valid["CURRENT_FIX_INDEX"] = fix_valid["CURRENT_FIX_INDEX"].astype(int)
        fix_valid["CURRENT_FIX_INTEREST_AREA_ID"] = fix_valid["CURRENT_FIX_INTEREST_AREA_ID"].astype(int)

        counts = fix_valid.value_counts(['DATA_FILE', 'sentenceid', 'CURRENT_FIX_INTEREST_AREA_ID'])

        # create the scanpath dictionary in advance
        # the key is the reader and sentence id, the value is the ordered list of fixated word ids
        scanpaths = {}
        for scanpath_key, scanpath_df in fix_valid.groupby(["DATA_FILE", "sentenceid"]):
            scanpaths[scanpath_key] = (
                scanpath_df
                .sort_values("CURRENT_FIX_INDEX")["CURRENT_FIX_INTEREST_AREA_ID"]
                .tolist()
            )


        for key in regressions_dict.keys():

            reader_id, sent_id,word_id = key

            # total number of fixations --> the count of the rows where a sentence id and a word id occur in fixations dataframe
            total_num_fix = counts.get((reader_id, sent_id, word_id), 0)

            total_fix_count_dict[key] = total_num_fix

            # get the scanpath for the current reader and sentence
            word_sequence = scanpaths.get((reader_id, sent_id), [])

            # if the word was never fixated
            if word_id not in word_sequence:
                skipping_dict[key]= 1
                continue

            # find the first fixation on the current word
            first_fix_pos = word_sequence.index(word_id)

            # if the word was fixated --> first pass fix value updated to 1
            first_pass_fix_dict[key] = 1

            # check if the word ids of the previously fixated words are larger than the current word_id
            previous_words = word_sequence[:first_fix_pos]
            if any(previous_word > word_id for previous_word in previous_words):
                # the word was skipped in the first pass, set skipping rate to 1
                skipping_dict[key] = 1

            next_fix_pos = first_fix_pos + 1

            # if the word_index of the next fixation is the same as of the current one --> add to first pass fixations
            while next_fix_pos < len(word_sequence) and word_sequence[next_fix_pos] == word_id:
                first_pass_fix_dict[key] += 1
                next_fix_pos += 1

            # if the word index of the next fixation is smaller than the current word index --> this is a regression
            if next_fix_pos < len(word_sequence) and word_sequence[next_fix_pos] < word_id:
                regressions_dict[key] = 1

        # sanity check:
        if len(regressions_dict) != len (sent_word_ids_list):
            print ('The dictionary is of incorrect length, make sure the number of regressions value is assigned for all the words')
            raise KeyError
        else:
            # add the column with the total fixation count
            total_fix_count_list = list(total_fix_count_dict.values())
            word_df['total_fix_count'] = total_fix_count_list

            # add the column with the number of regressions
            regression_values_list = list(regressions_dict.values())
            word_df['regression_rate'] = regression_values_list

            # add the column with the number of first pass fixations
            first_pass_fixation_list = list(first_pass_fix_dict.values())
            word_df['first_pass_fix_count'] = first_pass_fixation_list

            # add the column with the number of first pass fixations
            skipping_rate_list = list(skipping_dict.values())
            word_df['skipping_rate'] = skipping_rate_list


    return word_df



def main():

    corpus = 'copco'
    word_data_file = r'copco_word_info.csv'
    fix_data_file = r'new_eyettention_copco_with_groups.csv'

    word_df, fix_df = read_files(corpus, word_data_file, fix_data_file)
    updated_word_df = compute_reding_measures(corpus, word_df, fix_df)
    updated_word_df.to_csv(f'{corpus}_reading measures.csv')

    corpus = 'celer'
    word_data_file = r'sent_ia.tsv'
    fix_data_file = r'sent_fix.tsv'

    word_df, fix_df = read_files(corpus, word_data_file, fix_data_file)
    updated_word_df = compute_reding_measures(corpus, word_df, fix_df)
    updated_word_df.to_csv(f'{corpus}_reading measures.csv')



if __name__ == "__main__":
    main()
