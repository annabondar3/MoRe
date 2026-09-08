# This script computes reading measures for the psycholinguistic analysis on MoRe
# TODO: add synthetic corpora (have the same structure, independently from the model used for generation)

import pandas as pd
import argparse
import ast

parser = argparse.ArgumentParser(description='compute reading measures on Copco and CELER human and generated data')
parser.add_argument("--corpus",required=True, help='Specify the corpus, currently the script supports two corpora: CopCo and CELER')
parser.add_argument("--fix_data_file",required=True, help='Specify the path to the file with the fixations')
parser.add_argument("--word_data_file",required=True, help='Specify the path to the file with the sentences')
# parser.add_argument("--synth",required=True, help='Specify if the corpus is synthetic --> the processing depends on that')
args = parser.parse_args()


def read_files(corpus:str, word_data_file: str, fix_data_file: str):

    if corpus == 'copco':
        word_df = pd.read_csv(word_data_file)
        fix_df = pd.read_csv(fix_data_file)
    elif corpus == 'celer':
        word_df = pd.read_csv(word_data_file, sep='\t')
        fix_df = pd.read_csv(fix_data_file, sep='\t')

    return word_df, fix_df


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

        # These are the reader/trial/sentence combinations that exist in the fixation file.
        sentence_groups = fix_df[
            ["RECORDING_SESSION_LABEL", "TRIAL_INDEX", "sentenceid"]
        ].dropna().drop_duplicates()

        for _, group_row in sentence_groups.iterrows():
            reader_id = group_row["RECORDING_SESSION_LABEL"]
            trial_id = group_row["TRIAL_INDEX"]
            sent_id = int(group_row["sentenceid"])

            # Get the sentence-level word information.
            sent_info = word_df.loc[word_df["sentenceid"] == sent_id]

            if sent_info.empty:
                continue

            sent_info = sent_info.iloc[0]

            # COPCO sentence text gives the actual words.
            words = sent_info["sentence"].split()

            # WORD_LEN is stored as a string like "[2, 4, 8, 2]".
            word_lens = ast.literal_eval(sent_info["WORD_LEN"])

            assert len(words) == len(word_lens)

            for word_id, (word, word_len) in enumerate(zip(words, word_lens)):
                copco_word_rows.append({
                    "RECORDING_SESSION_LABEL": reader_id,
                    "TRIAL_INDEX": trial_id,
                    "sentenceid": sent_id,
                    "wordid": word_id,
                    "word": word,
                    "WORD_LEN": word_len,
                    "n_words": sent_info["n_words"],
                    "speechId": sent_info["speechId"],
                    "paragraphId": sent_info["paragraphId"],
                })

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

        for key in sent_word_ids_list:
            reader_id, trial_id, sent_id, word_id = key

            total_num_fix = counts.get(key, 0)
            total_fix_count_dict[key] = total_num_fix

            # Get this reader's scanpath for this trial and sentence.
            scanpath = fix_valid.loc[
                (fix_valid["RECORDING_SESSION_LABEL"] == reader_id)
                & (fix_valid["TRIAL_INDEX"] == trial_id)
                & (fix_valid["sentenceid"] == sent_id)
                ].sort_values("CURRENT_FIX_INDEX")

            word_sequence = scanpath["wordid"].tolist()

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

        counts = fix_df.value_counts(['DATA_FILE', 'sentenceid', 'CURRENT_FIX_INTEREST_AREA_ID'])


        for key in regressions_dict.keys():

            reader_id, sent_id,word_id = key

            # total number of fixations --> the count of the rows where a sentence id and a word id occur in fixations dataframe
            total_num_fix = counts.get((reader_id, sent_id, word_id), 0)

            total_fix_count_dict[key] = total_num_fix

            current_fix_ind = fix_df.loc[(fix_df['DATA_FILE'] == reader_id) & (fix_df['sentenceid'] == sent_id) & (fix_df['CURRENT_FIX_INTEREST_AREA_ID'] == word_id),
                'CURRENT_FIX_INDEX'].min()


            # regression rate and the first pass fix count

            # if the word was fixated
            if pd.notna(current_fix_ind):
                # convert the current fix index to int (from float)
                current_fix_ind = int(current_fix_ind)

                next_fix_ind = current_fix_ind+1
                # if the word was fixated --> first pass fix value updated to 1
                first_pass_fix_dict[key] = 1

                # if the current fixation is the last one in the scanpath --> no next fixation
                try:
                    next_word_id = fix_df.loc[(fix_df['DATA_FILE'] == reader_id) & (fix_df['sentenceid'] == sent_id) & (fix_df["CURRENT_FIX_INDEX"] ==next_fix_ind),
                    'CURRENT_FIX_INTEREST_AREA_ID'].iloc[0]

                    # if the word index of the next fixation is smaller than the current word index --> this is a regression
                    if next_word_id < word_id:
                        regressions_dict[key] = 1

                    # if the word_index of the next fixation is the same as of the current one --> add to first pass fixations
                    while next_word_id== word_id:
                        first_pass_fix_dict[key] += 1
                        next_fix_ind+=1
                        try:
                            next_word_id = fix_df.loc[(fix_df['DATA_FILE'] == reader_id) & (fix_df['sentenceid'] == sent_id) & (
                                    fix_df['CURRENT_FIX_INDEX'] == next_fix_ind), 'CURRENT_FIX_INTEREST_AREA_ID'].iloc[0]
                        except IndexError:
                            next_word_id = None
                            break
                    if next_word_id is not None and next_word_id < word_id:
                        regressions_dict[key] = 1
                except IndexError:
                    continue
                # if the word is not the first in the sequence, otherwise --> for sure not skipped
                if current_fix_ind ==1:
                    # the word was not skipped in the first pass
                    continue
                    # skipping_dict[key]= 0
                else:
                    try:
                        # check if the word ids of the previously fixated words are larger than the current word_id
                            previous_fix_ind = current_fix_ind-1
                            while previous_fix_ind>=1:
                                previous_word_id = fix_df.loc[(fix_df['DATA_FILE'] == reader_id) & (fix_df['sentenceid'] == sent_id) & (
                                        fix_df['CURRENT_FIX_INDEX'] == previous_fix_ind), 'CURRENT_FIX_INTEREST_AREA_ID'].iloc[0]

                                previous_fix_ind= previous_fix_ind-1
                                if previous_word_id>word_id:
                                    # the word was skipped in the first pass, set skipping rate to 1
                                    skipping_dict[key] =1
                                else:
                                    continue
                    except IndexError:
                        continue
            else:
                skipping_dict[key]= 1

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
    corpus = args.corpus
    word_data_file = args.word_data_file
    fix_data_file =args.fix_data_file

    word_df, fix_df = read_files(corpus, word_data_file, fix_data_file)
    compute_reding_measures(corpus, word_df, fix_df)


if __name__ == "__main__":
    main()