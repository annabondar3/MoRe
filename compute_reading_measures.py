# This script computes reading measures for the psycholinguistic analysis on MoRe
# TODO: add synthetic corpora (have the same structure, independently from the model used for generation)

import pandas as pd
import argparse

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

    if corpus =='celer':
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