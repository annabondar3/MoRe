# MoRe

This repository contains code for training and evaluating the models presented in the paper **"Mixture-of-Readers (MoRe): Enabling Scanpath Generation for Different Reader Groups"**, as well as model weights and expert-choice analysis outputs.

MoRe extends scanpath generation with reader-group-conditioned routing. The code supports experiments on the CELER and CopCo eye-tracking corpora, including new-text and new-reader evaluation settings.

## Repository Structure

```text
.
+-- evaluation scripts/
|   +-- test_models.py
+-- models/
|   +-- model.py
|   +-- model_reduced_params.py
+-- training scripts/
|   +-- model_runs_celer.py
|   +-- model_runs_celer_subj.py
|   +-- model_runs_copco.py
|   +-- model_runs_copco_subj.py
|   +-- run_celer_text_matrix.py
|   +-- run_celer_subject_matrix.py
|   +-- run_copco_text_matrix.py
|   +-- run_copco_subject_matrix.py
+-- utils/
|   +-- utils_2.py
+-- requirements.txt
```

## Setup

Create and activate a Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

The listed PyTorch version is `torch==1.10.1+cu111`. If pip cannot find that wheel directly, install it from the PyTorch wheel index first:

```bash
pip install torch==1.10.1+cu111 -f https://download.pytorch.org/whl/torch_stable.html
pip install -r requirements.txt
```

## Datasets

To obtain the CELER dataset, follow the instructions provided here:

https://github.com/berzak/celer

To obtain the CopCo dataset, download it from this repository:

https://github.com/norahollenstein/copco-processing

Place the required data files in the working directory from which you run the scripts, typically the repository root.

For CELER, the code expects:

```text
sent_fix.tsv -- file with fixations
sent_ia.tsv -- file with sentences used as stimuli
metadata.tsv -- file with information about the readers (L1 vs L2)
```

For CopCo, the code expects:

```text
new_copco_with_groups.csv -- file with fixations
copco_word_info.csv -- file with sentences used as stimuli
participant_stats.csv -- file with information about the readers (L1 without dyslexia vs L1 with dyslexia vs L2)
```
## Use of the shelf model:


## Training Scripts

The matrix runners are the recommended scripts to run for reproducing the training runs. They launch the underlying fold-level training scripts across selected splits, routing types, and MoRe variants.
The matrix runner scripts take the following arguments:

# Obligatory:

Model size -- full size MoRe with the original parameter count vs MoRe model with reduced number of parameters to match the Eyettention parameter count:

```text
--model_variant
full - original parameter count
reduced - Eyettention matched parameter count
```
Data splits 

```text
--splits
For CopCo:
l1_dysl_l2 - split the data into 3 groups: l1 readers without dyslexia, l1 readers with dyslexia, l2 readers
l1_dysl -  split the data into 2 groups: l1 readers without dyslexia, l1 readers with dyslexia (l2 data is not used)
L1_dysl_sev_dysl_nsev - split the data into 3 groups: l1 readers without dyslexia, l1 readers with more severe dyslexia, l1 readers with less severe dyslexia (l2 data is not used)
l1_l2 - split the data into 2 groups: l1 readers without dyslexia, l2 readers (dysl data is not used)

For CELER:
l1_l2 - split the data into 2 groups: l1 readers, l2 readers of all proficiency levels
l1_l2h_l2l - split the data into 3 groups: l1 readers, l2 readers with high l2 proficiency, l2 readers with low l2 proficiency
```

Model layers where MoE layers are added:

```text
--routing
query 
decoder
full
```

Types of routing:

```text
--more
hard - deterministic routing based on the group label w/o shared expert
hard_shared - deterministic routing based on the group label with shared expert
soft - routing based on the pre-trained group embeddings w/o shared expert
soft_shared - routing based on the pre-trained group embeddings with shared expert
```

# Optional:

Multi-gpu runs -- it is also possible to run the scripts in parallel across multiple gpus, with several jobs per gpu:

```text
  --gpus 0,1,2,3 \
  --jobs_per_gpu 1 \
```

Skip existing models -- if the model was already trained and evaluated in a certain configuration skip this configulation:

```text
  --skip_existing
```

Test the model on specific populations:

```test
--test_populations
all -- all the populations available in the dataset
L1 -- native readers without dyslexia
L2 -- non-native readers of all proficiency levels
L2h -- non-native readers with high proficiency levels
L2l -- non-native readers with low proficiency levels
dysl -- readers with dyslexia of all severity levels
```

### Example run
## CopCo New-Reader Setting

```bash
python "training scripts/run_copco_subject_matrix.py" \
  --model_variant reduced \
  --splits l1_dysl_l2,l1_dysl,l1_l2 \
  --more soft_shared \
  --routings full \
  --gpu 0
```

## Evaluation Scripts

Use `evaluation scripts/test_models.py` to evaluate saved checkpoints and write population-level summaries.

Example: evaluate CopCo new-text checkpoints:

```bash
python "evaluation scripts/test_models.py" \
  --test_mode text \
  --dataset copco \
  --model_variant reduced \
  --base_folder results/CopCo_text_reduced \
  --more soft_shared \
  --routings full \
  --splits all,l1_dysl,l1_l2 \
  --gpu 0
```

Example: evaluate CELER new-reader checkpoints:

```bash
python "evaluation scripts/test_models.py" \
  --test_mode subject \
  --dataset celer \
  --model_variant reduced \
  --base_folder results/CELER_reader_reduced \
  --more soft_shared \
  --routings full \
  --splits l1_l2,l1_l2h_l2l \
  --gpu 0
```

Useful evaluation options:

```text
--test_populations    Comma-separated population filter, for example L1,L2
--more                baseline,hard,hard_shared,soft,soft_shared, or all
--routings            query,decoder,full, or all
--gpus                Run evaluation jobs across multiple GPUs
```

Evaluation writes summary CSV files into the selected `--base_folder`.

## Model Weights

Model checkpoints are released together with this repository, please see Release section. Training scripts save fold checkpoints with filenames encoding the dataset, routing type, MoRe variant, reader split, test setting, attention type, and fold index.

If you evaluate pretrained weights, make sure the folder passed to `--base_folder` matches the directory layout expected by `test_models.py`.

## Plots for the Expert Choice Analysis

Precomputed expert-choice analysis outputs are available under:

```text
plots/expert_weights/
```

The CSV files contain aggregate routing statistics, including:

```text
routing_component
fold
group_id
group
routing_layer
layer_label
generation_step
weight
dominant_expert
dominant_weight
```

The PNG files uploaded to the release folder visualize expert weights by dataset, setting, group split, fold, routing component, and layer (query vs decoder).
