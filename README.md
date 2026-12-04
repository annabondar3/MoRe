# MoRe :ocean:

[![arXiv Paper](https://img.shields.io/badge/paper-link-blue)](https://arxiv.org/abs/2612.03499) [![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-model-FFD21E?logo=huggingface)](https://huggingface.co/annabondar/MoRe) [![Intepretability Plots](https://img.shields.io/badge/Interpretability_plots%20-link-green)](https://github.com/annabondar3/MoRe/releases/tag/MoRe)



This repository contains code for training and evaluating the models presented in the paper **"Mixture-of-Readers (MoRe): Enabling Scanpath Generation for Different Reader Groups"**, as well as model weights and expert-choice analysis outputs.

MoRe is based on Eyettention, it extends scanpath generation with reader-group-conditioned routing. The code supports experiments on the CELER and CopCo eye-tracking corpora, including new-text and new-reader evaluation settings.

<img width="6376" height="3519" alt="MoRe_fig (3)" src="https://github.com/user-attachments/assets/9398119e-b9ca-4aee-adce-18a96b4a256a" />

## Repository Structure

```text
.
+-- evaluation scripts/
|   +-- test_models.py
+-- psycholinguistic_analysis/
|   +-- compute_reading_measures.py
|   +-- compute_synthetic_reading_measures.py
|   +-- psycho_analysis.R
|   +-- word_feat_annotations.py
+-- models/
|   +-- model.py
|   +-- model_reduced_params.py
+-- training scripts/
|   +-- model_runs_celer.py
|   +-- model_runs_celer_subj.py
|   +-- model_runs_copco.py
|   +-- model_runs_copco_subj.py
+-- utils/
|   +-- utils_2.py
+-- examples/
|  +-- config.yaml
|  +-- use_off_the_shelf_model.ipynb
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
## Use off the shelf model:
An example is available in the [`examples`](examples) directory. To run the model on another language or population split adjust the configuration accordingly, also modify the model configuration of the selected checkpoint.

## Training Scripts

Use the script matching the dataset and evaluation setting:

| Dataset | Setting | Script |
| --- | --- | --- |
| CELER | New text | `training scripts/model_runs_celer.py` |
| CELER | New reader | `training scripts/model_runs_celer_subj.py` |
| CopCo | New text | `training scripts/model_runs_copco.py` |
| CopCo | New reader | `training scripts/model_runs_copco_subj.py` |

All training arguments are listed below.

| Argument | Accepted values and purpose                                                                                                                                                                   |
| --- |-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--test_mode` | `text` or `subject`. Use `text` with the new-text scripts and `subject` with the new-reader scripts. Defaults to the setting associated with each script.                                     |
| `--atten_type` | Attention type: `global`, `local`, or `local-g`. Default: `local-g`.                                                                                                                          |
| `--save_data_folder` | Directory in which checkpoints, results, and generated scanpaths are saved. This must be supplied for CELER and the new-reader CopCo script; the CopCo new-text default is `./results/CopCo`. |
| `--scanpath_gen_flag` | `1` generates and saves scanpaths; `0` disables scanpath generation. Default: `1`.                                                                                                            |
| `--max_pred_len` | Maximum generated scanpath length. Default: `150` for CELER new text and `120` for CopCo.                                                                                                     |
| `--more` | Routing configuration: `more_hard`, `more_soft`, `more_hard_shared`, or `more_soft_shared`.                                                                                                   |
| `--group_embedding_baseline` | Train Eyettention with a learned reader-group embedding instead of MoRe. This is a flag and takes no value.                                                                                   |
| `--decoder` | Enable routing in the decoder. This is a flag and takes no value.                                                                                                                             |
| `--query` | Enable routing in the query layers. This is a flag and takes no value. Use both `--query --decoder` for the full-routing model.                                                               |
| `--group_split` | Reader grouping used by the router; supported values are listed below.                                                                                                                        |
| `--train_population` | Reader population used for training; supported values are listed below.                                                                                                                       |
| `--test_population` | Reader population used for testing and scanpath generation; supported values are listed below. Use `all` for new-reader evaluation, where readers are selected by the held-out fold.          |
| `--model_variant` | `full` for the original parameter count or `reduced` for the parameter-matched model. Default: `full`.                                                                                        |
| `--gpu` | CUDA device index. Default: `1`; CPU is used when CUDA is unavailable.                                                                                                                        |

Routing is controlled by the two flags `--query` and `--decoder`: use only `--query` for query routing, only `--decoder` for decoder routing, or both for full routing.

Supported population configurations:

| Dataset | `--group_split` | Groups | `--train_population` | `--test_population`                    |
| --- | --- | --- | --- |----------------------------------------|
| CELER | `L1_L2` | L1 and all L2 readers | `all` | `all`, `L1`, `L2`                      |
| CELER | `L1_L2h_L2l` | L1, high-proficiency L2, and low-proficiency L2 readers | `all` | `all`, `L1`, `L2`, `L2_high`, `L2_low` |
| CopCo | `L1_dysl_L2` | L1 without dyslexia, L1 with dyslexia, and L2 | `all` | `all`, `L1`, `dyslexic`, `L2`          |
| CopCo | `dyslexic` | L1 without and with dyslexia | `L1, dyslexic` | `all`, `L1`, `dyslexic`                |
| CopCo | `L1_dysl_sev_dysl_nsev` | L1 without dyslexia, severe dyslexia, and less severe dyslexia | `L1, dysl_sev, dysl_nsev` | `all, L1, dysl_sev, dysl_nsev`         |
| CopCo | `L1` | L1 without dyslexia and L2 | `non-dyslexic` | `all`, `L1`, `L2`                      |

The CopCo new-reader script also accepts `L1`, `L2`, `dyslexic`, `dysl`, or `dys` as `--train_population` values for population-specific runs. Values containing commas and spaces must be quoted on the command line.

Example: train the full-size CELER new-text model with soft shared routing in both the query and decoder for the L1/L2-high/L2-low split:

```bash
python "training scripts/model_runs_celer.py" \
  --test_mode text \
  --atten_type local-g \
  --save_data_folder results/CELER_text/soft_shared/L1_L2h_L2l \
  --scanpath_gen_flag 1 \
  --max_pred_len 150 \
  --more more_soft_shared \
  --query \
  --decoder \
  --group_split L1_L2h_L2l \
  --train_population all \
  --test_population all \
  --model_variant full \
  --gpu 0
```

## Evaluation Scripts

Use `evaluation scripts/test_models.py` to evaluate saved checkpoints and write population-level summaries.

All evaluation arguments are listed below.

| Argument | Accepted values and purpose |
| --- | --- |
| `--test_mode` | Required. `text` for new-text evaluation or `subject` for new-reader evaluation. |
| `--dataset` | Required. `celer` or `copco`. |
| `--model_variant` | `full` or `reduced`. Default: `full`. It must match the checkpoint architecture. |
| `--gpu` | CUDA device index used for a single evaluation process. Default: `0`. |
| `--gpus` | Optional comma-separated CUDA device indices, for example `0,1,2,3`, used to distribute evaluation configurations. |
| `--base_folder` | Required. Root directory containing the checkpoints and their split subdirectories. |
| `--test_populations` | Optional comma-separated population filter. CELER supports `all`, `L1`, `L2`, `L2_high`, and `L2_low`; CopCo supports values determined by the selected split, including `all`, `L1`, `L2`, `dyslexic`, `dysl_sev`, and `dysl_nsev`. |
| `--more` | Comma-separated selection from `baseline`, `hard`, `hard_shared`, `soft`, and `soft_shared`; also accepts `all` or `none`. Default: `all`. |
| `--include_group_embedding_baseline` | Include the Eyettention reader-group embedding baseline. This is a flag and takes no value. It requires `--model_variant full`. |
| `--routings` | Comma-separated selection from `query`, `decoder`, and `full`; also accepts `all`. Default: `all`. |
| `--splits` | Comma-separated split selection or `all`. CELER: `l1_l2`, `l1_l2h_l2l`. CopCo: `all`, `l1_dysl`, `l1_l2`, `l1_dysl_sev_dysl_nsev`. Default: `all`. |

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

## Model Weights

Model checkpoints are released together with this repository, please see Release section.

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

# Citation

```bibtex
@inproceedings{bondar-eacl-more,
  author    = {Bondar, Anna and Reich, David Robert and J{\"a}ger, Lena Ann},
  title     = {{Mixture-of-Readers (MoRe)}: Enabling Scanpath Generation for Different Reader Groups},
  booktitle = {accepted to Findings of the Association for Computational Linguistics: EACL 2027},
  year      = {2027},
  publisher = {Association for Computational Linguistics},
}
```
