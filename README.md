# Flow4SR

This is the official source code for the paper **"Behavior-Conditioned Flow Matching via Adaptive Vector Field for Generative Sequential Recommendation"** (*Expert Systems with Applications*, 2026, DOI: [10.1016/j.eswa.2026.134427](https://doi.org/10.1016/j.eswa.2026.134427)).

## Introduction

Generative sequential recommenders built on diffusion models suffer from uninformative Gaussian priors and complex stochastic trajectories, and recent flow-matching adaptations often sacrifice mathematical rigor through heuristic noise injection. Flow4SR addresses these issues by introducing **Behavior-Conditioned Flow Matching**, a deterministic, straight-path generation paradigm with two tailored designs:

- **Behavior-guided prior**: the starting point of generation is derived directly from historical interactions rather than random noise, strictly conditioning the process on user intent;
- **Adaptive vector field learning**: an AdaLN-Zero based mechanism dynamically modulates the flow dynamics according to user context.

Extensive experiments on six benchmarks demonstrate that Flow4SR significantly outperforms state-of-the-art baselines while achieving superior inference efficiency and robustness against data noise.

## Requirements

- Python >= 3.9
- PyTorch >= 2.0 (CUDA recommended)
- numpy, scipy, tqdm

## Dataset

Six datasets are included in `src/data/`: **LastFM**, **Beauty**, **Sports_and_Outdoors**, **Toys_and_Games**, **ML-1M**, and **Yelp**. Each data file is a text file where every line contains a user ID followed by the item IDs of the user's interaction sequence (space-separated). Scripts for downloading and building datasets from raw sources are provided in `src/data/process/`.

## Quick Start

### Training Flow4SR

```bash
cd src
bash scripts/run_flow4sr.sh
```

Or launch a training directly with your own settings:

```bash
python main.py  --data_name [DATASET] \
                --lr [LEARNING_RATE] \
                --lambda_ce [LAMBDA_CE] \
                --flow_dropout_prob [FLOW_DROPOUT] \
                --num_attention_heads [N_HEADS] \
                --train_name [LOG_NAME]
```

The recommended hyper-parameters for each dataset:

| Dataset | flow_dropout_prob | lambda_ce |
| ------- | ----------------- | --------- |
| LastFM  | 0.3                    | 0.8  |
| Beauty  | 0.1                    | 0.5  |
| Sports  | 0.5                    | 0.7  |
| Toys    | 0.5                    | 1.0  |
| ML-1M   | 0.5                    | 1.2  |
| Yelp    | 0.4                    | 0.5  |

Other recommended settings: `num_hidden_layers=4`, `num_attention_heads=4`, `adaln_blocks=4`, `euler_steps=5`, `batch_size=512`, `lr=0.0015`, `weight_decay=1e-4`. Logs and model checkpoints are saved under `src/output/`.

### Testing a pretrained model

```bash
cd src
python main.py --model_name Flow4SR --data_name lastfm \
  --do_eval --load_model <checkpoint_name>
```

### Training baselines

```bash
cd src
bash scripts/run_baseline.sh
```

This runs SASRec on LastFM as an example. To train other baselines, change `--model_name` to `Caser`, `GRU4Rec`, `BERT4Rec`, or `FMLPRec`; model-specific hyper-parameters can be found in `parse_args()` of `src/utils.py`.

## Citation

If you find this work useful for your research, please cite:

```bibtex
@article{zhou2026behavior,
  title={Behavior-Conditioned Flow Matching via Adaptive Vector Field for Generative Sequential Recommendation},
  author={Zhou, Jianing and Fan, Jiayi and Zhou, Wei and Wen, Junhao},
  journal={Expert Systems with Applications},
  pages={134427},
  year={2026},
  publisher={Elsevier}
}
```

## Acknowledgement

This repository is based on [BSARec](https://github.com/yehjin-shin/BSARec). Thanks for their open-source contributions.
