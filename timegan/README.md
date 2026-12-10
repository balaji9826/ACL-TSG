# TimeGAN-PyTorch & ACL-TSG Modules

PyTorch 2 implementation of TimeGAN (Yoon et al., NeurIPS 2019) extended with the `acl_tsg` OHLCV validation, conflict analysis, deterministic least-squares repair, return-feature pipeline, and Phase 2–4.7 diagnostic suite.

For the full project report, experiment tables, limitations, and final research conclusions, see the top-level documentation:
- [Project README](../README.md)
- [Final Project Report](../docs/final/ACL-TSG_FINAL_PROJECT_REPORT.md)
- [Experiment Results](../docs/research/EXPERIMENT_RESULTS.md)
- [Limitations](../docs/research/LIMITATIONS.md)
- [Archived Initial Project Report](../docs/archive/PROJECT_REPORT.md)

## Attribution & References
- Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar, *"Time-series Generative Adversarial Networks,"* Neural Information Processing Systems (NeurIPS), 2019.
- Original Codebase: https://github.com/jsyoon0823/TimeGAN.git
- PyTorch 2 TimeGAN base (`haufjan`, MIT License, see [LICENSE](./LICENSE)).

### Dataset References
- Stock data (`data/stock_data.csv`): https://finance.yahoo.com/quote/GOOG/history?p=GOOG
- Energy data (`data/energy_data.csv`): http://archive.ics.uci.edu/ml/datasets/Appliances+energy+prediction

### Version Notes
Core runtime dependencies are pinned in [requirements.txt](./requirements.txt) (tested on `Python==3.11.9` with `torch==2.9.1`, `numpy==2.3.5`, `scipy==1.17.1`). Test/backend dependencies are in [requirements-dev.txt](./requirements-dev.txt).

Exact bitwise parity for Phases 4.1, 4.3, 4.5, and 4.7 requires `Python==3.14.0`, `torch==2.13.0+cpu`, and `numpy==2.5.0`.

### Usage
Run the standalone baseline CLI (defaults preserved; visualization signature mismatch in `metrics/visualization_metrics.py` fixed without altering `TimeGAN`):

```bash
python main_timegan.py --data=data/stock_data.csv --seq_len=24 --module=gru --hidden_dim=24 --num_layers=3 --epochs=10000 --batch_size=128 --metric_iteration=10 --learning_rate=1e-3
```

Run the ACL-TSG return-feature + deterministic repair pipeline:

```bash
python scripts/run_acl_tsg.py --input-csv data/stock_data.csv --seed 42 --sequence-length 8 --epochs 5 --hidden-dim 8 --num-layers 2 --batch-size 32
```

Run the test suite:

```bash
python -m pytest -q
```

### Upstream Notebook Reference Results (Stock Data, `timegan.ipynb`)
- **Discriminative Score:** `0.1589358799454298` (2000 iterations)
- **Predictive Score:** `0.039960835604986686` (5000 iterations)
