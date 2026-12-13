# Predicting energy not served after pole failures with graph neural networks

CS 545 final project, Colorado State University, Fall 2026.
Shashwot Shrestha and Rachana Subedi.

The report is the notebook `notebook/GNN_ENS_Final_Project.ipynb`.

## Run the notebook

1. Unzip the folder and open a terminal in it (the folder that contains `src`, `configs` and `results`).
2. Create an environment and install the packages.

   ```bash
   python -m venv .venv
   source .venv/bin/activate          # on Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. Start Jupyter and open `notebook/GNN_ENS_Final_Project.ipynb`.

   ```bash
   jupyter notebook
   ```

4. Choose Kernel, then Restart & Run All.

The notebook only reads saved results (dataset, trained weights, metrics and figures), so it runs in a few
seconds on a CPU. No GPU and no retraining are needed. A copy with all outputs is also provided as
`GNN_ENS_Final_Project.html`, which opens in any browser.

## Folder contents

| Folder | What it holds |
|---|---|
| `notebook/` | The report notebook |
| `src/` | Dataset class and models, imported by the notebook and the scripts |
| `configs/default.yaml` | All settings (seed, model sizes, training recipe) |
| `data/` | IEEE 9500 graph, poles, load and PV profiles, scenarios, labels and the dataset stores |
| `results/` | Trained models (`results/reduced/runs/*/model.pt`), metrics, tables and figures |
| `scripts/` | The full pipeline, to rebuild everything from the raw data |

## Rebuild from scratch (optional)

The order of the scripts is listed in the appendix of the notebook. Training GINE for 1,000 epochs takes
about 20 minutes on a GPU and several hours on a CPU.
