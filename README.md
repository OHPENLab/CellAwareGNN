# CellAwareGNN

CellAwareGNN (TxGNN) is a graph neural network-based framework for drug repurposing, leveraging cell-specific data and diverse knowledge graphs.

## Directory Structure

```text
CellAwareGNN/
├── setup.py            # Installation script
├── requirements.txt    # Dependencies
├── txgnn/              # Core source package
│   ├── TxGNN.py        # Main model class
│   ├── TxData.py       # Data processing class
│   └── ...
└── scripts/            # Training and evaluation scripts
    ├── train_pkg.py        # Train on Original KG (PKG)
    ├── train_pkg_u.py      # Train on Updated KG (PKG-U)
    └── train_scprimekg.py  # Train on scPrimeKG (PKG-U-K)
```

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/CellAwareGNN.git
    cd CellAwareGNN
    ```

2.  **Install dependencies:**
    It is recommended to use a virtual environment. You can create the environment using the provided `environment.yml` file:
    ```bash
    conda env create -f environment.yml
    conda activate CellAwareGNN
    pip install -e .
    ```

## Usage

### 1. Data Preparation
Ensure you have your Knowledge Graph data (csv files) and split data ready.
You may need to populate the `txgnn/data_splits/` folder with necessary resource files if they are not already present (e.g., `HumanDO.obo`).

### 2. Training Models
We provide three main training scripts corresponding to different KG versions.

#### A. Train on PKG (Original KG)
```bash
python scripts/train_pkg.py \
    --data_path /path/to/kg_original/ \
    --output_path /path/to/output/ \
    --seeds 1 2 3 4 5
```

#### B. Train on PKG-U (Updated KG)
Requires the test set exported from PKG training (for fair comparison).
```bash
python scripts/train_pkg_u.py \
    --data_path /path/to/updated_kg/ \
    --test_set_path_format "/path/to/kg_original_output/disease_stratified_{seed}/test_edges_nodeid.csv" \
    --output_path /path/to/output/ \
    --seeds 1 2 3 4 5
```

#### C. Train on scPrimeKG (PKG-U + scE-QTL)
```bash
python scripts/train_scprimekg.py \
    --data_path /path/to/scPrimeKG/ \
    --test_set_path_format "/path/to/kg_original_output/disease_stratified_{seed}/test_edges_nodeid.csv" \
    --output_path /path/to/output/ \
    --seeds 1 2 3 4 5
```

## Arguments
Common arguments for all scripts:
- `--data_path`: Path to the input KG directory.
- `--output_path`: Directory to save models and results.
- `--seeds`: List of random seeds to run (default: 1 2 3 4 5).
- `--epochs`: Number of finetuning epochs (default: 500).
- `--device`: Device to use (e.g., `cuda:0` or `cpu`).
- `--model_name`: Name of the model (default: `TxGNN`).
