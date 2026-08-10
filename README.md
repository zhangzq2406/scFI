# scFI

**scFI: dropout-aware conditional flow matching for single-cell RNA-seq imputation**

scFI is a two-stage framework for scRNA-seq imputation. It first identifies candidate technical dropout zeros and then applies conditional flow matching only to the selected entries. Observed nonzero values and unselected zeros are kept unchanged during inference.

scFI provides two dropout-detection strategies:

- **scFI-CTD**: group-aware detection using cell-type or other cell-group labels.
- **scFI-MMD**: distribution-based detection using a Gamma-Normal mixture model; cell-type labels are not required.

## Installation

Python 3.11 is recommended.

```bash
conda create -n scfi python=3.11 -y
conda activate scfi
```

Install PyTorch for your CPU/CUDA environment, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Input

scFI takes an **AnnData (`.h5ad`)** file as input.

Requirements:

- rows: cells
- columns: genes
- expression values: non-negative counts
- counts stored in either `adata.X` or an `adata.layers[...]` layer

Example:

```python
import anndata as ad

adata = ad.AnnData(X=count_matrix)
adata.write_h5ad("input.h5ad")
```

If counts are stored in a layer:

```python
adata.layers["counts"] = count_matrix
adata.write_h5ad("input.h5ad")
```

For **scFI-CTD**, a group annotation can be provided in `adata.obs`, for example:

```python
adata.obs["cell_type"] = cell_type_labels
```

If no group labels are available, leave `cell_type_key` empty; scFI-MMD can still be used.

## Configuration

A single default configuration is provided:

```text
config/default.yaml
```

For a new dataset, normally only the following fields need to be changed:

```yaml
data:
  data_path: /path/to/input.h5ad
  layer: ""              # "" uses adata.X; e.g. "counts" uses adata.layers["counts"]
  cell_type_key: ""      # optional, e.g. "cell_type" for scFI-CTD
```

The remaining parameters can usually be kept at their default values.

## Run

```bash
python main.py config/default.yaml
```

or simply:

```bash
python main.py
```

To select a GPU:

```bash
CUDA_VISIBLE_DEVICES=0 python main.py
```

## Output

Results are saved under:

```text
results/<timestamp>_scfi_run/
```

The run directory contains Stage-1 dropout masks/posteriors, trained Stage-2 models, logs, and imputed matrices.

The main imputed outputs include:

```text
imputed_normalized.npy
imputed_countscale.npy
imputed.npy
```

`imputed_countscale.npy` contains the final count-scale imputed matrix with the same cell-by-gene shape as the input.

## Repository structure

```text
scFI/
├── main.py
├── config/
│   └── default.yaml
├── src/
├── requirements.txt
├── environment.yml
├── CITATION.cff
└── README.md
```

## Citation

If you use scFI, please cite:

> Zhang Z, Lin Y, Zhu Y, Wei L. **scFI: dropout-aware conditional flow matching for single-cell RNA-seq imputation.** Manuscript under review.

Citation information will be updated after publication. Metadata are provided in `CITATION.cff`.


## Contact

**Leyi Wei**  
Faculty of Applied Sciences, Macao Polytechnic University, Macao, China  
Email: weileyi@mpu.edu.mo
