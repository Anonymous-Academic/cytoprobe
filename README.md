# CytoProbe

### Environment

This source code was tested in the following environment:

    Python 3.8.19
    PyTorch: 1.11.0+cu113
    Torchvision: 0.12.0+cu113
    Timm: 1.0.7
    NumPy
    Pandas
    scikit-learn
    Pillow

### Dataset

Download the DSCC and SIPaKMeD datasets and organize the data folder as follows:

```
datasets
├── DSCC
│   └── splited
│       └── seed_0_5fold
│           ├── 0
│           │   ├── train
│           │   │   ├── ASC
│           │   │   ├── NORMAL
│           │   │   └── SIL
│           │   └── validation
│           │       ├── ASC
│           │       ├── NORMAL
│           │       └── SIL
│           ├── 1
│           │   ├── train
│           │   └── validation
│           └── ...
└── SIP
    └── splited
        └── seed_0_5fold
            ├── 0
            │   ├── train
            │   │   ├── im_Dyskeratotic
            │   │   ├── im_Koilocytotic
            │   │   ├── im_Metaplastic
            │   │   ├── im_Parabasal
            │   │   └── im_Superficial-Intermediate
            │   └── validation
            │       ├── im_Dyskeratotic
            │       ├── im_Koilocytotic
            │       ├── im_Metaplastic
            │       ├── im_Parabasal
            │       └── im_Superficial-Intermediate
            ├── 1
            │   ├── train
            │   └── validation
            └── ...
```

Each fold should follow the standard `ImageFolder` format used by Torchvision. The default dataset root is:

```
datasets
```

To use another location, pass:

```
--data_root /path/to/datasets
```

### Running the Code

This repository provides a single script for reproducing the ResNet-18 experiments reported in the paper tables:

```
run_cytoprobe_resnet18_paper_tables.py
```

The script runs the following experiments:

* clean classification
* concept alignment
* class-wise concept activation profiles
* concept intervention
* limited-budget label auditing
* ablation study

It does not generate visualization files and does not require any auxiliary Python scripts.

### Smoke Test

Before running the full experiments, use the smoke test to check the dataset structure and the training pipeline:

```
python run_cytoprobe_resnet18_paper_tables.py --smoke
```

### Full Reproduction

To run the full 5-fold ResNet-18 experiments:

```
python run_cytoprobe_resnet18_paper_tables.py
```

To run a single fold, for example fold 0:

```
python run_cytoprobe_resnet18_paper_tables.py --folds 0
```

To specify a custom output directory:

```
python run_cytoprobe_resnet18_paper_tables.py \
    --output_root outputs_cytoprobe_resnet18_paper_tables
```

### Outputs

All results are saved under:

```
outputs_cytoprobe_resnet18_paper_tables
```

The main table files are saved in:

```
outputs_cytoprobe_resnet18_paper_tables/tables
```

The expected output files include:

```
clean_summary.csv
concept_alignment_summary.csv
activation_profiles_summary.csv
intervention_summary.csv
label_auditing_summary.csv
ablation_summary.csv
```

Intermediate training outputs and model checkpoints are saved under the same output root.

