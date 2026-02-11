# BSD

A public framework for Bidirectional Spike-based Distillation (BSD).

## Related paper

- Biologically Plausible Learning via Bidirectional Spike-Based Distillation, [ICLR 2026],

  (https://arxiv.org/abs/2509.20284)

## Installation

To install BSD in a new conda environment:

```
conda create -n BSD python=[3.8, 3.9, 3.10]
conda activate BSD
git clone https://github.com/alden199/Bidirectional-Spike-Based-Distillation
cd Bidirectional-Spike-Based-Distillation
pip install -r requirements.txt
```

## Training

Taking the MLP_Model running on the MNIST dataset with default configuration as an example:

```
python main_spiking_bsd_train_mlp.py
```

Taking the CNN_Model running on the CIFAR10 dataset with default configuration as an example:

```
python main_spiking_bsd_train_cnn.py
```

Taking the RNN_Model running on the pems-bay dataset with default configuration as an example:

```
python main_spiking_bsd_rnn_train.py
```

Taking the autoencoder running on the MNIST dataset with default configuration as an example:

```
python main_spiking_bsd_train_autoencoder.py
```

To use a custom configuration for training, modify any template in the `yaml/` folder and specify it using the `--yaml` flag (e.g., `python main_spiking_bsd_train_cnn.py --yaml yaml/custom_config.yaml`）

## Datasets

### Image Classification Datasets

The MNIST, FashionMNIST, CIFAR-10, CIFAR-100, SVHN, and STL-10 datasets are provided through `torchvision.datasets` and can be automatically downloaded and loaded via the corresponding interfaces in the `dataset/dataloaders.py` and `dataset/dataloaders_mlp.py` files. Simply set `download=True` in the configuration to enable automatic downloading, and specify the data storage path (default: `./data`) to use them.

### Time-Series Datasets

For RNN-based tasks, the framework supports multiple time-series datasets managed through `dataset/dataloaders_rnn.py`:

- **Electricity**: Load forecasting dataset. The data should be provided as a CSV file (default path: `./data/electricity.csv`). The dataset can be obtained from [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/ElectricityLoadDiagrams20112014) or [Kaggle](https://www.kaggle.com/).

- **METR-LA and PEMS-BAY**: Traffic forecasting datasets. These datasets should be in HDF5 format (`.h5` files) and placed in the `./data` directory. They can be obtained from the [Google Drive repository](https://drive.google.com/drive/folders/10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX) or [DCRNN GitHub repository](https://github.com/liyaguang/DCRNN).

- **Harry Potter**: Text generation dataset using the Harry Potter corpus. The text file should be placed at `./data/harrypotter.txt` and encoded in GBK format. This dataset is used for character-level text prediction tasks.

All time-series data processing, including normalization and sequence generation, is handled automatically by the `TimeSeriesDataset` class. Configuration parameters such as `seq_len` (sequence length) and `max_days_per_user` (data size limit) can be specified in the YAML configuration files.

### Autoencoder Reconstruction Datasets

For autoencoder training (`main_spiking_bsd_train_autoencoder.py`), the same image datasets (MNIST, FashionMNIST, CIFAR-10, etc.) are used but configured for unsupervised reconstruction tasks. Data augmentation can be controlled via the `use_augment` and `augment_magnitude` parameters in the YAML configuration.

### Folder Structure

The recommended data folder structure for this project is:

```
BSD/
├── data/
│   ├── MNIST/
│   ├── FashionMNIST/
└── ...
├── dataset/
│   ├── dataloaders.py
│   ├── dataloaders_mlp.py
│   ├── dataloaders_rnn.py
│   └── transforms.py
└── ...
```

### Acknowledge

This work is inspired by Counter-Current Learning [NeurIPS 2024] (https://github.com/IandRover/CCL-NeurIPS24) and Dendritic-Localized Learning [ICML 2025] (https://github.com/Lvchangze/Dendritic-Localized-Learning).
We sincerely thank the authors for their initial contributions and for making their work publicly available.

