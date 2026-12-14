# MEMS Gyroscope Denoising with Autoencoders

Deep learning models for removing noise from Micro-Electro-Mechanical System (MEMS) gyroscope data. The linear, 1D CNN and 2D CNN autoencoders were published in:

> K. S. Kamath, M. L. Nair, R. Chacko and P. E. Ameenudeen, **"Enhancing Micro Electro Mechanical System Gyroscope Data Precision Through Autoencoder-Based Denoising,"** *2024 IEEE International Conference on Contemporary Computing and Communications (InC4)*, 2024. [DOI: 10.1109/INC460750.2024.10649359](https://doi.org/10.1109/INC460750.2024.10649359)

The repository has two parts:

| Part | Models | Status |
|---|---|---|
| **Part 1: Published work** | Linear, 1D CNN and 2D CNN autoencoders | Results reported in the paper above |
| **Part 2: Additional experiments** | U-Net and U-Net + Empirical Mode Decomposition (EMD) | Developed separately, not part of the paper |

## Background

MEMS gyroscopes measure angular rate using the Coriolis effect. They are small, cheap and low-power, which makes them popular in navigation, robotics and aerospace, but their output contains random drift noise that reduces accuracy. An **autoencoder** learns to map noisy readings to clean ones: it compresses each window of the signal into a compact representation that keeps the underlying rate and discards the noise, then rebuilds a clean window from it.

## Data

The data was recorded from the z-axis gyroscope of an **Analog Devices ADIS16495-1** inertial measurement unit mounted on a single-axis rate table, sampled at 850 Hz, while the table was commanded to known rates (−0.4, −0.2, 0.0, 0.3 and 0.6 °/s). The dataset has 5,000 samples, cut into windows of 100 samples and split 80% / 10% / 10% into training, validation and test sets.

The data is **confidential and not included** in this repository. To run the notebooks, provide an Excel file `mems.xlsx` with two columns:

| Column  | Description |
|---------|-------------|
| `Value` | Noisy gyroscope reading (model input) |
| `Label` | True (commanded) angular rate (target) |

## Models

All models are trained with mean squared error (MSE) loss and the Adam optimizer, and the weights with the lowest validation loss are kept.

**Part 1: Published models**

| # | Model | Input shape | Description |
|---|---|---|---|
| 1 | Linear autoencoder | 100 | Fully connected: 100 → 128 → 64 → 12 → 16 → 12 → 64 → 128 → 100 |
| 2 | 1D CNN autoencoder | 1 × 100 | 1D convolutions (1 → 50 → 20 → 10 channels) with max pooling and dropout; transposed convolutions and upsampling |
| 3 | 2D CNN autoencoder | 1 × 10 × 10 | 2D convolutions (1 → 16 → 32 → 64 → 128 channels) with max pooling and dropout; transposed convolutions and max-unpooling |

**Part 2: Additional models**

| # | Model | Input shape | Description |
|---|---|---|---|
| 4 | U-Net | 1 × 10 × 10 | 2D U-Net with a skip connection from the encoder to the decoder |
| 5 | U-Net + EMD | 1 × 10 × 10 | The U-Net denoises the signal, then EMD removes the remaining high-frequency noise by keeping only the lowest-frequency components |

## Results

### Part 1: Published results (linear, 1D CNN and 2D CNN)

Results as reported in the paper, on 500 test samples.

**Standard deviation of the output** for each true rate (lower means less noise):

| True rate (°/s) | Noisy input | Linear AE | 1D CNN AE | 2D CNN AE |
|---:|---:|---:|---:|---:|
| −0.4 | 0.0517 | **0.0012** | 0.0075 | 0.0106 |
| −0.2 | 0.0620 | **0.0024** | 0.0191 | 0.0078 |
| 0.0 | 0.0503 | 0.0105 | 0.0083 | **0.0047** |
| 0.3 | 0.0416 | **0.0086** | 0.0103 | 0.0094 |
| 0.6 | 0.0504 | **0.0012** | 0.0101 | 0.0129 |

**Peak signal-to-noise ratio (PSNR)** on the test data (higher is better):

| Model | Noisy input | Denoised output |
|---|---:|---:|
| 1D CNN AE | 16.34 dB | **28.96 dB** |
| 2D CNN AE | 16.34 dB | 24.42 dB |

**Computational cost** for denoising the test samples:

| Model | Time (s) | Memory (kB) |
|---|---:|---:|
| Linear AE | 0.0576 | **6.781** |
| 1D CNN AE | **0.0383** | 6.936 |
| 2D CNN AE | 0.0509 | 8.572 |

Key findings:
- All three autoencoders reduced the noise at every rate. The **linear autoencoder** gave the lowest standard deviation at most rates, for example from 0.0517 to 0.0012 at −0.4 °/s, suggesting that a simple model suits this data's simple structure.
- The **1D CNN** achieved the highest PSNR, improving it from 16.34 dB to 28.96 dB.
- The paper also compared the linear autoencoder with the **Kalman filter, PCA and EMD**: the autoencoder gave a lower standard deviation than all three at every rate, while using less memory.

Example output of the linear autoencoder on test data, with the noisy input, the true rate and the denoised (filtered) output:

![Linear autoencoder output](images/linear_ae_denoised.png)

### Part 2: Additional experiments (U-Net and U-Net + EMD)

These models were developed separately from the paper and are not part of its quantitative comparison. The plots show example outputs on test data: the noisy input, the true rate and the denoised output.

| U-Net | U-Net + EMD |
|---|---|
| ![U-Net output](images/unet_denoised.png) | ![U-Net + EMD output](images/unet_emd_denoised.png) |

Both models follow the true rate closely at every level. The U-Net + EMD output is slightly smoother, because EMD removes some of the high-frequency fluctuation left by the U-Net.

**Comparison of standard deviation.** In a separate run, the standard deviation of each method's output was compared at every rate, including the classical PCA and EMD methods as baselines:

![Standard deviation comparison](images/std_comparison.png)

- The U-Net and U-Net + EMD reduced the noise far more than PCA or EMD at every rate.
- Compared with the linear autoencoder, the U-Net models did better at 0.0 and 0.3 °/s, where the linear autoencoder was weakest, while the linear autoencoder remained best at −0.4 and 0.6 °/s.
- U-Net + EMD gave the lowest standard deviation of all methods at 0.0 °/s.

This comparison comes from a different run from the paper's tables, so its values differ slightly from those in Part 1. The PCA and EMD baselines are not included as notebooks in this repository.

## Repository structure

```
├── 01_linear_autoencoder.ipynb      # Part 1 (paper)
├── 02_cnn1d_autoencoder.ipynb       # Part 1 (paper)
├── 03_cnn2d_autoencoder.ipynb       # Part 1 (paper)
├── 04_unet.ipynb                    # Part 2 (additional)
├── 05_unet_emd_hybrid.ipynb         # Part 2 (additional)
├── images/                          # result figures used in this README
└── README.md
```

The notebooks are cleaned versions of the original code. They share a common data pipeline (the same split and seed in every notebook, and the best model chosen by validation loss) and report RMSE, MAE, PSNR and standard deviation. Because of these changes, rerunning them gives results close to, but not exactly the same as, those reported in the paper.

## Getting started

```bash
pip install torch numpy pandas scikit-learn matplotlib openpyxl EMD-signal
```

1. Place your data file `mems.xlsx` in the same folder as the notebooks.
2. Open any notebook in Jupyter or Google Colab and run all cells from top to bottom.

`EMD-signal` (which provides `PyEMD`) is needed only for the U-Net + EMD notebook.

## Authors

- **K. Sathvik Kamath**, College of Engineering Trivandrum
- **M. Lekshmi Nair**, College of Engineering Trivandrum: [GitHub](https://github.com/your-username) · [LinkedIn](https://www.linkedin.com/in/your-profile)
- **Rinu Chacko**, ISRO Inertial Systems Unit
- **Ameenudeen P. E.**, College of Engineering Trivandrum

## Tech stack

Python · PyTorch · PyEMD · NumPy · pandas · scikit-learn · Matplotlib
