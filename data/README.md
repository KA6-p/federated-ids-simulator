# Federated Intrusion Detection Simulator


A Streamlit app that simulates **federated learning for IoT intrusion detection**. The training data is split across several "clients" that never share raw data. Each client trains a small neural network (a multi-layer perceptron, MLP) locally, and the server averages their weights (**FedAvg**) over several rounds. The result is compared against a single MLP trained on all the data together.

## What the app does

- The user picks the **number of clients**, the **number of rounds**, the local epochs, an **IID or Non-IID** data split and a seed.
- The app shows the **accuracy curve** per round (FedAvg vs centralized), the final **Accuracy / Precision / Recall / F1**, a **confusion matrix** and the amount of data each client holds.
- A second tab repeats the experiment for **5 seeds** and reports mean ± std.
- A third tab classifies a single network flow as **Benign** or **Attack** with the trained global model.

## Screenshots

### 1. Settings (sidebar)
![Settings sidebar](docs/screenshots/01_settings_sidebar.png)

### 2. Accuracy curve, FedAvg vs centralized
![Accuracy curve](docs/screenshots/02_accuracy_curve.png)

### 3. Final metrics table
![Metrics table](docs/screenshots/03_metrics_table.png)

### 4. Confusion matrix (FedAvg)
![Confusion matrix](docs/screenshots/04_confusion_matrix.png)

### 5. Data per client (Non-IID split)
![Data per client](docs/screenshots/05_client_split_noniid.png)

### 6. Compare 5 runs tab
![Compare 5 runs](docs/screenshots/06_compare_5_runs.png)

### 7. Try a flow tab (prediction)
![Try a flow](docs/screenshots/07_try_a_flow.png)

## How it works

```
 CICIoT2023 CSVs -> clean + balance -> train/test split (test set stays on the server)
                                              |
                       split training data across K clients (IID or Non-IID)
                                              |
        +------------------- repeat for R rounds ---------------------+
        | 1. server sends the global weights (w, b) to every client   |
        | 2. each client trains an MLP on its own private data  |
        | 3. clients send back only (w_k, b_k, n_k), never the data   |
        | 4. server averages:  w = sum(n_k / N * w_k)                 |
        | 5. global model is evaluated on the held-out test set       |
        +-------------------------------------------------------------+
                                              |
              compare with one MLP trained on all data together
```

- **Task:** binary classification, Benign (-1) vs Attack (+1).
- **Model:** a multi-layer perceptron written from scratch in NumPy: 39 inputs, two hidden layers (32 and 16 neurons, ReLU) and one sigmoid output, 1,825 parameters in total. It is trained with backpropagation on the binary cross-entropy loss (learning rate 0.05, mini-batches of 64, data shuffled every epoch). All weights are flattened into one vector, so the server can average them directly.
- **Federated scaling:** features are standardized without pooling the data. Each client shares only its row count, mean and variance, and the server combines them. The result matches a normal scaler fitted on all the data.
- **Non-IID split:** label-skewed Dirichlet partition. A smaller alpha gives more uneven clients.
- **Fair comparison:** the centralized model has the same architecture, the same starting weights and the same total number of epochs as the federated run (rounds x local epochs).

## Dataset

**CICIoT2023**, Canadian Institute for Cybersecurity (UNB): network traffic recorded from 105 IoT devices, with 33 attack types in 7 categories plus Benign traffic.

- Source: https://www.unb.ca/cic/datasets/iotdataset-2023.html
- This project uses 7 of the per-attack CSV files: `BenignTraffic1`, `Backdoor_Malware`, `DDoS-ICMP_Flood12`, `DNS_Spoofing`, `DoS-UDP_Flood1`, `Mirai-greeth_flood12` and `Recon-PortScan`.
- Each CSV has **39 numeric flow features**. The files have no label column, so the label is built from the file name (Benign file = -1, any other file = +1).
- Cleaning removes missing values, infinities and duplicates (1,004,297 rows down to 828,788).
- Balanced sample: **89,760 flows, 50% Benign and 50% Attack**, with an equal share taken from each attack file (smaller files give everything they have).
- Split: stratified 80/20 train/test (71,808 / 17,952 rows).

See [`data/README.md`](data/README.md) for download instructions.

Reference: Neto et al., "CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment", *Sensors*, 23(13), 5941, 2023.

## Results

Final-round test metrics, mean ± std over 5 seeds (5 clients, 10 rounds, 1 local epoch). Each seed changes the train/test split, the client partition and the shuffling.

| Method | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Centralized | **0.9035 ± 0.0016** | **0.9366 ± 0.0077** | **0.8657 ± 0.0080** | **0.8997 ± 0.0018** |
| FedAvg (IID) | 0.8924 ± 0.0025 | 0.9311 ± 0.0069 | 0.8477 ± 0.0053 | 0.8874 ± 0.0024 |
| FedAvg (Non-IID, alpha = 0.5) | 0.8779 ± 0.0131 | 0.9193 ± 0.0562 | 0.8354 ± 0.0666 | 0.8719 ± 0.0180 |

![Accuracy curves over 5 seeds](results/accuracy_curves.png)

**Reading the results**
- Centralized training is best, but only slightly: about 1.1 points of accuracy above FedAvg with IID data. The standard deviations are small, so the gap is consistent, and FedAvg recovers about 99% of the centralized accuracy without any raw data leaving the clients.
- Non-IID data is lower (about 1.5 points below IID) and much less stable, because clients with skewed data pull the global model in different directions.
- Compared with an earlier single-layer Perceptron (about 84-85% accuracy), the hidden layers raise accuracy by roughly 4 to 6 points.
- Precision is higher than recall for every method, so the model raises fewer false alarms than it misses attacks.

**Limitations**
- Only 6 of the 33 attack types are used, and clients are simulated on one machine.
- Layer sizes and the learning rate were fixed, not tuned.
- The results come from one balanced sample. Real traffic is heavily attack-dominated.

## Run it yourself

Requires Python 3.10 or newer.

```bash
git clone https://github.com/YOUR-USERNAME/federated-ids-simulator.git
cd federated-ids-simulator
pip install -r requirements.txt
streamlit run app.py
```

The repo includes `data/sample_small.csv` (4,000 flows), so the app runs without downloading anything. It automatically uses the full `data/sample.csv` when that file exists.

### Rebuild the full sample and re-run the experiments

1. Download the CSV files listed above into `data/raw/` (see `data/README.md`).
2. `python src/data_loader.py` creates `data/sample.csv`.
3. `python experiments/run_5_seeds.py` regenerates everything in `results/`.

## Project structure

```
federated-ids-simulator/
├── app.py                  # Streamlit app
├── src/
│   ├── data_loader.py      # load CSVs, build labels, clean, balance
│   ├── preprocessing.py    # train/test split, federated scaler
│   ├── partitioner.py      # IID and Non-IID client splits
│   ├── mlp.py              # multi-layer perceptron from scratch (NumPy)
│   ├── federated.py        # Client, Server (FedAvg), FederatedSimulator
│   ├── centralized.py      # centralized baseline
│   ├── evaluation.py       # accuracy, precision, recall, F1, confusion matrix
│   └── plots.py            # Matplotlib figures
├── experiments/run_5_seeds.py
├── data/                   # sample_small.csv, README.md
├── results/                # metrics CSVs and accuracy_curves.png
├── docs/screenshots/
├── requirements.txt
└── README.md
```

## Technologies

Python, NumPy, pandas, scikit-learn (metrics and train/test split only), Matplotlib, Streamlit, Git/GitHub.