# Data

The raw CICIoT2023 files are too large for GitHub, so they are not in this repository.

## What is included

- `sample_small.csv`: 4,000 flows (50% Benign, 50% Attack) with 39 features and a `label` column (-1 = Benign, +1 = Attack). It is enough to run the Streamlit app.

## Getting the full data

1. Open the CICIoT2023 page of the Canadian Institute for Cybersecurity: https://www.unb.ca/cic/datasets/iotdataset-2023.html
2. Follow the download link and fill in the short form.
3. Open the **CSV** folder (not PCAP) and download these files:
   - `BenignTraffic1.pcap.csv`
   - `Backdoor_Malware.pcap.csv`
   - `DDoS-ICMP_Flood12.pcap.csv`
   - `DNS_Spoofing.pcap.csv`
   - `DoS-UDP_Flood1.pcap.csv`
   - `Mirai-greeth_flood12.pcap.csv`
   - `Recon-PortScan.pcap.csv`
4. Put them in `data/raw/`.
5. From the project root, run `python src/data_loader.py`. It builds `data/sample.csv` (89,760 balanced flows).

Any file whose name starts with `Benign` is labelled Benign (-1). Every other file is labelled Attack (+1).