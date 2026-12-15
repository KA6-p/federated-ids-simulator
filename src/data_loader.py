"""
data_loader.py
Loads the raw CICIoT2023 CSV files, builds the Benign/Attack label,
cleans the data, balances the classes, and saves one sample file.
"""
from pathlib import Path
import numpy as np
import pandas as pd


class DataLoader:
    def __init__(self, raw_dir="data/raw", per_class=50_000, seed=42):
        self.raw_dir = Path(raw_dir)
        self.per_class = per_class      # max rows kept for each class
        self.seed = seed

    def load_raw(self):
        """Read every CSV in raw_dir. The label comes from the file name:
        files starting with 'Benign' -> -1 (Benign), everything else -> +1 (Attack)."""
        frames = []
        for f in sorted(self.raw_dir.glob("*.csv")):
            df = pd.read_csv(f)
            df["label"] = -1 if f.name.startswith("Benign") else 1
            df["source_file"] = f.name   # kept only for checking, dropped later
            frames.append(df)
            print(f"loaded {f.name}: {len(df)} rows")
        return pd.concat(frames, ignore_index=True)

    def clean(self, df):
        """Remove inf, missing values and duplicate rows."""
        before = len(df)
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        df = df.drop_duplicates()
        print(f"cleaning: {before} -> {len(df)} rows")
        return df

    def balance(self, df):
        """Equal share from each attack file, then match Benign to the attack count."""
        benign = df[df["label"] == -1]
        attack = df[df["label"] == 1]

        n = min(self.per_class, len(benign), len(attack))
        files = attack["source_file"].unique()
        quota = n // len(files)       # small files just give everything they have

        parts = [g.sample(min(len(g), quota), random_state=self.seed)
                 for _, g in attack.groupby("source_file")]
        attack = pd.concat(parts)
        benign = benign.sample(len(attack), random_state=self.seed)

        out = pd.concat([benign, attack])
        return out.sample(frac=1, random_state=self.seed).reset_index(drop=True)

    def build_sample(self, out_path="data/sample.csv"):
        df = self.clean(self.load_raw())
        print("\nAttack rows per source file after cleaning:")
        print(df[df["label"] == 1]["source_file"].value_counts())
        df = self.balance(df).drop(columns=["source_file"])
        df.to_csv(out_path, index=False)
        return df


if __name__ == "__main__":
    sample = DataLoader().build_sample()
    print("\nFinal shape:", sample.shape)
    print("Class counts (-1 = Benign, +1 = Attack):")
    print(sample["label"].value_counts())
    print("\nSample row (needed for the report):")
    print(sample.iloc[0].to_string())