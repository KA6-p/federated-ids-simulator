"""
app.py  -  Federated Intrusion Detection Simulator (Streamlit)
Run from the project root:  streamlit run app.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import load_sample, split_train_test
from federated import FederatedSimulator
from centralized import CentralizedTrainer
from perceptron import Perceptron
from evaluation import compute_metrics, conf_matrix
from plots import accuracy_curves, confusion_fig, client_sizes_fig

st.set_page_config(page_title="Federated IDS Simulator", layout="wide")
LABEL_NAME = {-1: "Benign", 1: "Attack"}


@st.cache_data
def get_data():
    path = "data/sample.csv" if Path("data/sample.csv").exists() else "data/sample_small.csv"
    X, y, names = load_sample(path)
    return X, y, names, path


def fed_predict(sim, X_scaled):
    model = Perceptron(len(sim.server.w))
    model.set_weights(*sim.server.get_weights())
    return model.predict(X_scaled)


def run_once(X, y, n_clients, rounds, local_epochs, partition, alpha, seed):
    """One federated run + one centralized run with the same total epochs."""
    X_train, X_test, y_train, y_test = split_train_test(X, y, seed=seed)
    sim = FederatedSimulator(X_train, y_train, X_test, y_test, n_clients=n_clients,
                             partition=partition, alpha=alpha,
                             local_epochs=local_epochs, seed=seed)
    fed_hist = sim.run(rounds)
    cen = CentralizedTrainer(X_train, y_train, X_test, y_test, seed=seed)
    cen_all = cen.run(rounds * local_epochs)
    cen_hist = cen_all[local_epochs - 1::local_epochs]    # one point per round
    return sim, cen, fed_hist, cen_hist, X_test, y_test


# ------------------------------------------------------------------ sidebar
X, y, feature_names, data_path = get_data()
st.title("Federated Intrusion Detection Simulator")
st.caption(f"CICIoT2023 sample: {len(X):,} flows, {X.shape[1]} features "
           f"({data_path}). Each client trains a Perceptron; the server averages "
           "their weights (FedAvg).")

with st.sidebar:
    st.header("Settings")
    n_clients = st.slider("Number of clients", 2, 10, 5)
    rounds = st.slider("Rounds", 1, 30, 10)
    local_epochs = st.slider("Local epochs per round", 1, 5, 1)
    partition_label = st.radio("Data split", ["IID", "Non-IID"])
    partition = "iid" if partition_label == "IID" else "noniid"
    alpha = 0.5
    if partition == "noniid":
        alpha = st.slider("Non-IID strength (alpha, smaller = more skewed)",
                          0.1, 2.0, 0.5, 0.1)
    seed = st.number_input("Seed", 0, 9999, 0)

tab1, tab2, tab3 = st.tabs(["Simulator", "Compare 5 runs", "Try a flow"])

# ------------------------------------------------------------------ tab 1
with tab1:
    if st.button("Run simulation", type="primary"):
        with st.spinner("Training clients..."):
            sim, cen, fed_hist, cen_hist, X_test, y_test = run_once(
                X, y, n_clients, rounds, local_epochs, partition, alpha, int(seed))
        st.session_state["res"] = dict(
            sim=sim, cen=cen, fed_hist=fed_hist, cen_hist=cen_hist,
            X_test=X_test, y_test=y_test)

    res = st.session_state.get("res")
    if res is None:
        st.info("Choose settings in the sidebar and click **Run simulation**.")
    else:
        sim, cen = res["sim"], res["cen"]
        y_test = res["y_test"]
        fed_pred = fed_predict(sim, sim.X_test)
        cen_pred = cen.model.predict(cen.X_test)

        st.pyplot(accuracy_curves({"FedAvg": res["fed_hist"],
                                   "Centralized": res["cen_hist"]}))

        table = pd.DataFrame({"FedAvg": compute_metrics(y_test, fed_pred),
                              "Centralized": compute_metrics(y_test, cen_pred)}).T
        st.subheader("Final metrics (test set)")
        st.dataframe(table.round(4))

        c1, c2 = st.columns(2)
        with c1:
            st.pyplot(confusion_fig(conf_matrix(y_test, fed_pred),
                                    "FedAvg: confusion matrix"))
        with c2:
            st.pyplot(client_sizes_fig([c.n for c in sim.clients]))

# ------------------------------------------------------------------ tab 2
with tab2:
    st.write("Runs 5 seeds with the current sidebar settings and reports "
             "mean ± std of the final-round metrics.")
    if st.button("Run 5 seeds"):
        seeds = [0, 1, 2, 3, 4]
        bar = st.progress(0.0)
        hist = {"FedAvg": [], "Centralized": []}
        rows = []
        for i, s in enumerate(seeds):
            sim, cen, fh, ch, _, yt = run_once(X, y, n_clients, rounds, local_epochs,
                                               partition, alpha, s)
            hist["FedAvg"].append(fh)
            hist["Centralized"].append(ch)
            rows.append({"Method": "FedAvg",
                         **compute_metrics(yt, fed_predict(sim, sim.X_test))})
            rows.append({"Method": "Centralized",
                         **compute_metrics(yt, cen.model.predict(cen.X_test))})
            bar.progress((i + 1) / len(seeds))

        df = pd.DataFrame(rows)
        g = df.groupby("Method")[["Accuracy", "Precision", "Recall", "F1"]]
        summary = g.mean().round(4).astype(str) + " ± " + g.std().round(4).astype(str)

        left, right = st.columns(2)
        with left:
            st.pyplot(accuracy_curves(hist, "Test accuracy (mean ± std, 5 seeds)"))
        with right:
            st.subheader("Mean ± std (5 seeds)")
            st.dataframe(summary)

# ------------------------------------------------------------------ tab 3
with tab3:
    res = st.session_state.get("res")
    if res is None:
        st.info("Run a simulation in the first tab to train the global model.")
    else:
        sim, X_test, y_test = res["sim"], res["X_test"], res["y_test"]

        st.subheader("Random test flow")
        if st.button("Pick a random test flow"):
            st.session_state["flow_idx"] = int(np.random.randint(len(X_test)))
        if "flow_idx" in st.session_state:
            i = st.session_state["flow_idx"]
            pred = int(fed_predict(sim, sim.scaler.transform(X_test[i:i + 1]))[0])
            st.write(f"**True label:** {LABEL_NAME[int(y_test[i])]}    "
                     f"**Model prediction:** {LABEL_NAME[pred]}")
            st.dataframe(pd.DataFrame([X_test[i]], columns=feature_names).T
                         .rename(columns={0: "value"}))

        st.subheader("Or paste your own flow")
        txt = st.text_area(f"{X.shape[1]} comma-separated feature values "
                           "(same order as the dataset columns)")
        if st.button("Predict pasted flow") and txt.strip():
            try:
                vals = np.array([float(v) for v in txt.split(",")]).reshape(1, -1)
                if vals.shape[1] != X.shape[1]:
                    st.error(f"Expected {X.shape[1]} values, got {vals.shape[1]}.")
                else:
                    pred = int(fed_predict(sim, sim.scaler.transform(vals))[0])
                    st.success(f"Prediction: {LABEL_NAME[pred]}")
            except ValueError:
                st.error("Could not read the numbers. Use plain numbers separated by commas.")