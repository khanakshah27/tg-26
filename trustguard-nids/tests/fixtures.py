"""Small fabricated CIC-IDS2017- and UNSW-NB15-shaped frames built from the synthetic generator (tests only)."""
import numpy as np
import pandas as pd

from trustguard.config import CLASSES
from trustguard.data.synthetic import SyntheticStream

CIC_LABEL = {"Benign": "BENIGN", "DoS": "DoS Hulk", "DDoS": "DDoS", "PortScan": "PortScan", "BruteForce": "SSH-Patator",
             "WebExploit": "Web Attack � Brute Force", "Botnet": "Bot"}
UNSW_LABEL = {"Benign": "Normal", "DoS": "DoS", "DDoS": "DoS", "PortScan": "Reconnaissance", "BruteForce": "Exploits",
              "WebExploit": "Fuzzers", "Botnet": "Backdoor"}


def fake_cic(n=600, seed=0, s=0.0, dirty=True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X, y = SyntheticStream().sample(n, s, rng)
    df = pd.DataFrame({
        " Destination Port": rng.integers(1, 65535, n), " Flow Duration": X[:, 0] * 1e6, " Total Fwd Packets": X[:, 1],
        " Total Backward Packets": X[:, 2], "Total Length of Fwd Packets": X[:, 3], " Total Length of Bwd Packets": X[:, 4],
        " Fwd Packet Length Mean": X[:, 5], " Bwd Packet Length Mean": X[:, 6], "Flow Bytes/s": X[:, 7], " Flow Packets/s": X[:, 8],
        " Fwd IAT Mean": X[:, 9] * 1e6, " Bwd IAT Mean": X[:, 10] * 1e6, "Init_Win_bytes_forward": X[:, 11],
        " Init_Win_bytes_backward": X[:, 12], " Fwd Header Length": X[:, 1] * 20, " Fwd Header Length.1": X[:, 1] * 20,
        " Const Col": 0.0, " Label": [CIC_LABEL[CLASSES[i]] for i in y]})
    if dirty:
        df.loc[3, "Flow Bytes/s"] = np.inf
        df.loc[4, " Flow Packets/s"] = np.nan
        df.loc[5, " Flow Duration"] = -5
        df.loc[6, " Label"] = "Heartbleed"
        df.loc[7, "Init_Win_bytes_forward"] = -1
        df = pd.concat([df, df.iloc[[10, 11]]], ignore_index=True)      # exact duplicates
    return df


def fake_unsw(n=600, seed=0, s=0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X, y = SyntheticStream().sample(n, s, rng)
    return pd.DataFrame({"id": np.arange(n), "dur": X[:, 0], "spkts": X[:, 1], "dpkts": X[:, 2], "sbytes": X[:, 3], "dbytes": X[:, 4],
                         "smean": X[:, 5], "dmean": X[:, 6], "sinpkt": X[:, 9] * 1000, "dinpkt": X[:, 10] * 1000, "swin": X[:, 11],
                         "dwin": X[:, 12], "sport": rng.integers(1, 65535, n), "attack_cat": [UNSW_LABEL[CLASSES[i]] for i in y],
                         "label": (y != 0).astype(int)})
