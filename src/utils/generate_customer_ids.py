"""
Augmentación sintética del dataset creditcard.csv.

El dataset original anonimiza los IDs de cliente por RGPD (variables V1-V28 son
componentes PCA). Este script regenera customer_ids sintéticos mediante KMeans
sobre el espacio PCA, preservando la distribución estadística original y
permitiendo construir secuencias temporales por cliente para el modelo LSTM.

Uso: python -m src.utils.generate_customer_ids
Salida: data/raw/creditcard_augmented.csv
"""

import os
import logging
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

INPUT_CSV = os.getenv("DATA_RAW", "data/raw/creditcard.csv")
OUTPUT_CSV = os.path.join(os.path.dirname(INPUT_CSV), "creditcard_augmented.csv")

RANDOM_STATE = 42
N_CLUSTERS = 300       # perfiles de comportamiento (tipos de cliente)
N_CUSTOMERS = 5000     # clientes sintéticos totales (~57 txn/cliente de media)

V_FEATURES = [f"V{i}" for i in range(1, 29)]


def main():
    log.info("Cargando dataset original...")
    df = pd.read_csv(INPUT_CSV)
    df = df.sort_values("Time").reset_index(drop=True)
    log.info("  %d transacciones | %d fraudes (%.3f%%)",
             len(df), df["Class"].sum(), df["Class"].mean() * 100)

    # KMeans sobre espacio PCA (V1-V28) para agrupar transacciones por perfil
    log.info("Clustering KMeans (n_clusters=%d)...", N_CLUSTERS)
    np.random.seed(RANDOM_STATE)
    km = KMeans(n_clusters=N_CLUSTERS, random_state=RANDOM_STATE, n_init=10)
    df["_cluster"] = km.fit_predict(df[V_FEATURES].values)

    # Asignar customer_ids dentro de cada cluster proporcional al tamaño
    log.info("Asignando customer_ids sintéticos...")
    customer_ids = np.zeros(len(df), dtype=int)
    global_id = 0

    for cluster_id, group in df.groupby("_cluster"):
        n_custs = max(1, round(len(group) / len(df) * N_CUSTOMERS))
        assignments = np.random.randint(0, n_custs, size=len(group))
        for pos, row_idx in enumerate(group.index):
            customer_ids[row_idx] = global_id + assignments[pos]
        global_id += n_custs

    df["customer_id"] = [f"C{cid:05d}" for cid in customer_ids]
    df = df.drop(columns=["_cluster"])

    # Número de secuencia de transacción por cliente (ordenado por Time)
    df["transaction_seq"] = df.groupby("customer_id").cumcount() + 1

    # Guardar
    df.to_csv(OUTPUT_CSV, index=False)

    # Estadísticas
    txn_per_cust = df.groupby("customer_id").size()
    fraud_custs = df[df["Class"] == 1]["customer_id"].nunique()
    total_custs = df["customer_id"].nunique()

    log.info("Clientes generados   : %d", total_custs)
    log.info("Txn/cliente          : media=%.1f | min=%d | max=%d",
             txn_per_cust.mean(), txn_per_cust.min(), txn_per_cust.max())
    log.info("Clientes con fraude  : %d (%.1f%%)", fraud_custs, fraud_custs / total_custs * 100)
    log.info("Guardado             : %s", OUTPUT_CSV)


if __name__ == "__main__":
    main()
