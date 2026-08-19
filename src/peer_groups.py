"""Peer groups de hospitales chilenos - tipologia estructural 2019-2024 (7 variables).

Entrada : data/hospitales_7variables.csv  (una fila por hospital-anio, ya agregado)
Salidas : outputs/*.csv

Pipeline:
  1. Segmenta institutos monograficos (no se agrupan con hospitales generales).
  2. Estandariza las 7 variables (log en volumen) y elige k por silueta, con
     tamanio minimo de grupo, en el rango k=3..7.
  3. KMeans (k elegido) + Ward como control de metodo -> ARI entre ambos.
  4. Marca hospitales atipicos (silueta individual < 0).
  5. Variante 'ancla': centroides fijados en el anio mas completo (2024) y
     proyectados al resto de los anios -> membresia comparable en el tiempo.
  6. Estabilidad inter-anual via ARI.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, silhouette_samples, adjusted_rand_score

ROOT = Path(__file__).resolve().parent.parent
ENTRADA = ROOT / "data" / "hospitales_7variables.csv"
OUT = ROOT / "outputs"
OUT.mkdir(parents=True, exist_ok=True)

BASE_FEATURES = ["tip_volumen", "tip_cmi", "tip_pct_sev_ge2", "tip_pct_quirurgico",
                 "tip_diversidad_shannon"]
NEW_FEATURES = ["tip_pct_cma", "tip_tiene_maternidad"]
FEATURES = BASE_FEATURES + NEW_FEATURES

K_RANGE = range(3, 8)
MIN_CLUSTER = 5
RANDOM_STATE = 42
ANIO_ANCLA = 2024
ENC = "utf-8-sig"


def cargar() -> pd.DataFrame:
    tip = pd.read_csv(ENTRADA, encoding=ENC)
    faltan = [c for c in FEATURES if c not in tip.columns]
    assert not faltan, f"faltan columnas en la entrada: {faltan}"
    tip["cod_hospital"] = tip["cod_hospital"].astype(int)
    return tip.sort_values(["anio", "cod_hospital"]).reset_index(drop=True)


def _z(df: pd.DataFrame) -> np.ndarray:
    """Estandariza las 7 variables; el volumen entra en log (cola larga)."""
    X = df[FEATURES].copy()
    X["tip_volumen"] = np.log1p(X["tip_volumen"])
    return StandardScaler().fit_transform(X)


def _mejor_k(Xz: np.ndarray) -> tuple[int, float, np.ndarray]:
    """k que maximiza la silueta, descartando soluciones con grupos diminutos."""
    mejor = None
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(Xz)
        if np.bincount(km.labels_).min() < MIN_CLUSTER:
            continue
        sil = silhouette_score(Xz, km.labels_)
        if mejor is None or sil > mejor[1]:
            mejor = (k, sil, km.labels_)
    if mejor is None:
        km = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10).fit(Xz)
        mejor = (3, silhouette_score(Xz, km.labels_), km.labels_)
    return mejor


def cluster_anio(tip_a: pd.DataFrame) -> pd.DataFrame:
    """Agrupamiento independiente para un anio (k libre)."""
    gen = tip_a[tip_a["segmento"] == "general"].copy()
    mono = tip_a[tip_a["segmento"] != "general"].copy()
    Xz = _z(gen)

    k, sil, labels = _mejor_k(Xz)
    ward = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(Xz)

    gen["grupo"] = labels.astype(int)
    gen["sil_individual"] = silhouette_samples(Xz, labels)
    gen["hospital_atipico"] = gen["sil_individual"] < 0
    mono["grupo"] = -1
    mono["sil_individual"] = np.nan
    mono["hospital_atipico"] = False

    out = pd.concat([gen, mono], ignore_index=True)
    out["k"] = k
    out["silueta_global"] = sil
    out["ari_metodo"] = adjusted_rand_score(labels, ward.labels_)
    return out


def _etiquetar(prof: pd.DataFrame) -> dict:
    """Nombre legible por grupo: volumen x CMI (terciles) + matices de maternidad/CMA."""
    def terc(s, labs):
        return pd.qcut(s.rank(method="first"), 3, labels=labs).astype(str)

    vol = terc(prof["tip_volumen"], ["Bajo vol.", "Vol. medio", "Alto vol."])
    cmi = terc(prof["tip_cmi"], ["baja compl.", "compl. media", "alta compl."])
    nombres, vistos = {}, {}
    for g in prof.index:
        base = f"{vol[g]} · {cmi[g]}"
        if prof.loc[g, "tip_tiene_maternidad"] < 0.5:
            base += " · sin maternidad"
        elif prof.loc[g, "tip_pct_cma"] >= prof["tip_pct_cma"].quantile(0.66):
            base += " · alta ambulatorización"
        vistos[base] = vistos.get(base, 0) + 1
        nombres[g] = base if vistos[base] == 1 else f"{base} ({vistos[base]})"
    return nombres


def peer_groups_ancla(tip: pd.DataFrame) -> pd.DataFrame:
    """Centroides fijos en el anio ancla, proyectados al resto de los anios."""
    gen = tip[tip.segmento == "general"].copy()
    ancla = gen[gen.anio == ANIO_ANCLA]
    k, _, _ = _mejor_k(_z(ancla))
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(_z(ancla))

    partes = []
    for _, g in gen.groupby("anio"):
        g = g.copy()
        g["grupo_ancla"] = km.predict(_z(g))
        partes.append(g)
    mono = tip[tip.segmento != "general"].copy()
    mono["grupo_ancla"] = -1
    memb = pd.concat(partes + [mono], ignore_index=True)

    prof = gen[gen.anio == ANIO_ANCLA].copy()
    prof["grupo_ancla"] = km.labels_
    prof = prof.groupby("grupo_ancla")[FEATURES].mean()
    nombres = _etiquetar(prof)
    nombres[-1] = "Institutos monográficos"
    memb["etiqueta"] = memb["grupo_ancla"].map(nombres)
    memb = memb.sort_values(["anio", "cod_hospital"]).reset_index(drop=True)

    print(f"\n--- variante ancla (k={k}, anio={ANIO_ANCLA}) ---")
    anios = sorted(memb.anio.unique())
    for a, b in zip(anios, anios[1:]):
        ma = memb[(memb.anio == a) & (memb.segmento == "general")][["cod_hospital", "grupo_ancla"]]
        mb = memb[(memb.anio == b) & (memb.segmento == "general")][["cod_hospital", "grupo_ancla"]]
        c = ma.merge(mb, on="cod_hospital", suffixes=("_a", "_b"))
        ari = adjusted_rand_score(c.grupo_ancla_a, c.grupo_ancla_b)
        cambios = int((c.grupo_ancla_a != c.grupo_ancla_b).sum())
        print(f"  ARI {a}->{b}: {ari:.3f}   cambian de grupo: {cambios}/{len(c)}")
    print(f"\n  tamanios de grupo en {ANIO_ANCLA}:")
    print(memb[memb.anio == ANIO_ANCLA].groupby("etiqueta").size().to_string())
    return memb


def main() -> None:
    tip = cargar()
    print(f"entrada: {len(tip)} filas hospital-anio | "
          f"{tip.cod_hospital.nunique()} hospitales | {tip.anio.nunique()} anios "
          f"({tip.anio.min()}-{tip.anio.max()})")

    print("\n--- agrupamiento por anio (k libre) ---")
    partes = []
    for anio, tip_a in tip.groupby("anio"):
        m = cluster_anio(tip_a)
        partes.append(m)
        print(f"  {anio}: k={m['k'].iloc[0]}  silueta={m['silueta_global'].iloc[0]:.3f}  "
              f"ARI KMeans-Ward={m['ari_metodo'].iloc[0]:.3f}  "
              f"atipicos={int(m['hospital_atipico'].sum())}")
    memb = pd.concat(partes, ignore_index=True).sort_values(["anio", "cod_hospital"])
    memb.to_csv(OUT / "peer_groups_por_anio.csv", index=False, encoding=ENC)

    filas = []
    anios = sorted(memb.anio.unique())
    for a, b in zip(anios, anios[1:]):
        ma = memb[(memb.anio == a) & (memb.segmento == "general")][["cod_hospital", "grupo"]]
        mb = memb[(memb.anio == b) & (memb.segmento == "general")][["cod_hospital", "grupo"]]
        c = ma.merge(mb, on="cod_hospital", suffixes=("_a", "_b"))
        filas.append({"anio_a": a, "anio_b": b, "n_comunes": len(c),
                      "ari_interanual": adjusted_rand_score(c.grupo_a, c.grupo_b)})
    pd.DataFrame(filas).to_csv(OUT / "estabilidad_interanual.csv", index=False, encoding=ENC)

    anc = peer_groups_ancla(tip)
    anc.to_csv(OUT / "peer_groups_ancla.csv", index=False, encoding=ENC)

    print("\nOK. Resultados en", OUT)
    for p in sorted(OUT.glob("*.csv")):
        print("  ", p.name)


if __name__ == "__main__":
    main()
