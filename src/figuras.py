"""Figuras del modelo -> docs/fig/*.png (300 dpi). Lee outputs/ y data/."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FIG = ROOT / "docs" / "fig"
FIG.mkdir(parents=True, exist_ok=True)
ENC = "utf-8-sig"

BASE = ["tip_volumen", "tip_cmi", "tip_pct_sev_ge2", "tip_pct_quirurgico",
        "tip_diversidad_shannon"]
FEATURES = BASE + ["tip_pct_cma", "tip_tiene_maternidad"]
LAB = {"tip_volumen": "Volumen (log)", "tip_cmi": "Peso medio", "tip_pct_sev_ge2": "% Sev>=2",
       "tip_pct_quirurgico": "% Quir.", "tip_diversidad_shannon": "Diversidad",
       "tip_pct_cma": "% CMA", "tip_tiene_maternidad": "Maternidad"}
COL = {"Institutos monográficos": "#8856a7", "Alto vol. · compl. media": "#0A3D91",
       "Bajo vol. · baja compl. · alta ambulatorización": "#1a9850",
       "Vol. medio · alta compl. · sin maternidad": "#E4002B"}
SHORT = {"Institutos monográficos": "Institutos monográficos",
         "Alto vol. · compl. media": "Alto vol. · compl. media",
         "Bajo vol. · baja compl. · alta ambulatorización": "Bajo vol. · ambulatorización",
         "Vol. medio · alta compl. · sin maternidad": "Alta compl. · sin maternidad"}
ORDEN = ["Alto vol. · compl. media", "Bajo vol. · baja compl. · alta ambulatorización",
         "Vol. medio · alta compl. · sin maternidad", "Institutos monográficos"]
RS = 42
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.grid": True,
                     "grid.alpha": .25, "axes.axisbelow": True})

anc = pd.read_csv(OUT / "peer_groups_ancla.csv", encoding=ENC)
anc["cod_hospital"] = anc["cod_hospital"].astype(int)
ANIO = int(anc.anio.max())
a_ult = anc[anc.anio == ANIO].copy()
gen = a_ult[a_ult.segmento == "general"].copy()


def z(df):
    X = df[FEATURES].copy()
    X["tip_volumen"] = np.log1p(X["tip_volumen"])
    return StandardScaler().fit_transform(X)


# ---------- Fig 1: seleccion de k (silueta) ----------
Xg = z(gen)
ks, sils, mins = [], [], []
for k in range(3, 8):
    km = KMeans(n_clusters=k, random_state=RS, n_init=10).fit(Xg)
    ks.append(k)
    sils.append(silhouette_score(Xg, km.labels_))
    mins.append(np.bincount(km.labels_).min())
kbest = ks[int(np.argmax([s if m >= 5 else -1 for s, m in zip(sils, mins)]))]
fig, ax = plt.subplots(figsize=(6.6, 3.9))
ax.plot(ks, sils, "-o", color="#0A3D91", lw=2)
ax.scatter([kbest], [sils[ks.index(kbest)]], s=180, facecolor="none", edgecolor="#E4002B",
           lw=2.5, zorder=5)
ax.annotate(f"k elegido = {kbest}", (kbest, sils[ks.index(kbest)]), textcoords="offset points",
            xytext=(20, -6), ha="left", va="top", color="#E4002B", fontweight="bold")
ax.set_xlabel("Número de grupos (k)")
ax.set_ylabel("Coeficiente de silueta")
ax.set_title(f"Selección de k — silueta (hospitales generales, {ANIO})", pad=14)
ax.set_xticks(ks)
ax.margins(x=0.08)
fig.tight_layout(); fig.savefig(FIG / "fig1_kselect.png", dpi=300); plt.close(fig)

# ---------- Fig 2: correlacion de las 7 variables ----------
Xraw = gen[FEATURES].copy()
Xraw["tip_volumen"] = np.log1p(Xraw["tip_volumen"])
corr = Xraw.corr()
fig, ax = plt.subplots(figsize=(6.4, 5.4))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(FEATURES))); ax.set_yticks(range(len(FEATURES)))
ax.set_xticklabels([LAB[f] for f in FEATURES], rotation=45, ha="right", fontsize=9)
ax.set_yticklabels([LAB[f] for f in FEATURES], fontsize=9)
for i in range(len(FEATURES)):
    for j in range(len(FEATURES)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center",
                color="white" if abs(corr.iloc[i, j]) > .55 else "#222", fontsize=8)
ax.set_title(f"Correlación entre variables (generales, {ANIO})")
ax.grid(False)
fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
fig.tight_layout(); fig.savefig(FIG / "fig2_corr.png", dpi=300); plt.close(fig)

# ---------- Fig 3: mapa PCA coloreado por grupo ----------
Xall = z(a_ult)
pca = PCA(n_components=2, random_state=RS).fit(Xall)
coords = pca.transform(Xall)
a_ult = a_ult.assign(PC1=coords[:, 0], PC2=coords[:, 1])
fig, ax = plt.subplots(figsize=(7.2, 5.4))
for et, _ in a_ult.groupby("etiqueta"):
    idx = a_ult.etiqueta == et
    ax.scatter(a_ult.loc[idx, "PC1"], a_ult.loc[idx, "PC2"], s=70, alpha=.85,
               color=COL.get(et, "#888"), edgecolor="white", lw=.6, label=SHORT.get(et, et))
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.0f}% var.)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.0f}% var.)")
ax.set_title(f"Mapa tipológico de los {a_ult.cod_hospital.nunique()} hospitales "
             f"(PCA sobre 7 variables, {ANIO})")
ax.legend(fontsize=8.5, loc="best", frameon=True)
fig.tight_layout(); fig.savefig(FIG / "fig3_mapa_pca.png", dpi=300); plt.close(fig)

# ---------- Fig 4: perfil de grupos (heatmap de z-centroides) ----------
for i, f in enumerate(FEATURES):
    a_ult["z_" + f] = Xall[:, i]
prof = a_ult.groupby("etiqueta")[["z_" + f for f in FEATURES]].mean()
prof = prof.reindex([o for o in ORDEN if o in prof.index])
fig, ax = plt.subplots(figsize=(7.6, 4.2))
im = ax.imshow(prof.values, cmap="RdBu_r", vmin=-1.6, vmax=1.6, aspect="auto")
ax.set_xticks(range(len(FEATURES)))
ax.set_xticklabels([LAB[f] for f in FEATURES], fontsize=9, rotation=20, ha="right")
ax.set_yticks(range(len(prof)))
ax.set_yticklabels([SHORT.get(e, e) for e in prof.index], fontsize=9)
for i in range(prof.shape[0]):
    for j in range(prof.shape[1]):
        ax.text(j, i, f"{prof.values[i, j]:+.1f}", ha="center", va="center",
                color="white" if abs(prof.values[i, j]) > .9 else "#222", fontsize=8)
ax.set_title("Perfil de cada grupo — centroides estandarizados (z)")
ax.grid(False)
fig.colorbar(im, ax=ax, fraction=.046, pad=.04, label="z (vs promedio nacional)")
fig.tight_layout(); fig.savefig(FIG / "fig4_perfil.png", dpi=300); plt.close(fig)

# ---------- Fig 5: estabilidad inter-anual (ARI ancla) ----------
anios = sorted(anc.anio.unique())
pares, aris = [], []
for x, y in zip(anios, anios[1:]):
    ma = anc[(anc.anio == x) & (anc.segmento == "general")][["cod_hospital", "grupo_ancla"]]
    mb = anc[(anc.anio == y) & (anc.segmento == "general")][["cod_hospital", "grupo_ancla"]]
    j = ma.merge(mb, on="cod_hospital", suffixes=("_a", "_b"))
    pares.append(f"{x}→{y}")
    aris.append(adjusted_rand_score(j.grupo_ancla_a, j.grupo_ancla_b))
fig, ax = plt.subplots(figsize=(6.6, 3.9))
bars = ax.bar(pares, aris, color="#0A3D91")
ax.axhline(0.7, ls="--", color="#1a9850", lw=1.5)
ax.text(0, 0.71, "referencia 0.70", color="#1a9850", fontsize=9)
for b, v in zip(bars, aris):
    ax.text(b.get_x() + b.get_width() / 2, v + .01, f"{v:.2f}", ha="center", fontsize=9)
ax.set_ylim(0, 1)
ax.set_ylabel("ARI")
ax.set_title("Estabilidad inter-anual de los grupos (regla ancla)")
fig.tight_layout(); fig.savefig(FIG / "fig5_estabilidad.png", dpi=300); plt.close(fig)

# ---------- Fig 6: las dos variables nuevas, por grupo ----------
t = anc[anc.anio == ANIO]
grp = [o for o in ORDEN if o in t.etiqueta.unique()]
fig, axs = plt.subplots(1, 2, figsize=(10.4, 4.2))
data = [t[t.etiqueta == g]["tip_pct_cma"].values * 100 for g in grp]
bp = axs[0].boxplot(data, patch_artist=True, tick_labels=[SHORT.get(g, g) for g in grp])
for patch, g in zip(bp["boxes"], grp):
    patch.set_facecolor(COL.get(g, "#888")); patch.set_alpha(.65)
axs[0].set_ylabel("% CMA (ambulatorización)")
axs[0].set_title("Ambulatorización por grupo")
axs[0].tick_params(axis="x", labelrotation=25, labelsize=8)
mat = t.groupby("etiqueta")["tip_tiene_maternidad"].mean().reindex(grp) * 100
axs[1].bar([SHORT.get(g, g) for g in grp], mat.values,
           color=[COL.get(g, "#888") for g in grp])
axs[1].set_ylabel("% hospitales con maternidad")
axs[1].set_ylim(0, 105)
axs[1].set_title("Maternidad por grupo")
axs[1].tick_params(axis="x", labelrotation=25, labelsize=8)
for i, v in enumerate(mat.values):
    axs[1].text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=9)
fig.tight_layout(); fig.savefig(FIG / "fig6_nuevas_vars.png", dpi=300); plt.close(fig)

print("Figuras generadas en", FIG)
for p in sorted(FIG.glob("*.png")):
    print(" ", p.name, f"{p.stat().st_size // 1024} KB")
