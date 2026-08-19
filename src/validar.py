"""Verifica que lo que produce el contenedor reproduce los resultados publicados.

Compara outputs/peer_groups_ancla.csv contra data/referencia_grupos.csv
fila por fila (hospital-anio -> etiqueta). Sale con codigo 1 si difiere.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ENC = "utf-8-sig"

ref = pd.read_csv(ROOT / "data" / "referencia_grupos.csv", encoding=ENC)
try:
    got = pd.read_csv(ROOT / "outputs" / "peer_groups_ancla.csv", encoding=ENC)
except FileNotFoundError:
    sys.exit("outputs/peer_groups_ancla.csv no existe: corre primero src/peer_groups.py")

k = ["anio", "cod_hospital"]
cmp = (ref[k + ["etiqueta"]].rename(columns={"etiqueta": "esperada"})
       .merge(got[k + ["etiqueta"]].rename(columns={"etiqueta": "obtenida"}), on=k, how="outer"))

faltan = cmp["obtenida"].isna().sum()
sobran = cmp["esperada"].isna().sum()
distintas = cmp[(cmp.esperada.notna()) & (cmp.obtenida.notna()) & (cmp.esperada != cmp.obtenida)]

print(f"filas comparadas : {len(cmp)}")
print(f"sin reproducir   : {faltan}")
print(f"filas extra      : {sobran}")
print(f"etiqueta distinta: {len(distintas)}")

if len(distintas):
    print("\nprimeras discrepancias:")
    print(distintas.head(10).to_string(index=False))

if faltan or sobran or len(distintas):
    sys.exit("FALLO: la reproduccion no coincide con los resultados publicados")

print("\nOK: la reproduccion coincide con los resultados publicados en las "
      f"{len(cmp)} filas hospital-anio.")
