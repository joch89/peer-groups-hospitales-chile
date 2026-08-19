"""Genera el Excel a partir del CSV, para que ambos no puedan divergir.

data/hospitales_7variables.csv  ->  data/hospitales_7variables.xlsx
  hoja 'datos'       : las 400 filas hospital-anio con las 7 variables
  hoja 'diccionario' : que es cada columna
  hoja 'grupos_2024' : membresia publicada del anio ancla
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ENC = "utf-8-sig"

DICCIONARIO = [
    ("anio", "Año del episodio (2019-2024)", "identificador"),
    ("cod_hospital", "Código DEIS del establecimiento", "identificador"),
    ("nombre_hospital", "Nombre del establecimiento", "identificador"),
    ("servicio_salud", "Servicio de Salud al que pertenece", "identificador"),
    ("segmento", "general | monográfico (los institutos no se agrupan con generales)",
     "identificador"),
    ("tip_volumen", "Egresos de hospitalización en el año (entra al modelo en log)",
     "variable 1 · escala"),
    ("tip_cmi", "Case Mix Index: peso GRD medio de los egresos",
     "variable 2 · complejidad"),
    ("tip_pct_sev_ge2", "Proporción de egresos con severidad >= 2",
     "variable 3 · complejidad"),
    ("tip_pct_quirurgico", "Proporción de egresos con GRD quirúrgico",
     "variable 4 · perfil"),
    ("tip_diversidad_shannon", "Entropía de Shannon (base 2) sobre la distribución de GRD",
     "variable 5 · diversidad"),
    ("tip_pct_cma", "Proporción de la actividad resuelta como Cirugía Mayor Ambulatoria",
     "variable 6 · ambulatorización"),
    ("tip_tiene_maternidad", "1 si el hospital atendió al menos un parto ese año (MDC 14)",
     "variable 7 · cartera"),
]


def main() -> None:
    datos = pd.read_csv(DATA / "hospitales_7variables.csv", encoding=ENC)
    dicc = pd.DataFrame(DICCIONARIO, columns=["columna", "descripción", "rol"])
    ref = pd.read_csv(DATA / "referencia_grupos.csv", encoding=ENC)
    g2024 = (ref[ref.anio == ref.anio.max()]
             .merge(datos[["anio", "cod_hospital", "nombre_hospital", "servicio_salud"]],
                    on=["anio", "cod_hospital"], how="left")
             [["cod_hospital", "nombre_hospital", "servicio_salud", "segmento",
               "grupo_ancla", "etiqueta"]])

    destino = DATA / "hospitales_7variables.xlsx"
    with pd.ExcelWriter(destino, engine="openpyxl") as xw:
        datos.to_excel(xw, sheet_name="datos", index=False)
        dicc.to_excel(xw, sheet_name="diccionario", index=False)
        g2024.to_excel(xw, sheet_name="grupos_2024", index=False)
        for hoja, df in (("datos", datos), ("diccionario", dicc), ("grupos_2024", g2024)):
            ws = xw.sheets[hoja]
            for i, col in enumerate(df.columns, start=1):
                ancho = max(len(str(col)), int(df[col].astype(str).str.len().max() or 0))
                ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = \
                    min(max(ancho + 2, 10), 60)
            ws.freeze_panes = "A2"

    print(f"escrito {destino}  ({destino.stat().st_size // 1024} KB)")
    print(f"  datos       : {datos.shape[0]} filas x {datos.shape[1]} columnas")
    print(f"  diccionario : {len(dicc)} columnas descritas")
    print(f"  grupos_2024 : {len(g2024)} hospitales")


if __name__ == "__main__":
    main()
