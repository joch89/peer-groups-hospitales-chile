# Peer groups de hospitales chilenos — tipología estructural con 7 variables (GRD 2019–2024)

Agrupamiento no supervisado de 72 hospitales públicos chilenos en **grupos de pares
estructuralmente comparables**, para evaluar su eficiencia contra hospitales realmente
parecidos en vez de contra un promedio nacional que castiga a los más complejos.

El repositorio es **reproducible con un solo comando**: el contenedor recalcula el modelo
desde el archivo de datos incluido y verifica que llega exactamente a los resultados
publicados.

---

## El problema

En Chile los indicadores de eficiencia hospitalaria (índice funcional, estancia media
ajustada) se calculan contra la **Norma GRD nacional**. Esa norma es un yardstick único
para todo el sistema: un hospital pediátrico de alta especialización y un hospital
comunitario de baja complejidad se miden contra la misma vara.

El resultado predecible es que los establecimientos con casuística más pesada aparecen
como "ineficientes" cuando en realidad atienden pacientes distintos. La comparación no es
injusta por el indicador, sino por el comparador.

**La propuesta:** construir el comparador con los datos. Agrupar hospitales por lo que el
hospital *es* — su estructura — y recalcular los indicadores también contra la norma del
propio grupo. No reemplaza la Norma nacional; la complementa.

---

## Las 7 variables

El clustering agrupa por **estructura**, nunca por desempeño. Meter estancia o mortalidad
en el agrupamiento contaminaría la definición de pares con aquello que después se quiere
medir, así que quedan deliberadamente fuera.

| # | Variable | Definición | Eje |
|---|---|---|---|
| 1 | `tip_volumen` | Egresos de hospitalización en el año (entra en log) | escala |
| 2 | `tip_cmi` | Case Mix Index: peso GRD medio | complejidad |
| 3 | `tip_pct_sev_ge2` | Proporción de egresos con severidad ≥ 2 | complejidad |
| 4 | `tip_pct_quirurgico` | Proporción de egresos con GRD quirúrgico | perfil |
| 5 | `tip_diversidad_shannon` | Entropía de Shannon sobre la mezcla de GRD | diversidad |
| 6 | `tip_pct_cma` | Actividad resuelta como Cirugía Mayor Ambulatoria | **ambulatorización** |
| 7 | `tip_tiene_maternidad` | 1 si atendió ≥ 1 parto ese año (MDC 14) | **cartera** |

Las dos últimas son la aportación de esta versión sobre el modelo previo de 5 variables.
`pct_cma` va de 0 a 0,55 entre hospitales generales y separa a los que resuelven
ambulatoriamente; el flag de maternidad aísla limpiamente los establecimientos pediátricos
y de alta especialización, que antes quedaban definidos sólo de forma implícita.

---

## Metodología

1. Los **institutos monográficos** se segmentan aparte: no compiten con hospitales generales.
2. Las 7 variables se estandarizan (volumen en log, por su cola larga).
3. **k se elige por silueta** en el rango 3–7, descartando soluciones con grupos de menos
   de 5 hospitales. Sale k = 3 (más el segmento monográfico ⇒ 4 grupos interpretables).
4. **Ward jerárquico como control de método**: si dos algoritmos distintos convergen, la
   estructura está en los datos y no en el algoritmo. ARI KMeans–Ward: 0,44–0,88 por año.
5. Los hospitales con **silueta individual negativa** se marcan como atípicos en vez de
   forzarlos dentro de un grupo.
6. **Variante ancla**: los centroides se fijan en 2024 y cada hospital-año se asigna al más
   cercano. Así la membresía sólo cambia cuando el hospital se mueve *relativo a sus pares*,
   no porque el algoritmo se re-ajuste cada año.

---

## Resultados

**Cuatro grupos** (año ancla 2024, 72 hospitales):

| Grupo | n |
|---|---|
| Alto volumen · complejidad media | 36 |
| Bajo volumen · baja complejidad · alta ambulatorización | 26 |
| Volumen medio · alta complejidad · sin maternidad | 7 |
| Institutos monográficos | 3 |

**Cohesión** — silueta 0,29–0,30 según el año. Es un valor modesto en términos absolutos y
así hay que leerlo: los hospitales forman un continuo, no islas separadas. Lo que aporta el
modelo es un corte defendible de ese continuo, no la ilusión de fronteras nítidas.

**Estabilidad inter-anual** — ARI 0,68 → 0,89 (2019→2024), con 2 a 6 hospitales cambiando
de grupo por par de años. Es la métrica que importa: una comparación entre pares sólo sirve
si el grupo de pares se sostiene en el tiempo.

**Aplicación** — al recalcular el índice funcional (IF) y la estancia media ajustada (IEMA)
contra la norma del propio grupo, la lectura se re-centra. Hospitales de alta especialización
que contra el estándar nacional aparecían con IF de hasta 0,72 se acercan a 1 al medirse
contra pares reales. Deja de ser un castigo por atender casuística más pesada.

![Mapa tipológico](docs/fig/fig3_mapa_pca.png)

---

## Reproducir

```bash
git clone https://github.com/joch89/peer-groups-hospitales-chile.git
cd peer-groups-hospitales-chile
docker compose up --build
```

El contenedor ejecuta tres pasos encadenados:

1. `src/peer_groups.py` — recalcula el modelo desde `data/hospitales_7variables.csv`.
2. `src/validar.py` — compara las 400 filas hospital-año contra los resultados publicados
   en `data/referencia_grupos.csv`. **Falla con código 1 si algo difiere.**
3. `src/figuras.py` — regenera las figuras 1 a 6 en `docs/fig/`.

Los resultados aparecen en `outputs/` en la máquina anfitriona.

<details>
<summary>Sin Docker</summary>

```bash
pip install -r requirements.txt
python src/peer_groups.py && python src/validar.py && python src/figuras.py
```
</details>

Las versiones en `requirements.txt` están **fijas con `==`**, no con `>=`: el resultado de
KMeans puede desplazarse entre versiones de scikit-learn incluso con la semilla fija, y una
verificación fila por fila que dependa de qué versión instaló pip no verifica nada.

---

## Contenido

```
data/
  hospitales_7variables.csv        entrada del modelo: 400 filas hospital-año (2019-2024)
  hospitales_7variables.xlsx       lo mismo en Excel + diccionario + grupos 2024
  referencia_grupos.csv            resultados publicados, usados para validar
  resultados_indices_funcionales.csv   IF / IEMA / estancias evitables (ver nota abajo)
src/
  peer_groups.py                   pipeline de clustering
  validar.py                       verificación contra los resultados publicados
  figuras.py                       figuras 1-6
  exportar_excel.py                regenera el .xlsx desde el .csv
docs/
  informe_tripod_ai.pdf            informe metodológico (formato TRIPOD-AI)
  informe_aplicacion.pdf           aplicación a los indicadores de eficiencia
  carrusel_peer_groups.pdf         resumen visual
  fig/, fig_ind/                   figuras
```

El informe interactivo del modelo y el tablero de indicadores se publican aparte, para no
cargar el repositorio con 10 MB de HTML:

- [Informe del modelo](https://joch89.github.io/proyectos.github.io/informes/peer-groups-3-modelo.html)
- [Tablero de indicadores por grupo](https://joch89.github.io/proyectos.github.io/informes/peer-groups-3-tablero.html)

### Alcance de la reproducción

Lo que el contenedor reproduce es el **modelo de agrupamiento completo**: selección de k,
KMeans, control con Ward, atípicos por silueta, variante ancla y estabilidad inter-anual.

Lo que **no** reproduce, y conviene decirlo explícitamente:

- Las 7 variables ya vienen calculadas en el CSV. Agregarlas requiere los 5,8 millones de
  episodios del dataset GRD FONASA, cuyos términos de uso no permiten redistribuir el
  detalle a nivel de episodio. Lo que se publica aquí son **agregados por hospital-año**
  de establecimientos públicos identificados, sin riesgo de reidentificación de pacientes.
- `resultados_indices_funcionales.csv` se incluye como **resultado**, no como algo
  recalculable: IF, IEMA y estancias evitables se derivan de las estancias episodio a
  episodio contra la Norma GRD 2025.

`docs/fig/fig7_flujo.png` es estática por la misma razón (cuenta episodios del crudo).

---

## Datos

- **Fuente:** dataset GRD Público, FONASA / MINSAL Chile, 2019–2024.
- **Cobertura:** 5,8 millones de episodios, 72 hospitales públicos, 6 años.
- **Norma de referencia:** Norma GRD 2025 (MINSAL) — no redistribuida aquí.
- **Lo publicado en este repo:** agregados anuales por establecimiento. Sin datos de pacientes.

---

## Stack

Python 3.12 · scikit-learn · pandas · NumPy · SciPy · matplotlib · Docker

---

## Licencia

MIT — ver [LICENSE](LICENSE).

José Miguel Chamorro · [github.com/joch89](https://github.com/joch89)
