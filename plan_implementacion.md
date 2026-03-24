# Plan de Implementación — Replicación del Estudio CLARA de Incendios Forestales (México 2022)

## Contexto general para el LLM

Este código replica el estudio *"Forest Fire Clustering in Indonesia Using the Clustering Large
Applications (CLARA) Method"* (Destriani et al., 2025), pero aplicado a datos de incendios
forestales de **México del mismo año (2022)**. Los datos provienen de la misma fuente:
**NASA LANCE-FIRMS MODIS Active Fire** (archivo CSV: `fire_archive_M-C61_729208.csv`).

Las variables, el método, las fórmulas de validación y la estructura de resultados deben ser
**idénticos** al paper. El único cambio justificado es el dataset (México en lugar de Indonesia).

---

## Paso 0 — Librerías necesarias

```
pandas, numpy, matplotlib, sklearn (silhouette_score), pyclustering (clara)
```

> **Justificación de `pyclustering.cluster.clara`:** es la librería estándar de Python que
> implementa CLARA tal como la describen Kaufman & Rousseeuw (2005), referencia [9] del paper.
> Internamente usa PAM sobre submuestras, exactamente como describe la sección 2.2 del estudio.

---

## Paso 1 — Carga y selección de variables

- Leer el CSV `fire_archive_M-C61_729208.csv`
- Seleccionar **únicamente** las columnas: `latitude`, `longitude`, `brightness`, `frp`, `confidence`

> *Mismo conjunto de variables que el paper — sección Methods y Abstract:*
> *"The variables used to group forest fire events are latitude, longitude, brightness, frp and confidence."*

- Verificar que no haya valores nulos en esas columnas; eliminar filas con NaN si los hay
  (el paper no menciona imputación, por lo tanto se asume limpieza básica)
- Imprimir el número total de registros (equivalente a los 3,265 del paper; en México serán ~61,585)

---

## Paso 2 — Estadísticas Descriptivas (equivalente a **Tabla 1** del paper)

Calcular para las variables `brightness`, `frp` y `confidence` (solo esas tres, igual que la Tabla 1):

| Estadístico | Descripción |
|---|---|
| Media | `mean` |
| Mínimo | `min` |
| Máximo | `max` |
| Moda | `pandas.Series.mode()[0]` |
| Desviación estándar | `std` |

Presentar en un DataFrame con encabezados:
`Descriptive Statistics | Brightness(°K) | Frp(MW) | Confidence(%)`

---

## Paso 3 — Visualización de distribución de puntos calientes (equivalente a **Figuras 1 y 2**)

Hacer **dos gráficas de dispersión** usando `matplotlib` con `latitude` en eje Y y `longitude` en eje X.

### Figura 1 equivalente — Brightness
- Puntos con `brightness < 350` → color **verde**
- Puntos con `brightness >= 350` → color **rojo**
- Leyenda: `< 350` y `>= 350`
- Título: `Distribution of Forest Fire Hotspots Brightness Data`

### Figura 2 equivalente — FRP
- Puntos con `frp < 50` → color **verde**
- Puntos con `frp >= 50` → color **rojo**
- Leyenda: `< 50 MW` y `>= 50 MW`
- Título: `Distribution of Forest Fire Hotspots Frp Data`

> *Los umbrales de 350 y 50 son los mismos que usa el paper en sus Figuras 1 y 2.*

---

## Paso 4 — Normalización de datos para clustering

Antes de aplicar CLARA, normalizar las 5 variables usando **StandardScaler** de sklearn:

```python
# Normalización: (x - media) / desviación_estándar
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
data_scaled = scaler.fit_transform(df[['latitude','longitude','brightness','frp','confidence']])
```

> **Justificación:** el paper usa distancia Euclidiana (ecuación 1, sección 2.3). Cuando las
> variables tienen escalas muy distintas (brightness en °K vs confidence en %), la distancia
> Euclidiana sin normalizar estaría dominada por las variables de mayor magnitud. La normalización
> es práctica estándar implícita para que la distancia Euclidiana sea válida entre todas las variables.

---

## Paso 5 — Implementación de CLARA (núcleo del estudio, **sección 2.2**)

Usar `pyclustering.cluster.clara.clara` con los siguientes parámetros:
- Datos: las 5 variables normalizadas como lista de listas
- `k`: valor del número de clusters a probar (ver Paso 6)
- Número de iteraciones/muestras: usar el valor por defecto de pyclustering

El algoritmo sigue internamente los pasos de la **sección 2.2** del paper:

1. Inicializa k centros (medoids) en la submuestra
2. Asigna cada objeto al cluster más cercano usando **distancia Euclidiana** (ecuación 1)
3. Selecciona aleatoriamente un objeto en cada cluster como nuevo candidato a medoid
4. Calcula distancias al nuevo candidato y reasigna cada objeto al más cercano
5. Calcula `S = distancia_total_nueva - distancia_total_vieja`; si `S < 0`, intercambia el medoid
6. Repite pasos 3–5 hasta que no haya cambios en medoids (convergencia)

---

## Paso 6 — Determinación del número óptimo de clusters (equivalente a **Tabla 2** y **Figura 3**)

Probar valores de k de **2 a 8** (mismo rango que la Tabla 2 del paper).

Para cada k:

1. Ejecutar CLARA con ese k
2. Obtener las etiquetas de cluster para cada punto
3. Calcular **Silhouette Index** con `sklearn.metrics.silhouette_score`, métrica `euclidean`

   > Corresponde a las **ecuaciones 2–3** del paper, sección 2.4:
   > `s(i) = (b(i) - a(i)) / max(a(i), b(i))`
   > donde `a(i)` = distancia promedio al propio cluster, `b(i)` = distancia promedio al cluster vecino más cercano

4. Calcular **Dunn Index** manualmente siguiendo las **ecuaciones 4–6** del paper, sección 2.5:
   - Para cada par de clusters distintos (ci, cj): calcular la **distancia mínima** entre cualquier punto de ci y cualquier punto de cj → `min_i≠j d(ci, cj)` (ecuación 4)
   - Para cada cluster: calcular la **distancia máxima** entre cualquier par de puntos dentro del cluster → `max_k {d(ck)}`
   - `Dunn = min_intercluster / max_intracluster` (ecuación 6)

   > **Nota de adaptación computacional:** por eficiencia con ~61k datos, calcular el Dunn sobre
   > una muestra representativa de cada cluster (p. ej. 500 puntos por cluster). Comentar esto
   > en el código como adaptación al dataset de mayor tamaño, manteniendo la misma fórmula del paper.

Guardar resultados en DataFrame con columnas: `K Value | Dunn Index Value | Silhouette Index Value`
(mismo formato que Tabla 2, valores con 4 decimales)

### Figura 3 equivalente
- Graficar Silhouette Index vs k (eje X: k de 1 a 10, eje Y: silhouette promedio)
- Marcar con **línea punteada** el k óptimo
- Título: `Optimal number of clusters`
- Etiquetas de ejes: `Number of clusters k` y `Average silhouette width`

---

## Paso 7 — Estadísticas descriptivas por cluster óptimo (equivalente a **Tabla 3**)

Con el k óptimo encontrado (en el paper fue k=2; reportar cuál resulta en México):

1. Ejecutar CLARA con el k óptimo
2. Asignar etiqueta de cluster a cada fila del DataFrame original (sin normalizar)
3. Por cada cluster calcular:
   - Media de `brightness` (°K)
   - Media de `frp` (MW)
   - Media de `confidence` (%)
   - Desviación estándar del cluster (sobre las 5 variables normalizadas, igual que el paper que reporta un solo valor de Std. Deviation por cluster)
   - Número de datos (`n`)

Presentar en tabla con columnas:
`Cluster | Average Brightness(K) | Average FRP(MW) | Average Confidence(%) | Std. Deviation | Number of Data`

Agregar debajo una interpretación textual equivalente a la del paper: qué cluster tiene **mayor potencial** de incendio (brightness, confidence y frp más altos) y cuál es **moderado**.

---

## Paso 8 — Mapa de clusters (equivalente a **Figura 4**)

Graficar dispersión con `latitude` (eje Y) y `longitude` (eje X):
- Cluster 1 → puntos **verdes**
- Cluster 2 → puntos **rojos**
- Leyenda con número de cluster
- Título: `Forest Fire Clusters in Mexico 2022`

> **Opcional / bonus:** usar `folium` para hacer el mapa interactivo sobre un mapa base de México,
> lo que haría la visualización más fiel a la Figura 4 del paper que muestra un mapa geográfico real.

---

## Notas importantes para el LLM coder

1. **No usar K-means ni K-medoids directo (PAM solo)** — debe ser CLARA, que es PAM con sampling,
   tal como especifica el paper.
2. **La distancia es siempre Euclidiana** — no cambiar a otra métrica.
3. **El Dunn Index debe implementarse manualmente** siguiendo las ecuaciones 4–6, no usar una librería
   que lo calcule diferente.
4. **Comentar cada bloque** indicando a qué sección / ecuación / figura / tabla del paper corresponde.
5. **El rango de k a probar es 2–8** (7 valores), igual que la Tabla 2 del paper.
6. Reportar los valores numéricos de Silhouette y Dunn con **4 decimales**, igual que la Tabla 2.
