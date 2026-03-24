# Guía de Estudio — Clustering de Incendios Forestales con CLARA

---

## 1. ¿Qué problema se está resolviendo?

El punto de partida es simple: tienes miles de puntos de calor (hotspots) detectados por satélite,
cada uno con coordenadas y mediciones físicas. La pregunta es: **¿hay grupos naturales entre estos
incendios?** ¿Hay incendios que se parecen entre sí en intensidad, temperatura y confianza de
detección?

Esto **no es clasificación** (no hay etiquetas previas de "tipo A" o "tipo B"). Es
**aprendizaje no supervisado**: dejas que el algoritmo encuentre la estructura que existe en los
datos por sí mismo.

---

## 2. Las variables — por qué estas cinco

El estudio usa `latitude`, `longitude`, `brightness`, `frp` y `confidence`. Cada una aporta algo
distinto:

### Brightness (°K)
Temperatura radiante del píxel detectado por el satélite MODIS. Mientras más alto, más caliente y
más intenso es el incendio. Se mide en **Kelvin** porque es temperatura física del objeto, no del aire.

### FRP — Fire Radiative Power (MW)
Potencia radiativa del fuego: qué tan rápido está liberando energía. Es la variable más directa de
intensidad real del incendio. Un FRP alto significa que hay mucha biomasa quemándose rápidamente.

### Confidence (%)
Qué tan seguro está el algoritmo del satélite de que ese píxel realmente es fuego y no una anomalía
térmica (un techo de metal caliente, un volcán, etc.). Un valor bajo no significa que no haya fuego,
sino que hay más incertidumbre.

### Latitude y Longitude
Se incluyen para que el clustering también considere la **ubicación geográfica**, no solo las
características físicas. Así, dos incendios muy similares en intensidad pero en extremos opuestos del
país no quedan forzosamente en el mismo cluster.

---

## 3. Clustering — la idea central

Clustering es agrupar objetos de forma que los de un mismo grupo sean **más parecidos entre sí**
que con los de otros grupos. La "similitud" se mide con **distancia**: si dos puntos están cerca en
el espacio de 5 dimensiones (tus 5 variables), son parecidos.

### ¿Por qué no simplemente visualizar y separar a mano?
Porque tienes 5 dimensiones simultáneamente. El ojo humano puede ver 2 o 3 como máximo. Un
algoritmo encuentra grupos en las 5 dimensiones al mismo tiempo.

### Las dos grandes familias de clustering

**Jerárquica:** va fusionando (o dividiendo) clusters uno por uno y produce un árbol (dendrograma).
No necesitas decirle cuántos clusters quieres de antemano, pero es muy lento con datos grandes y
difícil de interpretar con miles de puntos.

**Particionada:** divides los datos en k grupos desde el principio. Necesitas decidir k antes.
Los algoritmos más conocidos son K-means, K-medoids (PAM) y CLARA. El paper usa esta familia.

---

## 4. K-means vs K-medoids (PAM) — por qué el paper no usa K-means

### K-means
Calcula el centro de cada cluster como el **promedio** de todos sus puntos. El problema es que ese
"centro" puede ser un punto que no existe en el dataset (el promedio de latitudes puede caer en el
océano). Además, K-means es **muy sensible a outliers**, porque el promedio se arrastra hacia ellos.

### K-medoids / PAM (Partitioning Around Medoids)
Usa como centro un punto **real que ya existe en los datos** — el que minimiza la distancia promedio
a todos los demás miembros del cluster. Ese punto se llama **medoid**.

Ventajas de PAM sobre K-means:
- Más **robusto ante outliers** (un incendio extremadamente intenso no distorsiona el centro)
- El centro siempre es un **dato real** del dataset
- Funciona con cualquier métrica de distancia

El paper viene de una línea de investigación previa que usaba K-medoids, y CLARA es la evolución
natural de PAM para datasets grandes.

---

## 5. CLARA — por qué se usa aquí y cómo funciona

### El problema de escala de PAM
PAM puro tiene una complejidad computacional de **O(k · (n−k)²)**, lo que significa que con n = 3,265
(o peor, ~61,585 de México) datos, calcular todas las distancias entre todos los pares es
extremadamente costoso.

### La solución de CLARA: submuestreo inteligente
CLARA (Clustering Large Applications) resuelve esto con una idea elegante: en lugar de aplicar PAM
a todos los datos, toma varias **submuestras aleatorias** del dataset, aplica PAM a cada una, y se
queda con la mejor solución (la que tiene la menor distancia promedio al medoid al evaluarse sobre
**todos** los datos).

### El proceso paso a paso (sección 2.2 del paper)

1. Inicializa k centros (medoids) en la submuestra
2. Asigna cada punto de la submuestra al medoid más cercano
3. Dentro de cada cluster, elige aleatoriamente un candidato a nuevo medoid
4. Recalcula distancias con ese candidato y reasigna objetos
5. Calcula `S = distancia_total_nueva − distancia_total_vieja`; si `S < 0` (mejoró), acepta el cambio
6. Repite hasta que no haya mejora (convergencia)
7. Evalúa la solución sobre el **dataset completo**
8. Repite todo el proceso con otra submuestra y quédate con la mejor

La clave: cada iteración trabaja con una muestra pequeña, pero la evaluación final es global.
**Ganas velocidad sin perder demasiada calidad.**

---

## 6. Distancia Euclidiana — por qué esta y no otra

La distancia Euclidiana es el **teorema de Pitágoras generalizado** a n dimensiones:

```
d(p, q) = √[ (p₁−q₁)² + (p₂−q₂)² + ... + (pₙ−qₙ)² ]
```

Es la distancia "en línea recta" entre dos puntos. El paper la usa porque es la más natural para
variables numéricas continuas como temperatura, potencia y coordenadas.

### Alternativas que existen y por qué no se usan aquí

| Distancia | Cuándo es útil | Por qué no aquí |
|---|---|---|
| **Manhattan** | Outliers fuertes, alta dimensión | Menos intuitiva para datos físicos continuos |
| **Minkowski** | Generalización de Euclidiana y Manhattan | No aporta ventaja clara en este contexto |
| **Coseno** | Texto, cuando la magnitud no importa | Aquí la magnitud sí importa (FRP alto ≠ FRP bajo) |
| **Gower** | Variables mixtas (numéricas + categóricas) | Todas las variables son numéricas |

### Por qué hay que normalizar antes de usar Euclidiana

Este es un punto crítico que el paper no explica explícitamente pero que es esencial.
- Brightness: rango ~300–404
- FRP: rango 2.9–425
- Confidence: rango 0–100

Si calculas la distancia Euclidiana sin normalizar, las variables con valores más grandes **dominarán**
el cálculo y prácticamente anularán la contribución de las demás.

Normalizar (restar la media y dividir entre la desviación estándar) pone todas las variables en la
misma escala (media ≈ 0, desviación ≈ 1), para que ninguna variable domine injustamente.

---

## 7. Silhouette Index — cómo saber si los clusters son buenos

Una vez que tienes clusters, ¿cómo sabes si son clusters "reales" o si el algoritmo simplemente
particionó datos que en realidad no tienen estructura? Para eso existen los **índices de validación**.

### Cómo se calcula (ecuaciones 2–3 del paper)

Para cada punto **i**:
- **a(i)** = distancia promedio de i a todos los demás puntos de su **mismo cluster**
  → qué tan bien encaja donde está
- **b(i)** = distancia promedio mínima de i a todos los puntos del **cluster vecino más cercano**
  → qué tan diferente es del grupo contiguo

```
s(i) = (b(i) − a(i)) / max(a(i), b(i))
```

### Interpretación del resultado por punto

| Valor de s(i) | Significado |
|---|---|
| Cerca de **+1** | El punto está bien ubicado, muy lejos de los clusters vecinos |
| Cerca de **0** | El punto está en la frontera, podría pertenecer a dos clusters |
| **Negativo** | El punto probablemente está en el cluster equivocado |

El **Silhouette Index global** es el promedio de todos los s(i). Se usa para comparar valores de k
y elegir el que maximice este promedio. En el paper, k=2 dio 0.3137, el más alto.

### Rangos de referencia

| Rango | Interpretación |
|---|---|
| > 0.7 | Estructura fuerte y bien definida |
| 0.5 – 0.7 | Estructura razonable |
| 0.25 – 0.5 | Estructura débil pero presente |
| < 0.25 | Sin estructura real |

Un Silhouette de 0.3137 indica una estructura **débil pero presente** — los clusters existen pero
no están perfectamente separados, lo cual es normal en datos geoespaciales reales.

---

## 8. Dunn Index — otra perspectiva de validación

El Dunn Index mide la relación entre la **separación entre clusters** y la **compacidad interna**.

### Fórmula (ecuaciones 4–6 del paper)

```
Dunn = (mínima distancia entre clusters distintos) / (máxima distancia dentro de un cluster)
```

- **Numerador alto** → los clusters están bien separados entre sí
- **Denominador bajo** → cada cluster es compacto internamente
- **Dunn alto** = clusters bien separados Y compactos → resultado deseable

### ¿Por qué usar dos índices en lugar de uno?

Porque cada uno mide un aspecto **diferente** y pueden dar señales distintas:

| Índice | Lo que mide |
|---|---|
| **Silhouette** | Qué tan bien encaja cada punto en su cluster vs el vecino |
| **Dunn** | Separación global entre clusters vs compacidad interna |

Usarlos juntos da más confianza en la decisión. En el paper, k=2 fue óptimo en Silhouette (0.3137)
y empatado en Dunn (0.0029, mismo que k=5). La coincidencia de ambos confirmó k=2.

---

## 9. El resultado: dos clusters y qué significa

| | Brightness (°K) | FRP (MW) | Confidence (%) | N datos |
|---|---|---|---|---|
| **Cluster 1** | 321.18 | 24.85 | 74.18% | 1,604 |
| **Cluster 2** | 313.13 | 11.85 | 37.94% | 1,661 |

**Cluster 1** tiene mayor temperatura, mayor potencia radiativa y mayor confianza de detección
→ clasificado como **potencial alto** de incendio, más peligroso y con mayor emisión de carbono.

**Cluster 2** tiene valores más bajos en todo → **potencial moderado**, igual requiere atención
pero es menos crítico.

Esta interpretación es el objetivo final del clustering: no solo agrupar, sino que los grupos
tengan un **significado real** que permita tomar decisiones (dónde mandar recursos primero,
dónde reforzar vigilancia, etc.).

---

## 10. Lo que debes poder explicar en tu presentación

### ¿Por qué CLARA y no K-means?
Porque los datos tienen outliers (incendios extremadamente intensos) y K-means es sensible a ellos.
CLARA hereda la robustez de K-medoids al usar puntos reales como centros, no promedios.

### ¿Por qué CLARA y no PAM directo?
Porque PAM escala cuadráticamente con n. Con 3,265 datos ya es lento; con ~61,585 de México
sería inviable sin el submuestreo de CLARA.

### ¿Por qué distancia Euclidiana?
Es la estándar para variables numéricas continuas y la base matemática natural del espacio donde
viven estos datos (coordenadas, temperatura, potencia).

### ¿Por qué normalizar?
Para que ninguna variable domine el cálculo de distancia por tener magnitudes más grandes.
Sin normalización, brightness (300–404) aplastaría a confidence (0–100) en la distancia.

### ¿Por qué dos índices de validación?
Para confirmar el k óptimo desde dos perspectivas distintas: calidad interna de los clusters
(Silhouette) y separación relativa entre ellos (Dunn). Si ambos coinciden, la decisión es sólida.

### ¿Por qué k=2 es óptimo?
Porque maximiza el Silhouette Index (0.3137) y coincide en el mejor Dunn (0.0029). La convergencia
de ambos índices en el mismo k confirma que 2 clusters es la partición más natural en los datos.

### ¿Qué significa que un cluster tenga potencial alto vs moderado?
Se interpreta mirando las medias de las tres variables físicas: mayor brightness + mayor FRP +
mayor confidence = incendios más intensos, más energéticos y más confiablemente detectados.
Ese grupo representa mayor riesgo ambiental y climático.
