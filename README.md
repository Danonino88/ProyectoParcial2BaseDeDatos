# Proyecto Parcial 2 – Extracción de Conocimiento en Bases de Datos

**Universidad Tecnológica de Querétaro**  
**Alumno:** Oscar Daniel Mota Hernández  
**Matrícula:** 2024171013  
**Grupo:** IDGS 17  
**Docente:** M.C.C. Emmanuel Martinez Hernandez  

---

## Descripción

Este proyecto realiza un proceso completo de análisis de datos sobre tres bases de gran tamaño, incluyendo auditoría, limpieza ETL, caracterización de variables, preparación de conjuntos de entrenamiento y evaluación de modelos de Machine Learning.

Las bases utilizadas corresponden a tres problemas diferentes:

- **Detección de fraude financiero:** clasificación de transacciones legítimas y fraudulentas.
- **Abandono de clientes (Churn):** clasificación de usuarios en riesgo bajo, medio y alto.
- **Estabilidad de red eléctrica:** clasificación de lecturas en carga nominal, elevada y crítica.

El proyecto utiliza tres algoritmos principales:

- Regresión Logística.
- XGBoost.
- Red Neuronal con Backpropagation.

También se utiliza PCA para reducción de dimensionalidad y análisis de componentes principales.

---

# Bases de datos

## `fintech_fraud.db`

Contiene información de:

- Clientes.
- Comercios.
- Transacciones financieras.

Después de la limpieza se obtuvieron:

- **4,200,000 transacciones únicas.**
- 3,942,890 transacciones legítimas.
- 257,110 transacciones fraudulentas.

---

## `ecommerce_churn_ltv.db`

Contiene información de:

- Usuarios.
- Sesiones de navegación.
- Órdenes de compra.

Después de la limpieza se obtuvieron:

- **800,000 usuarios únicos.**
- 3,000,000 sesiones únicas.
- 1,500,000 órdenes únicas.

Las sesiones y órdenes fueron agregadas para generar **una sola fila por usuario**, evitando fuga de información entre entrenamiento y prueba.

---

## `smart_grid_energy.db`

Contiene información de:

- Subestaciones.
- Lecturas eléctricas.
- Telemetría climática.

Después de la limpieza se obtuvieron:

- **4,500,000 lecturas eléctricas únicas.**
- 800,000 registros climáticos únicos.

La base original no incluía directamente una etiqueta de carga nominal, elevada o crítica, por lo que se construyó una clasificación operativa utilizando solamente información del conjunto de entrenamiento.

---

# Fases del proyecto

## Fase 1 – ETL

Se realizó una auditoría de las bases para detectar:

- Registros duplicados.
- Valores nulos.
- Valores artificiales como:
  - `-999`
  - `-50`
  - `999999.9`
- Categorías escritas con diferentes formatos.
- Espacios innecesarios.
- Diferencias entre mayúsculas y minúsculas.
- Valores numéricos almacenados como texto.

Ejemplo encontrado en la base eléctrica:

```text
"217.35 V"
```

Fue convertido a:

```text
217.35
```

Las bases originales no son modificadas. Los scripts generan nuevas bases limpias dentro de la carpeta de salidas.

---

## Fase 2 – Caracterización de variables

Se generaron diferentes visualizaciones para comprender el comportamiento de los datos antes del entrenamiento.

Entre ellas:

- Distribución de clases.
- Histogramas.
- Gráficas de barras.
- Scatter plots.
- PCA en dos dimensiones.
- Análisis de variables relacionadas con fraude.
- Variables relacionadas con abandono.
- Variables físicas relacionadas con estabilidad eléctrica.

El PCA utilizado durante esta fase es únicamente exploratorio.

El PCA utilizado posteriormente para los experimentos se ajusta exclusivamente utilizando el conjunto de entrenamiento.

---

## Fase 3 – Entrenamiento y evaluación

Se entrenaron los siguientes algoritmos:

### Regresión Logística

Configuración:

```text
max_iter = 250
```

### XGBoost

Configuración principal:

```text
n_estimators máximo = 1000
learning_rate = 0.05
```

Se utiliza Early Stopping mediante el conjunto de validación.

### Red Neuronal

La Red Neuronal fue implementada mediante Backpropagation y Adam.

Se utilizó:

```text
mínimo = 50 épocas
máximo = 150 épocas
```

Durante el entrenamiento se registraron:

- `train_loss`
- `validation_loss`
- mejor época
- posible inicio de sobreajuste

---

# División de los datos

## Fraude

Se utilizó una división temporal:

```text
TRAIN:
Enero – Agosto de 2025

VALIDACIÓN:
Septiembre – Octubre de 2025

TEST:
Noviembre – Diciembre de 2025
```

Esto permite simular un escenario real donde se utilizan transacciones anteriores para predecir operaciones futuras.

---

## Churn

Se utilizó una división estratificada y determinista por usuario:

```text
70% Train
15% Validación
15% Test
```

La proporción de las clases se mantiene en los tres conjuntos.

---

## Energía

Se utilizó una división temporal:

```text
70% Train
15% Validación
15% Test
```

---

# Estructura del proyecto

```text
ProyectoParcial2/
│
├── 01_auditoria_bases_v2.py
├── 02_etl_fintech_v2.py
├── 03_etl_churn_v2.py
├── 04_etl_energy_v2.py
├── 05_caracterizacion_graficas_v2.py
├── 06_preparacion_splits_v2.py
│
├── fase3_common.py
│
├── 07_fase3_fraude.py
├── 08_fase3_churn.py
├── 09_fase3_energy.py
├── 10_resumen_resultados.py
│
├── fintech_fraud.db
├── ecommerce_churn_ltv.db
├── smart_grid_energy.db
│
└── salidas_parcial2/
    ├── 01_auditoria/
    ├── 02_etl/
    ├── 03_caracterizacion_graficas/
    ├── 04_splits/
    └── 05_fase3/
```

---

# Descripción de los scripts

## `01_auditoria_bases_v2.py`

Analiza las tres bases originales.

Detecta:

- Número de registros.
- IDs únicos.
- Duplicados.
- Valores nulos.
- Valores sentinela.
- Inconsistencias en variables categóricas.

No modifica las bases originales.

---

## `02_etl_fintech_v2.py`

Realiza la limpieza de la base de fraude.

Incluye:

- Eliminación de duplicados.
- Limpieza de clientes.
- Limpieza de comercios.
- Limpieza de transacciones.
- Normalización de categorías.
- Creación de variables temporales.
- Integración de las tablas.

---

## `03_etl_churn_v2.py`

Realiza la limpieza de la base de abandono.

Además, agrega todas las sesiones y órdenes de un usuario para obtener una sola fila por persona.

Genera variables como:

- Número de sesiones.
- Duración promedio.
- Tasa de rebote.
- Número de órdenes.
- Gasto total.
- Ticket promedio.
- Días de envío.
- Tasa de devoluciones.

---

## `04_etl_energy_v2.py`

Realiza la limpieza de la base eléctrica.

Incluye:

- Eliminación de duplicados.
- Conversión de voltajes almacenados como texto.
- Limpieza de corriente.
- Factor de potencia.
- Consumo.
- Variables climáticas.
- Normalización de zonas.
- Integración de clima con lecturas eléctricas.

---

## `05_caracterizacion_graficas_v2.py`

Genera las gráficas exploratorias de las tres bases.

Incluye:

- Distribuciones.
- Gráficas de barras.
- Scatter plots.
- PCA 2D.
- Una visualización 3D de fraude para analizar la interacción entre monto, hora y riesgo del comercio.

---

## `06_preparacion_splits_v2.py`

Genera las divisiones de:

- Train.
- Validation.
- Test.

Las divisiones se realizan de manera temporal o estratificada según las características de cada problema.

---

## `07_fase3_fraude.py`

Entrena:

- Regresión Logística.
- XGBoost.
- Red Neuronal.

También calcula:

- Precision-Recall.
- PR-AUC.
- Umbral operativo.
- Recall.
- Precision.
- False Positive Rate.
- Matrices de confusión.
- Evolución del Loss.
- Importancia de variables.

---

## `08_fase3_churn.py`

Entrena los tres modelos para abandono de clientes.

También analiza:

- Macro F1.
- PCA.
- Varianza explicada.
- Comparación de modelos completos contra PCA-5.
- Variables asociadas a la transición de riesgo.
- Falsos negativos por canal de adquisición.

---

## `09_fase3_energy.py`

Entrena los tres modelos para estabilidad de red eléctrica.

También analiza:

- Clase nominal.
- Clase elevada.
- Clase crítica.
- Recall y Precision de eventos críticos.
- PCA de variables físicas.
- Loadings.
- Infraestructura antigua frente a moderna.

---

## `10_resumen_resultados.py`

Lee los resultados obtenidos por los tres experimentos y muestra un resumen de las respuestas analíticas utilizadas posteriormente en el reporte final.

---

# Dependencias

El proyecto utiliza:

```text
Python 3
NumPy
Matplotlib
XGBoost
SQLite
```

SQLite forma parte de la biblioteca estándar de Python.

Para instalar las dependencias:

```bash
py -m pip install numpy matplotlib xgboost
```

No se utiliza `scikit-learn`.

---

# Orden de ejecución

Los scripts deben ejecutarse en el siguiente orden:

```bash
py 01_auditoria_bases_v2.py
py 02_etl_fintech_v2.py
py 03_etl_churn_v2.py
py 04_etl_energy_v2.py
py 05_caracterizacion_graficas_v2.py
py 06_preparacion_splits_v2.py
py 07_fase3_fraude.py
py 08_fase3_churn.py
py 09_fase3_energy.py
py 10_resumen_resultados.py
```

---

# Resultados principales

## Fraude

El modelo con mayor PR-AUC fue:

```text
XGBoost
PR-AUC = 0.225684
```

No fue posible encontrar un umbral que cumpliera simultáneamente:

```text
Recall >= 80%
FPR < 1.5%
```

Al alcanzar aproximadamente 80% de Recall, la tasa de falsos positivos aumentó a aproximadamente 55%.

---

## Churn

El mejor modelo fue:

```text
XGBoost
Macro F1 = 0.864406
```

Los primeros cinco componentes principales explicaron:

```text
55.85% de la varianza
```

La variable con mayor capacidad para discriminar la transición del riesgo fue:

```text
dias_envio_promedio
```

El canal con mayor tasa de falsos negativos de Clase 2 fue:

```text
Orgánico
FN Rate ≈ 12.29%
```

---

## Energía

La Red Neuronal obtuvo el mejor comportamiento general.

Para eventos críticos con temperatura superior a 30 °C en zonas industriales:

```text
Recall Clase 2 = 89.45%
Precision Clase 2 = 55.80%
```

El PCA mostró que las variables físicas más importantes fueron:

```text
1. corriente_a
2. temperatura_c
```

No se encontró evidencia de una mayor vulnerabilidad en las subestaciones instaladas antes de 2005.

---

# Definición de clases de energía

La base eléctrica original no contiene directamente una variable con clases 0, 1 y 2.

Por esta razón se utilizó `consumo_kwh` únicamente en el conjunto TRAIN para establecer los límites:

```text
Clase 0 – Nominal:
consumo <= 122.34

Clase 1 – Elevada:
122.34 < consumo <= 182.162

Clase 2 – Crítica:
consumo > 182.162
```

Una vez creada la variable objetivo, `consumo_kwh` fue eliminado de las variables utilizadas para entrenar los modelos.

Esto evita fuga de información.

---

# Salidas generadas

Los scripts generan automáticamente carpetas dentro de:

```text
salidas_parcial2/
```

Estas incluyen:

```text
01_auditoria/
02_etl/
03_caracterizacion_graficas/
04_splits/
05_fase3/
```

Dentro se almacenan:

- Bases limpias.
- CSV de auditoría.
- Gráficas.
- Matrices de confusión.
- Métricas.
- Resultados de PCA.
- Modelos.
- Archivos JSON de resultados.

---

# Nota sobre las bases de datos

Debido a que las bases de datos contienen varios millones de registros, los archivos `.db` pueden tener un tamaño considerable.

Si no se incluyen directamente en GitHub, deben colocarse manualmente en la carpeta raíz del proyecto antes de ejecutar los scripts:

```text
fintech_fraud.db
ecommerce_churn_ltv.db
smart_grid_energy.db
```

---

# Ejecución completa

Después de colocar las tres bases en la carpeta del proyecto:

```bash
py 01_auditoria_bases_v2.py
```

y continuar con los scripts en orden hasta:

```bash
py 10_resumen_resultados.py
```

El último script mostrará en consola un resumen de los principales resultados obtenidos.

---

## Autor

**Oscar Daniel Mota Hernández**  
Universidad Tecnológica de Querétaro  
IDGS 17  
2026