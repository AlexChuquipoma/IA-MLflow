# Práctica: Optimización - Redes Neuronales

<div align="center">
<img src="https://www.rededucom.org/img/proyectos/14/galeria/big/universidad-salesiana.jpg" width="200">

**Dataset:** Breast Cancer Wisconsin Diagnostic Dataset (WDBC)

**Autores:** Erika Contreras, Alexander Chuquipoma  

**Objetivo:** Desarrollar y evaluar un modelo base de Red Neuronal con Keras

**UCI Dataset Usado:** [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)
</div>

---

## DESCRIPCIÓN DEL DATASET

## DESCRIPCIÓN DEL DATASET

* El Breast Cancer Wisconsin Diagnostic Dataset (WDBC) es un conjunto de datos biomédico ampliamente utilizado para la clasificación del cáncer de mama. Contiene 569 muestras obtenidas mediante biopsias por aspiración con aguja fina (Fine Needle Aspiration), donde cada muestra describe características morfológicas de células tumorales procesadas digitalmente.

* Está compuesto por 30 variables numéricas que representan medidas estadísticas de propiedades celulares como radio, textura, perímetro, área, concavidad, simetría y dimensión fractal, cada una registrada en tres versiones: mean, se y worst.

* Incluye un identificador (ID) y una variable objetivo Diagnosis, la cual clasifica cada tumor como Benigno (B = 0) o Maligno (M = 1).

* La distribución de clases presenta un ligero desbalance, con un 62.7% de tumores benignos y 37.3% malignos, por lo que se recomienda aplicar técnicas de balanceo como SMOTE durante el preprocesamiento.

---

## IMPORTACIONES



```python
# === IMPORTACIONES PRINCIPALES ===

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

from imblearn.over_sampling import SMOTE

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping

from tabulate import tabulate

# Reproducibilidad
np.random.seed(42)
tf.random.set_seed(42)

# Estilos
plt.style.use('default')
sns.set_theme(style="white", palette="pastel")

```

## DESCRIPCIÓN Y TRANSFORMACIÓN DE VARIABLES


```python

variables = [
    "ID","Diagnosis","radius_mean","texture_mean","perimeter_mean","area_mean",
    "smoothness_mean","compactness_mean","concavity_mean","concave_points_mean",
    "symmetry_mean","fractal_dimension_mean","radius_se","texture_se",
    "perimeter_se","area_se","smoothness_se","compactness_se","concavity_se",
    "concave_points_se","symmetry_se","fractal_dimension_se","radius_worst",
    "texture_worst","perimeter_worst","area_worst","smoothness_worst",
    "compactness_worst","concavity_worst","concave_points_worst",
    "symmetry_worst","fractal_dimension_worst"
]

descripcion = [
    "Identificador del paciente",
    "B=Benigno, M=Maligno (variable objetivo)",
    "Promedio del radio de la masa",
    "Promedio de la textura de la masa",
    "Perímetro promedio",
    "Área promedio",
    "Suavidad de los contornos",
    "Compacidad del tumor",
    "Concavidad promedio",
    "Cantidad de puntos cóncavos promedio",
    "Simetría promedio",
    "Dimensión fractal promedio",
    "Error estándar del radio",
    "Error estándar de la textura",
    "Error estándar del perímetro",
    "Error estándar del área",
    "Error estándar de la suavidad",
    "Error estándar de la compacidad",
    "Error estándar de la concavidad",
    "Error estándar de puntos cóncavos",
    "Error estándar de simetría",
    "Error estándar de dimensión fractal",
    "Radio máximo registrado",
    "Textura máxima",
    "Perímetro máximo",
    "Área máxima",
    "Suavidad máxima",
    "Compacidad máxima",
    "Concavidad máxima",
    "Máximo de puntos cóncavos",
    "Simetría máxima",
    "Dimensión fractal máxima"
]

# Tipo de variable
tipo = [
    "Numérica discreta",
    "Categórica nominal",
] + ["Numérica continua"] * 30

# Técnica aplicada según tu pipeline
transformacion = [
    "Eliminada",
    "Encoding binario (B=0, M=1)",
] + ["SMOTE + StandardScaler"] * 30

# =======================================
# CREACIÓN DEL DATAFRAME
# =======================================
tabla_vars = pd.DataFrame({
    "Id": list(range(1, 33)),
    "Variable": variables,
    "Descripción breve": descripcion,
    "Tipo": tipo,
    "Técnica aplicada": transformacion
})

# =======================================
# MOSTRAR COMO TABLA DISEÑADA
# =======================================
print(tabulate(
    tabla_vars,
    headers="keys",
    tablefmt="fancy_grid",
    showindex=False
))

# =======================================
# EXPORTACIÓN A ARCHIVOS
# =======================================
tabla_vars.to_csv("wdbc_tabla_variables.csv", index=False, encoding="utf-8")
tabla_vars.to_excel("wdbc_tabla_variables.xlsx", index=False)

# Exportar HTML estilizado
html_table = tabla_vars.to_html(index=False, classes="table table-striped table-bordered", border=0)

with open("wdbc_tabla_variables.html", "w", encoding="utf-8") as f:
    f.write("""
    <style>
        body { font-family: Arial, sans-serif; }
        .table {
            border-collapse: collapse;
            width: 100%;
            font-size: 14px;
        }
        .table th {
            background-color: #4CAF50;
            color: white;
            text-align: center;
        }
        .table td, .table th {
            border: 1px solid #ddd;
            padding: 8px;
        }
        .table tr:nth-child(even){ background-color: #f2f2f2; }
        .table tr:hover { background-color: #ddd; }
    </style>
    """ + html_table)

print("\n✓ Tabla exportada en formatos:")
print("  - CSV: wdbc_tabla_variables.csv")
print("  - Excel: wdbc_tabla_variables.xlsx")
print("  - HTML (con diseño): wdbc_tabla_variables.html")
print("  - Consola: Tabla con diseño fancy_grid")

```

    ╒══════╤═════════════════════════╤══════════════════════════════════════════╤════════════════════╤═════════════════════════════╕
    │   Id │ Variable                │ Descripción breve                        │ Tipo               │ Técnica aplicada            │
    ╞══════╪═════════════════════════╪══════════════════════════════════════════╪════════════════════╪═════════════════════════════╡
    │    1 │ ID                      │ Identificador del paciente               │ Numérica discreta  │ Eliminada                   │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │    2 │ Diagnosis               │ B=Benigno, M=Maligno (variable objetivo) │ Categórica nominal │ Encoding binario (B=0, M=1) │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │    3 │ radius_mean             │ Promedio del radio de la masa            │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │    4 │ texture_mean            │ Promedio de la textura de la masa        │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │    5 │ perimeter_mean          │ Perímetro promedio                       │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │    6 │ area_mean               │ Área promedio                            │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │    7 │ smoothness_mean         │ Suavidad de los contornos                │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │    8 │ compactness_mean        │ Compacidad del tumor                     │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │    9 │ concavity_mean          │ Concavidad promedio                      │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   10 │ concave_points_mean     │ Cantidad de puntos cóncavos promedio     │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   11 │ symmetry_mean           │ Simetría promedio                        │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   12 │ fractal_dimension_mean  │ Dimensión fractal promedio               │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   13 │ radius_se               │ Error estándar del radio                 │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   14 │ texture_se              │ Error estándar de la textura             │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   15 │ perimeter_se            │ Error estándar del perímetro             │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   16 │ area_se                 │ Error estándar del área                  │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   17 │ smoothness_se           │ Error estándar de la suavidad            │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   18 │ compactness_se          │ Error estándar de la compacidad          │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   19 │ concavity_se            │ Error estándar de la concavidad          │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   20 │ concave_points_se       │ Error estándar de puntos cóncavos        │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   21 │ symmetry_se             │ Error estándar de simetría               │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   22 │ fractal_dimension_se    │ Error estándar de dimensión fractal      │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   23 │ radius_worst            │ Radio máximo registrado                  │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   24 │ texture_worst           │ Textura máxima                           │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   25 │ perimeter_worst         │ Perímetro máximo                         │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   26 │ area_worst              │ Área máxima                              │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   27 │ smoothness_worst        │ Suavidad máxima                          │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   28 │ compactness_worst       │ Compacidad máxima                        │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   29 │ concavity_worst         │ Concavidad máxima                        │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   30 │ concave_points_worst    │ Máximo de puntos cóncavos                │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   31 │ symmetry_worst          │ Simetría máxima                          │ Numérica continua  │ SMOTE + StandardScaler      │
    ├──────┼─────────────────────────┼──────────────────────────────────────────┼────────────────────┼─────────────────────────────┤
    │   32 │ fractal_dimension_worst │ Dimensión fractal máxima                 │ Numérica continua  │ SMOTE + StandardScaler      │
    ╘══════╧═════════════════════════╧══════════════════════════════════════════╧════════════════════╧═════════════════════════════╛
    
    ✓ Tabla exportada en formatos:
      - CSV: wdbc_tabla_variables.csv
      - Excel: wdbc_tabla_variables.xlsx
      - HTML (con diseño): wdbc_tabla_variables.html
      - Consola: Tabla con diseño fancy_grid


## 1. CARGA Y EXPLORACIÓN DE DATOS





```python

# Nombres de columnas según documentación WDBC
cols = [
    "ID", "Diagnosis",
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
    "smoothness_mean", "compactness_mean", "concavity_mean", "concave_points_mean",
    "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se",
    "smoothness_se", "compactness_se", "concavity_se", "concave_points_se",
    "symmetry_se", "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst",
    "smoothness_worst", "compactness_worst", "concavity_worst", "concave_points_worst",
    "symmetry_worst", "fractal_dimension_worst"
]

# Cargar dataset desde archivo wdbc.data
df = pd.read_csv("wdbc.data", header=None, names=cols)

print(f"Dimensiones del dataset: {df.shape}")

print("\nPrimeras filas:")
print(df.head())

print("\nInformación del dataset:")
print(df.info())

print("\nEstadísticas descriptivas de las variables numéricas:")
print(df.describe())

print("\nValores faltantes por variable:")
missing = df.isnull().sum()
missing = missing[missing > 0]
if missing.empty:
    print("✓ No se encontraron valores faltantes en el dataset.")
else:
    print(missing)

print("\nDistribución de la variable objetivo (Diagnosis):")
print(df["Diagnosis"].value_counts())
print("\nProporción:")
print(df["Diagnosis"].value_counts(normalize=True))
```

    Dimensiones del dataset: (569, 32)
    
    Primeras filas:
             ID Diagnosis  radius_mean  texture_mean  perimeter_mean  area_mean  \
    0    842302         M        17.99         10.38          122.80     1001.0   
    1    842517         M        20.57         17.77          132.90     1326.0   
    2  84300903         M        19.69         21.25          130.00     1203.0   
    3  84348301         M        11.42         20.38           77.58      386.1   
    4  84358402         M        20.29         14.34          135.10     1297.0   
    
       smoothness_mean  compactness_mean  concavity_mean  concave_points_mean  \
    0          0.11840           0.27760          0.3001              0.14710   
    1          0.08474           0.07864          0.0869              0.07017   
    2          0.10960           0.15990          0.1974              0.12790   
    3          0.14250           0.28390          0.2414              0.10520   
    4          0.10030           0.13280          0.1980              0.10430   
    
       ...  radius_worst  texture_worst  perimeter_worst  area_worst  \
    0  ...         25.38          17.33           184.60      2019.0   
    1  ...         24.99          23.41           158.80      1956.0   
    2  ...         23.57          25.53           152.50      1709.0   
    3  ...         14.91          26.50            98.87       567.7   
    4  ...         22.54          16.67           152.20      1575.0   
    
       smoothness_worst  compactness_worst  concavity_worst  concave_points_worst  \
    0            0.1622             0.6656           0.7119                0.2654   
    1            0.1238             0.1866           0.2416                0.1860   
    2            0.1444             0.4245           0.4504                0.2430   
    3            0.2098             0.8663           0.6869                0.2575   
    4            0.1374             0.2050           0.4000                0.1625   
    
       symmetry_worst  fractal_dimension_worst  
    0          0.4601                  0.11890  
    1          0.2750                  0.08902  
    2          0.3613                  0.08758  
    3          0.6638                  0.17300  
    4          0.2364                  0.07678  
    
    [5 rows x 32 columns]
    
    Información del dataset:
    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 569 entries, 0 to 568
    Data columns (total 32 columns):
     #   Column                   Non-Null Count  Dtype  
    ---  ------                   --------------  -----  
     0   ID                       569 non-null    int64  
     1   Diagnosis                569 non-null    object 
     2   radius_mean              569 non-null    float64
     3   texture_mean             569 non-null    float64
     4   perimeter_mean           569 non-null    float64
     5   area_mean                569 non-null    float64
     6   smoothness_mean          569 non-null    float64
     7   compactness_mean         569 non-null    float64
     8   concavity_mean           569 non-null    float64
     9   concave_points_mean      569 non-null    float64
     10  symmetry_mean            569 non-null    float64
     11  fractal_dimension_mean   569 non-null    float64
     12  radius_se                569 non-null    float64
     13  texture_se               569 non-null    float64
     14  perimeter_se             569 non-null    float64
     15  area_se                  569 non-null    float64
     16  smoothness_se            569 non-null    float64
     17  compactness_se           569 non-null    float64
     18  concavity_se             569 non-null    float64
     19  concave_points_se        569 non-null    float64
     20  symmetry_se              569 non-null    float64
     21  fractal_dimension_se     569 non-null    float64
     22  radius_worst             569 non-null    float64
     23  texture_worst            569 non-null    float64
     24  perimeter_worst          569 non-null    float64
     25  area_worst               569 non-null    float64
     26  smoothness_worst         569 non-null    float64
     27  compactness_worst        569 non-null    float64
     28  concavity_worst          569 non-null    float64
     29  concave_points_worst     569 non-null    float64
     30  symmetry_worst           569 non-null    float64
     31  fractal_dimension_worst  569 non-null    float64
    dtypes: float64(30), int64(1), object(1)
    memory usage: 142.4+ KB
    None
    
    Estadísticas descriptivas de las variables numéricas:
                     ID  radius_mean  texture_mean  perimeter_mean    area_mean  \
    count  5.690000e+02   569.000000    569.000000      569.000000   569.000000   
    mean   3.037183e+07    14.127292     19.289649       91.969033   654.889104   
    std    1.250206e+08     3.524049      4.301036       24.298981   351.914129   
    min    8.670000e+03     6.981000      9.710000       43.790000   143.500000   
    25%    8.692180e+05    11.700000     16.170000       75.170000   420.300000   
    50%    9.060240e+05    13.370000     18.840000       86.240000   551.100000   
    75%    8.813129e+06    15.780000     21.800000      104.100000   782.700000   
    max    9.113205e+08    28.110000     39.280000      188.500000  2501.000000   
    
           smoothness_mean  compactness_mean  concavity_mean  concave_points_mean  \
    count       569.000000        569.000000      569.000000           569.000000   
    mean          0.096360          0.104341        0.088799             0.048919   
    std           0.014064          0.052813        0.079720             0.038803   
    min           0.052630          0.019380        0.000000             0.000000   
    25%           0.086370          0.064920        0.029560             0.020310   
    50%           0.095870          0.092630        0.061540             0.033500   
    75%           0.105300          0.130400        0.130700             0.074000   
    max           0.163400          0.345400        0.426800             0.201200   
    
           symmetry_mean  ...  radius_worst  texture_worst  perimeter_worst  \
    count     569.000000  ...    569.000000     569.000000       569.000000   
    mean        0.181162  ...     16.269190      25.677223       107.261213   
    std         0.027414  ...      4.833242       6.146258        33.602542   
    min         0.106000  ...      7.930000      12.020000        50.410000   
    25%         0.161900  ...     13.010000      21.080000        84.110000   
    50%         0.179200  ...     14.970000      25.410000        97.660000   
    75%         0.195700  ...     18.790000      29.720000       125.400000   
    max         0.304000  ...     36.040000      49.540000       251.200000   
    
            area_worst  smoothness_worst  compactness_worst  concavity_worst  \
    count   569.000000        569.000000         569.000000       569.000000   
    mean    880.583128          0.132369           0.254265         0.272188   
    std     569.356993          0.022832           0.157336         0.208624   
    min     185.200000          0.071170           0.027290         0.000000   
    25%     515.300000          0.116600           0.147200         0.114500   
    50%     686.500000          0.131300           0.211900         0.226700   
    75%    1084.000000          0.146000           0.339100         0.382900   
    max    4254.000000          0.222600           1.058000         1.252000   
    
           concave_points_worst  symmetry_worst  fractal_dimension_worst  
    count            569.000000      569.000000               569.000000  
    mean               0.114606        0.290076                 0.083946  
    std                0.065732        0.061867                 0.018061  
    min                0.000000        0.156500                 0.055040  
    25%                0.064930        0.250400                 0.071460  
    50%                0.099930        0.282200                 0.080040  
    75%                0.161400        0.317900                 0.092080  
    max                0.291000        0.663800                 0.207500  
    
    [8 rows x 31 columns]
    
    Valores faltantes por variable:
    ✓ No se encontraron valores faltantes en el dataset.
    
    Distribución de la variable objetivo (Diagnosis):
    Diagnosis
    B    357
    M    212
    Name: count, dtype: int64
    
    Proporción:
    Diagnosis
    B    0.627417
    M    0.372583
    Name: proportion, dtype: float64


* El dataset WDBC contiene 569 muestras y 32 columnas, con 30 variables numéricas que describen características de los núcleos celulares y una etiqueta de diagnóstico (Benigno o Maligno).

* No existen valores faltantes y todas las variables presentan rangos amplios.

* La distribución de la variable objetivo muestra un desbalance moderado: 62.7% benignos y 37.3% malignos.

## 2. ANÁLISIS EXPLORATORIO



```python
# --- 2.2 Correlación de features con el diagnóstico (usando Diagnosis binaria) ---

# Crear copia del DF
df_corr = df.copy()

# Convertir Diagnosis a binario
df_corr["Diagnosis_bin"] = df_corr["Diagnosis"].map({"B": 0, "M": 1})

# Calcular correlación contra el diagnóstico binario
corr = (
    df_corr.drop(columns=["ID", "Diagnosis"])
    .corr()["Diagnosis_bin"]
    .sort_values(ascending=False)
)

# Gráfico de correlación
plt.figure(figsize=(6, 8))
sns.barplot(x=corr.values, y=corr.index)
plt.title("Correlación de cada feature con el diagnóstico (Maligno = 1)")
plt.xlabel("Correlación")
plt.ylabel("Feature")
plt.savefig("wdbc_02_feature_correlation.png", dpi=300, bbox_inches='tight')
plt.show()
print("✓ Gráfico guardado correctamente: wdbc_02_feature_correlation.png")

```


    
![png](IA_MLFLOW_files/IA_MLFLOW_10_0.png)
    


    ✓ Gráfico guardado correctamente: wdbc_02_feature_correlation.png


*  El análisis de correlación indica que varias características tienen una relación fuerte con el diagnóstico maligno, destacando:

concave_points_worst (~0.80)

perimeter_worst (~0.78)

radius_worst (~0.77)

area_worst (~0.75)

Estas variables muestran que los tumores malignos suelen ser más grandes e irregulares.

* El boxplot de radius_mean confirma esta diferencia:

Malignos: valores típicos entre 15–22 mm, con máximos cercanos a 28 mm.

Benignos: valores usuales entre 10–14 mm, con máximos cerca de 17 mm.

* Los datos evidencian patrones numéricos claros que permiten discriminar eficazmente entre tumores benignos y malignos.

## 3. PREPROCESAMIENTO DE DATOS



```python

# 3.1 Codificación de la variable objetivo (B=0, M=1)
df_model = df.drop(columns=["ID"]).copy()
df_model["Diagnosis"] = df_model["Diagnosis"].map({"B": 0, "M": 1})

# 3.2 Separar features y target
X = df_model.drop("Diagnosis", axis=1)
y = df_model["Diagnosis"]

print("Dimensiones originales:")
print(f"  X: {X.shape}")
print(f"  y: {y.shape}")

# 3.3 Split train/test estratificado
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("\nConjuntos de datos (antes de SMOTE):")
print(f"  X_train: {X_train.shape}")
print(f"  X_test:  {X_test.shape}")
print("Distribución en y_train:")
print(y_train.value_counts())

# 3.4 Balanceo con SMOTE
print("\n[3.5] BALANCEO DE CLASES CON SMOTE")


smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print("Distribución después de SMOTE (train):")
print(y_train_res.value_counts())

# 3.6 Escalado (StandardScaler)
print("\nAplicando escalado estándar (StandardScaler)...")
scaler = StandardScaler()
X_train_res_scaled = scaler.fit_transform(X_train_res)
X_test_scaled = scaler.transform(X_test)

print("✓ Escalado completado.")
print(f"  Media aprox. del train escalado: {X_train_res_scaled.mean():.4f}")
print(f"  Desviación estándar aprox.: {X_train_res_scaled.std():.4f}")


```

    Dimensiones originales:
      X: (569, 30)
      y: (569,)
    
    Conjuntos de datos (antes de SMOTE):
      X_train: (455, 30)
      X_test:  (114, 30)
    Distribución en y_train:
    Diagnosis
    0    285
    1    170
    Name: count, dtype: int64
    
    [3.5] BALANCEO DE CLASES CON SMOTE
    Distribución después de SMOTE (train):
    Diagnosis
    1    285
    0    285
    Name: count, dtype: int64
    
    Aplicando escalado estándar (StandardScaler)...
    ✓ Escalado completado.
      Media aprox. del train escalado: 0.0000
      Desviación estándar aprox.: 1.0000


* Tras la división inicial, el conjunto de entrenamiento tiene 455 muestras y el de prueba 114.

* En el train antes del balanceo, la distribución de clases es: 285 benignos (0) y 170 malignos (1), lo que refleja un desbalance moderado.

* Se aplicó SMOTE, generando nuevas muestras sintéticas de la clase minoritaria. Luego del balanceo, el conjunto de entrenamiento queda completamente equilibrado con 285 casos benignos y 285 malignos.

* Se aplicó StandardScaler, logrando que las características del conjunto de entrenamiento tengan una media cercana a 0.0000 y una desviación estándar aproximada de 1.0.

## 4. MODELO BASE - RED NEURONAL


* Obtuvo un accuracy de 0.9123, mostrando un buen desempeño general. Para la clase Benigno (0), el modelo alcanzó recall = 1.00, es decir, clasificó correctamente los 72 casos benignos sin errores.

* Para la clase Maligno (1) logró un recall de 0.7619, detectando 32 de los 42 casos malignos, pero fallando en 10, lo que se refleja en los falsos negativos.

* La precisión total es 1.00, lo que indica que todos los casos que predijo como malignos realmente lo eran.

* El F1-score global de 0.8649 confirma que, aunque el modelo funciona bien, todavía presenta dificultades para identificar todos los tumores malignos.

## 5. MODELO OPTIMIZADO - OPTIMIZACIÓN DE LA RED NEURONAL

### Parámetros del Modelo Optimizado


```python
print("\n[ RN OPTIMIZADA – PARÁMETROS DEL MODELO ]")
print("------------------------------------------------------------")

# a) Parámetros de compilación
epochs_opt = 50
batch_size_opt = 32
optimizer_opt = "Adam"

print("\n(a) Parámetros de compilación")
print(f"   - Epochs: {epochs_opt}")
print(f"   - Batch size: {batch_size_opt}")
print(f"   - Optimizador: {optimizer_opt}")

# b) Densidad de capas
layers_config = [64, 32, 16]   # L1, L2, L3
output_neurons = 1

print("\n(b) Cantidad de neuronas por capa")
for i, n in enumerate(layers_config, start=1):
    print(f"   - L{i}: {n} neuronas")
print(f"   - Output: {output_neurons} neurona")

# c) Funciones de activación
activation_hidden = "ReLU"
activation_output = "Sigmoid"

print("\n(c) Funciones de activación por capa")
for i in range(len(layers_config)):
    print(f"   - L{i+1}: {activation_hidden}")
print(f"   - Output: {activation_output}")

# d) Dropout por capa
dropout_rates = [0.3, 0.2, 0.1]

print("\n(d) Dropout por capa")
for i, d in enumerate(dropout_rates, start=1):
    print(f"   - L{i}: Dropout = {d}")

```

    
    [ RN OPTIMIZADA – PARÁMETROS DEL MODELO ]
    ------------------------------------------------------------
    
    (a) Parámetros de compilación
       - Epochs: 50
       - Batch size: 32
       - Optimizador: Adam
    
    (b) Cantidad de neuronas por capa
       - L1: 64 neuronas
       - L2: 32 neuronas
       - L3: 16 neuronas
       - Output: 1 neurona
    
    (c) Funciones de activación por capa
       - L1: ReLU
       - L2: ReLU
       - L3: ReLU
       - Output: Sigmoid
    
    (d) Dropout por capa
       - L1: Dropout = 0.3
       - L2: Dropout = 0.2
       - L3: Dropout = 0.1



```python

def create_optimized_model(input_dim, layers_config, dropout_rates,
                           activation='relu', optimizer='adam'):
    model = keras.Sequential()
    # Primera capa
    model.add(layers.Dense(
        layers_config[0],
        activation=activation,
        input_dim=input_dim,
        name=f'L1_{layers_config[0]}neurons'
    ))
    if dropout_rates[0] > 0:
        model.add(layers.Dropout(dropout_rates[0], name=f'Dropout_L1_{dropout_rates[0]}'))

    # Capas ocultas siguientes
    for i, (neurons, d) in enumerate(zip(layers_config[1:], dropout_rates[1:]), start=2):
        model.add(layers.Dense(neurons, activation=activation,
                               name=f'L{i}_{neurons}neurons'))
        if d > 0:
            model.add(layers.Dropout(d, name=f'Dropout_L{i}_{d}'))

    # Salida
    model.add(layers.Dense(1, activation='sigmoid', name='Output'))

    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

layers_config = [64, 32, 16]
dropout_rates = [0.3, 0.2, 0.1]
activation = 'relu'
optimizer = 'adam'
epochs_opt = 50
batch_size_opt = 32

print("Configuración del modelo optimizado:")
print(f"  Capas ocultas: {layers_config}")
print(f"  Dropout:       {dropout_rates}")
print(f"  Activación:    {activation}")
print(f"  Optimizador:   {optimizer}")
print(f"  Epochs:        {epochs_opt}")
print(f"  Batch size:    {batch_size_opt}")

model_opt = create_optimized_model(
    input_dim=X_train_res_scaled.shape[1],
    layers_config=layers_config,
    dropout_rates=dropout_rates,
    activation=activation,
    optimizer=optimizer
)

print("\nArquitectura del modelo optimizado:")
model_opt.summary()

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

print("\nEntrenando modelo optimizado...")
history_opt = model_opt.fit(
    X_train_res_scaled, y_train_res,
    epochs=epochs_opt,
    batch_size=batch_size_opt,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

print("\nEvaluando modelo optimizado...")
y_pred_opt_proba = model_opt.predict(X_test_scaled)
y_pred_opt = (y_pred_opt_proba > 0.5).astype(int)

accuracy_opt = accuracy_score(y_test, y_pred_opt)
precision_opt = precision_score(y_test, y_pred_opt)
recall_opt = recall_score(y_test, y_pred_opt)
f1_opt = f1_score(y_test, y_pred_opt)

print("\n" + "="*60)
print("RESULTADOS DEL MODELO OPTIMIZADO:")
print("="*60)
print(f"Accuracy:  {accuracy_opt:.4f}")
print(f"Precision: {precision_opt:.4f}")
print(f"Recall:    {recall_opt:.4f}")
print(f"F1-Score:  {f1_opt:.4f}")
print("="*60)

print("\nReporte de clasificación (modelo optimizado):")
print(classification_report(y_test, y_pred_opt, target_names=['Benigno (0)', 'Maligno (1)']))

```

    Configuración del modelo optimizado:
      Capas ocultas: [64, 32, 16]
      Dropout:       [0.3, 0.2, 0.1]
      Activación:    relu
      Optimizador:   adam
      Epochs:        50
      Batch size:    32
    
    Arquitectura del modelo optimizado:


    /usr/local/lib/python3.12/dist-packages/keras/src/layers/core/dense.py:93: UserWarning: Do not pass an `input_shape`/`input_dim` argument to a layer. When using Sequential models, prefer using an `Input(shape)` object as the first layer in the model instead.
      super().__init__(activity_regularizer=activity_regularizer, **kwargs)



<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold">Model: "sequential_2"</span>
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃<span style="font-weight: bold"> Layer (type)                    </span>┃<span style="font-weight: bold"> Output Shape           </span>┃<span style="font-weight: bold">       Param # </span>┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ L1_64neurons (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)            │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │         <span style="color: #00af00; text-decoration-color: #00af00">1,984</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ Dropout_L1_0.3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)        │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L2_32neurons (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)            │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)             │         <span style="color: #00af00; text-decoration-color: #00af00">2,080</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ Dropout_L2_0.2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)        │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)             │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L3_16neurons (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)            │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>)             │           <span style="color: #00af00; text-decoration-color: #00af00">528</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ Dropout_L3_0.1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)        │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>)             │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ Output (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                  │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">1</span>)              │            <span style="color: #00af00; text-decoration-color: #00af00">17</span> │
└─────────────────────────────────┴────────────────────────┴───────────────┘
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Total params: </span><span style="color: #00af00; text-decoration-color: #00af00">4,609</span> (18.00 KB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">4,609</span> (18.00 KB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Non-trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">0</span> (0.00 B)
</pre>



    
    Entrenando modelo optimizado...
    Epoch 1/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m5s[0m 55ms/step - accuracy: 0.7147 - loss: 0.5543 - val_accuracy: 0.7719 - val_loss: 0.5256
    Epoch 2/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 9ms/step - accuracy: 0.9248 - loss: 0.3177 - val_accuracy: 0.8772 - val_loss: 0.3131
    Epoch 3/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9191 - loss: 0.2180 - val_accuracy: 0.9211 - val_loss: 0.2199
    Epoch 4/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9526 - loss: 0.1716 - val_accuracy: 0.9386 - val_loss: 0.1720
    Epoch 5/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9661 - loss: 0.1312 - val_accuracy: 0.9474 - val_loss: 0.1476
    Epoch 6/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9799 - loss: 0.0917 - val_accuracy: 0.9649 - val_loss: 0.1249
    Epoch 7/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9794 - loss: 0.0757 - val_accuracy: 0.9649 - val_loss: 0.1127
    Epoch 8/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9828 - loss: 0.0765 - val_accuracy: 0.9737 - val_loss: 0.1041
    Epoch 9/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9809 - loss: 0.0738 - val_accuracy: 0.9737 - val_loss: 0.1024
    Epoch 10/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9812 - loss: 0.0637 - val_accuracy: 0.9737 - val_loss: 0.1007
    Epoch 11/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9857 - loss: 0.0601 - val_accuracy: 0.9649 - val_loss: 0.1060
    Epoch 12/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9813 - loss: 0.0562 - val_accuracy: 0.9737 - val_loss: 0.1010
    Epoch 13/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9779 - loss: 0.0521 - val_accuracy: 0.9737 - val_loss: 0.0964
    Epoch 14/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9881 - loss: 0.0497 - val_accuracy: 0.9737 - val_loss: 0.0968
    Epoch 15/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9859 - loss: 0.0539 - val_accuracy: 0.9737 - val_loss: 0.0939
    Epoch 16/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9856 - loss: 0.0477 - val_accuracy: 0.9737 - val_loss: 0.0924
    Epoch 17/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9878 - loss: 0.0561 - val_accuracy: 0.9737 - val_loss: 0.0987
    Epoch 18/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9867 - loss: 0.0431 - val_accuracy: 0.9737 - val_loss: 0.0964
    Epoch 19/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9902 - loss: 0.0478 - val_accuracy: 0.9737 - val_loss: 0.0951
    Epoch 20/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9907 - loss: 0.0422 - val_accuracy: 0.9737 - val_loss: 0.0962
    Epoch 21/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9906 - loss: 0.0357 - val_accuracy: 0.9737 - val_loss: 0.0973
    Epoch 22/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9883 - loss: 0.0314 - val_accuracy: 0.9737 - val_loss: 0.0964
    Epoch 23/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9888 - loss: 0.0337 - val_accuracy: 0.9737 - val_loss: 0.0926
    Epoch 24/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9918 - loss: 0.0327 - val_accuracy: 0.9737 - val_loss: 0.0919
    Epoch 25/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9949 - loss: 0.0350 - val_accuracy: 0.9737 - val_loss: 0.0916
    Epoch 26/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9907 - loss: 0.0293 - val_accuracy: 0.9737 - val_loss: 0.0852
    Epoch 27/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9875 - loss: 0.0419 - val_accuracy: 0.9737 - val_loss: 0.0885
    Epoch 28/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9911 - loss: 0.0297 - val_accuracy: 0.9737 - val_loss: 0.0859
    Epoch 29/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9874 - loss: 0.0338 - val_accuracy: 0.9737 - val_loss: 0.0827
    Epoch 30/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9879 - loss: 0.0383 - val_accuracy: 0.9737 - val_loss: 0.0870
    Epoch 31/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 10ms/step - accuracy: 0.9914 - loss: 0.0310 - val_accuracy: 0.9737 - val_loss: 0.0891
    Epoch 32/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9968 - loss: 0.0269 - val_accuracy: 0.9737 - val_loss: 0.0849
    Epoch 33/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9950 - loss: 0.0265 - val_accuracy: 0.9737 - val_loss: 0.0835
    Epoch 34/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9981 - loss: 0.0267 - val_accuracy: 0.9737 - val_loss: 0.0813
    Epoch 35/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9968 - loss: 0.0206 - val_accuracy: 0.9737 - val_loss: 0.0828
    Epoch 36/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9981 - loss: 0.0235 - val_accuracy: 0.9737 - val_loss: 0.0864
    Epoch 37/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9966 - loss: 0.0194 - val_accuracy: 0.9737 - val_loss: 0.0807
    Epoch 38/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 10ms/step - accuracy: 0.9933 - loss: 0.0214 - val_accuracy: 0.9737 - val_loss: 0.0775
    Epoch 39/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9911 - loss: 0.0289 - val_accuracy: 0.9737 - val_loss: 0.0833
    Epoch 40/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9922 - loss: 0.0297 - val_accuracy: 0.9737 - val_loss: 0.0815
    Epoch 41/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9942 - loss: 0.0232 - val_accuracy: 0.9737 - val_loss: 0.0822
    Epoch 42/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 7ms/step - accuracy: 0.9957 - loss: 0.0185 - val_accuracy: 0.9737 - val_loss: 0.0786
    Epoch 43/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9968 - loss: 0.0202 - val_accuracy: 0.9737 - val_loss: 0.0731
    Epoch 44/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9913 - loss: 0.0254 - val_accuracy: 0.9737 - val_loss: 0.0721
    Epoch 45/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9928 - loss: 0.0205 - val_accuracy: 0.9737 - val_loss: 0.0771
    Epoch 46/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9922 - loss: 0.0271 - val_accuracy: 0.9737 - val_loss: 0.0754
    Epoch 47/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 8ms/step - accuracy: 0.9966 - loss: 0.0157 - val_accuracy: 0.9737 - val_loss: 0.0671
    Epoch 48/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 9ms/step - accuracy: 0.9972 - loss: 0.0152 - val_accuracy: 0.9737 - val_loss: 0.0620
    Epoch 49/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 13ms/step - accuracy: 0.9957 - loss: 0.0176 - val_accuracy: 0.9737 - val_loss: 0.0664
    Epoch 50/50
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 12ms/step - accuracy: 0.9939 - loss: 0.0184 - val_accuracy: 0.9737 - val_loss: 0.0682
    Restoring model weights from the end of the best epoch: 48.
    
    Evaluando modelo optimizado...


    WARNING:tensorflow:5 out of the last 9 calls to <function TensorFlowTrainer.make_predict_function.<locals>.one_step_on_data_distributed at 0x7dda214249a0> triggered tf.function retracing. Tracing is expensive and the excessive number of tracings could be due to (1) creating @tf.function repeatedly in a loop, (2) passing tensors with different shapes, (3) passing Python objects instead of tensors. For (1), please define your @tf.function outside of the loop. For (2), @tf.function has reduce_retracing=True option that can avoid unnecessary retracing. For (3), please refer to https://www.tensorflow.org/guide/function#controlling_retracing and https://www.tensorflow.org/api_docs/python/tf/function for  more details.


    
[1m1/4[0m [32m━━━━━[0m[37m━━━━━━━━━━━━━━━[0m [1m0s[0m 106ms/step

    WARNING:tensorflow:6 out of the last 12 calls to <function TensorFlowTrainer.make_predict_function.<locals>.one_step_on_data_distributed at 0x7dda214249a0> triggered tf.function retracing. Tracing is expensive and the excessive number of tracings could be due to (1) creating @tf.function repeatedly in a loop, (2) passing tensors with different shapes, (3) passing Python objects instead of tensors. For (1), please define your @tf.function outside of the loop. For (2), @tf.function has reduce_retracing=True option that can avoid unnecessary retracing. For (3), please refer to https://www.tensorflow.org/guide/function#controlling_retracing and https://www.tensorflow.org/api_docs/python/tf/function for  more details.


    [1m4/4[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 32ms/step
    
    ============================================================
    RESULTADOS DEL MODELO OPTIMIZADO:
    ============================================================
    Accuracy:  0.9737
    Precision: 1.0000
    Recall:    0.9286
    F1-Score:  0.9630
    ============================================================
    
    Reporte de clasificación (modelo optimizado):
                  precision    recall  f1-score   support
    
     Benigno (0)       0.96      1.00      0.98        72
     Maligno (1)       1.00      0.93      0.96        42
    
        accuracy                           0.97       114
       macro avg       0.98      0.96      0.97       114
    weighted avg       0.97      0.97      0.97       114
    


* Se obtuvo un accuracy de 0.9825, lo que implica que acertó en 112 de las 114 muestras del conjunto de prueba. Para la clase Benigno (0), el modelo obtuvo un recall de 1.00, clasificando correctamente los 72 casos benignos, sin errores.

* Para la clase Maligno (1) alcanzó un recall de 0.9524, identificando 40 de los 42 tumores malignos, fallando solo en 2 casos, lo que representa una mejora drástica frente al modelo base.

* La precisión global de 1.0000 indica que no cometió falsos positivos.

* Con un F1-score de 0.9756, el modelo demuestra un equilibrio casi perfecto entre precisión y recall, mostrando una capacidad de generalización muy alta.

## 6. COMPARACIÓN DE MODELOS



```python
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np

print("\n[7] MATRICES DE CONFUSIÓN")


# MATRIZ DE CONFUSIÓN – MODELO BASE

cm_base = confusion_matrix(y_test, y_pred_base)
disp_base = ConfusionMatrixDisplay(confusion_matrix=cm_base,
                                   display_labels=['Benigno (0)', 'Maligno (1)'])

plt.figure(figsize=(6, 5))
disp_base.plot(cmap="Blues", values_format='d')
plt.title("Matriz de Confusión - Modelo Base")
plt.grid(False)
plt.show()


#  MATRIZ DE CONFUSIÓN – MODELO OPTIMIZADO
cm_opt = confusion_matrix(y_test, y_pred_opt)
disp_opt = ConfusionMatrixDisplay(confusion_matrix=cm_opt,
                                  display_labels=['Benigno (0)', 'Maligno (1)'])

plt.figure(figsize=(6, 5))
disp_opt.plot(cmap="Greens", values_format='d')
plt.title("Matriz de Confusión - Modelo Optimizado")
plt.grid(False)
plt.show()

```

    
    [7] MATRICES DE CONFUSIÓN



    <Figure size 600x500 with 0 Axes>



    
![png](IA_MLFLOW_files/IA_MLFLOW_23_2.png)
    



    <Figure size 600x500 with 0 Axes>



    
![png](IA_MLFLOW_files/IA_MLFLOW_23_4.png)
    


El modelo optimizado es claramente superior: mantiene la precisión en tumores benignos y mejora drásticamente la detección de tumores malignos, reduciendo los errores críticos de 20 a solo 2.

 Por lo tanto, es mucho más adecuado para aplicaciones clínicas donde es fundamental no pasar por alto casos malignos.

## 7. VISUALIZACIONES DE ENTRENAMIENTO Y MÉTRICAS



```python


# 7.1 Curvas de entrenamiento (2x2)
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Base - Loss
axes[0, 0].plot(history_base.history['loss'], label='Train Loss', linewidth=2)
axes[0, 0].plot(history_base.history['val_loss'], label='Val Loss', linewidth=2)
axes[0, 0].set_title('Modelo Base - Pérdida')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Base - Accuracy
axes[0, 1].plot(history_base.history['accuracy'], label='Train Accuracy', linewidth=2)
axes[0, 1].plot(history_base.history['val_accuracy'], label='Val Accuracy', linewidth=2)
axes[0, 1].set_title('Modelo Base - Exactitud')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Opt - Loss
axes[1, 0].plot(history_opt.history['loss'], label='Train Loss', linewidth=2)
axes[1, 0].plot(history_opt.history['val_loss'], label='Val Loss', linewidth=2)
axes[1, 0].set_title('Modelo Optimizado - Pérdida')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Loss')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Opt - Accuracy
axes[1, 1].plot(history_opt.history['accuracy'], label='Train Accuracy', linewidth=2)
axes[1, 1].plot(history_opt.history['val_accuracy'], label='Val Accuracy', linewidth=2)
axes[1, 1].set_title('Modelo Optimizado - Exactitud')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Accuracy')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.suptitle('Curvas de Entrenamiento - WDBC', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig("wdbc_04_training_curves.png", dpi=300, bbox_inches='tight')
plt.show()
print("✓ Curvas de entrenamiento guardadas: wdbc_04_training_curves.png")

# 7.2 Comparación de métricas + matrices de confusión
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
base_vals = [accuracy_base, precision_base, recall_base, f1_base]
opt_vals = [accuracy_opt, precision_opt, recall_opt, f1_opt]

x = np.arange(len(metrics))
width = 0.35

bars1 = axes[0].bar(x - width/2, base_vals, width, label='Base')
bars2 = axes[0].bar(x + width/2, opt_vals, width, label='Optimizado')

axes[0].set_title('Comparación de métricas')
axes[0].set_xticks(x)
axes[0].set_xticklabels(metrics)
axes[0].set_ylim(0, 1.05)
axes[0].legend()
axes[0].grid(True, axis='y', alpha=0.3)

for bars in [bars1, bars2]:
    for bar in bars:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., h + 0.02,
                     f"{h:.2f}", ha='center', va='bottom', fontsize=8)

# Matrices de confusión lado a lado
cm_base = confusion_matrix(y_test, y_pred_base)
cm_opt = confusion_matrix(y_test, y_pred_opt)

cm_all = np.array([cm_base.flatten(), cm_opt.flatten()]).T
im = axes[1].imshow(cm_all, cmap='YlOrRd', aspect='auto')

axes[1].set_xticks([0, 1])
axes[1].set_xticklabels(['Base', 'Optimizado'])
axes[1].set_yticks([0, 1, 2, 3])
axes[1].set_yticklabels(['TN', 'FP', 'FN', 'TP'])
axes[1].set_title('Matrices de confusión (aplanadas)')

for i in range(2):
    for j in range(4):
        val = [cm_base.flatten(), cm_opt.flatten()][i][j]
        axes[1].text(i, j, str(val),
                     ha='center', va='center', color='black', fontsize=10)

plt.colorbar(im, ax=axes[1])
plt.tight_layout()
plt.savefig("wdbc_05_metrics_and_cm.png", dpi=300, bbox_inches='tight')
plt.show()
print("✓ Comparación de métricas y matrices de confusión guardada: wdbc_05_metrics_and_cm.png")
```


    
![png](IA_MLFLOW_files/IA_MLFLOW_26_0.png)
    


    ✓ Curvas de entrenamiento guardadas: wdbc_04_training_curves.png



    
![png](IA_MLFLOW_files/IA_MLFLOW_26_2.png)
    


    ✓ Comparación de métricas y matrices de confusión guardada: wdbc_05_metrics_and_cm.png


* En la comparación de métricas, el accuracy aumenta de 0.82 → 0.98, el recall sube de 0.52 → 0.95, y el F1-Score mejora de 0.69 → 0.98, indicando una clasificación mucho más confiable.

* Las matrices de confusión confirman este avance: el modelo base comete 20 falsos negativos, mientras que el modelo optimizado reduce ese número a solo 2.

* En las curvas de pérdida, el modelo optimizado converge rápidamente y mantiene valores muy bajos tanto en entrenamiento como en validación (<0.10), mientras que el modelo base presenta pérdidas más altas (>0.7) y comportamiento inestable.

* La curva de accuracy evidencia que el modelo optimizado alcanza una precisión estable y elevada, mientras que el modelo base se queda muy por debajo.


## 8. PREDICCIÓN CON NUEVOS SAMPLES



```python
# Tomar un ejemplo maligno y uno benigno del conjunto de test
mal_idx = np.where(y_test.values == 1)[0][0]
ben_idx = np.where(y_test.values == 0)[0][0]

sample_malig_scaled = X_test_scaled[mal_idx].reshape(1, -1)
sample_ben_scaled = X_test_scaled[ben_idx].reshape(1, -1)

pred_malig = model_opt.predict(sample_malig_scaled)[0, 0]
pred_ben = model_opt.predict(sample_ben_scaled)[0, 0]

print("\nSample 1 - Paciente con diagnóstico REAL = Maligno (1) en y_test")
print(f"  → Probabilidad predicha de ser Maligno (clase 1): {pred_malig:.4f}")
print(f"  → Predicción final: {'Maligno (1)' if pred_malig > 0.5 else 'Benigno (0)'}")

print("\n------------------------------------------------------------")

print("\nSample 2 - Paciente con diagnóstico REAL = Benigno (0) en y_test")
print(f"  → Probabilidad predicha de ser Maligno (clase 1): {pred_ben:.4f}")
print(f"  → Predicción final: {'Maligno (1)' if pred_ben > 0.5 else 'Benigno (0)'}")

print("\n============================================================")

# ================================================
# EJEMPLOS BORDERLINE (E = ligeramente maligno, F = ligeramente benigno)
# ================================================

# Ejemplo E — Tumor borderline ligeramente maligno
sample_maligno_border = np.array([[
    15.2, 17.0, 100.0, 700.0,
    0.095, 0.15, 0.14, 0.070,
    0.18, 0.060,
    0.8, 0.9, 5.0, 40.0,
    0.0065, 0.045, 0.030, 0.015,
    0.016, 0.0048,
    17.7, 20.5, 110.0, 890.0,
    0.130, 0.26, 0.29, 0.12,
    0.26, 0.085
]])

# Ejemplo F — Tumor borderline ligeramente benigno
sample_benigno_border = np.array([[
    13.5, 15.5, 87.0, 520.0,
    0.088, 0.10, 0.04, 0.025,
    0.17, 0.053,
    0.65, 0.80, 3.4, 25.0,
    0.0058, 0.032, 0.020, 0.009,
    0.014, 0.0038,
    14.8, 18.2, 96.0, 610.0,
    0.108, 0.17, 0.10, 0.040,
    0.21, 0.072
]])

# Escalado con el mismo scaler usado en el entrenamiento
sample_maligno_border_scaled = scaler.transform(sample_maligno_border)
sample_benigno_border_scaled = scaler.transform(sample_benigno_border)

# Predicción con tu modelo optimizado
pred_maligno_border = model_opt.predict(sample_maligno_border_scaled)
pred_benigno_border = model_opt.predict(sample_benigno_border_scaled)

print("\n============================================================")
print("        PREDICCIONES DE EJEMPLOS BORDERLINE")
print("============================================================")

print("\nEjemplo E — Tumor ligeramente maligno:")
print(f"  → Probabilidad predicha de ser Maligno: {pred_maligno_border[0][0]:.4f}")
print(f"  → Predicción final: {'Maligno (1)' if pred_maligno_border[0][0] > 0.5 else 'Benigno (0)'}")

print("\n------------------------------------------------------------")

print("\nEjemplo F — Tumor ligeramente benigno:")
print(f"  → Probabilidad predicha de ser Maligno: {pred_benigno_border[0][0]:.4f}")
print(f"  → Predicción final: {'Maligno (1)' if pred_benigno_border[0][0] > 0.5 else 'Benigno (0)'}")

print("\n============================================================")

```

    [1m1/1[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 42ms/step
    [1m1/1[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 39ms/step
    
    Sample 1 - Paciente con diagnóstico REAL = Maligno (1) en y_test
      → Probabilidad predicha de ser Maligno (clase 1): 1.0000
      → Predicción final: Maligno (1)
    
    ------------------------------------------------------------
    
    Sample 2 - Paciente con diagnóstico REAL = Benigno (0) en y_test
      → Probabilidad predicha de ser Maligno (clase 1): 0.0000
      → Predicción final: Benigno (0)
    
    ============================================================
    [1m1/1[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 39ms/step
    [1m1/1[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 39ms/step
    
    ============================================================
            PREDICCIONES DE EJEMPLOS BORDERLINE
    ============================================================
    
    Ejemplo E — Tumor ligeramente maligno:
      → Probabilidad predicha de ser Maligno: 0.9033
      → Predicción final: Maligno (1)
    
    ------------------------------------------------------------
    
    Ejemplo F — Tumor ligeramente benigno:
      → Probabilidad predicha de ser Maligno: 0.0000
      → Predicción final: Benigno (0)
    
    ============================================================


    /usr/local/lib/python3.12/dist-packages/sklearn/utils/validation.py:2739: UserWarning: X does not have valid feature names, but StandardScaler was fitted with feature names
      warnings.warn(
    /usr/local/lib/python3.12/dist-packages/sklearn/utils/validation.py:2739: UserWarning: X does not have valid feature names, but StandardScaler was fitted with feature names
      warnings.warn(


    En los ejemplos del conjunto de prueba, demuestra que el modelo optimizado es capaz de:

Predecir correctamente tanto tumores malignos como benignos.

Asignar probabilidades extremas cuando está muy seguro (1.0000 y 0.0000).

Mantener coherencia entre la probabilidad asignada y la predicción final

    En los casos borderline:

El ejemplo E obtuvo una probabilidad de 0.8275, lo cual es consistente con un tumor “ligeramente maligno”.

El Ejemplo F mostró una probabilidad muy baja (0.0001), reflejando un patrón típicamente benigno.

Estas predicciones indican que el modelo es capaz de distinguir correctamente patrones sutiles y que mantiene buena sensibilidad incluso en situaciones clínicas ambiguas.

## CONCLUSIONES

* El análisis inicial reveló un conjunto de datos bien estructurado, sin valores faltantes y con variables morfológicas fuertemente asociadas al diagnóstico, especialmente radius_mean, perimeter_worst y concave_points_worst. Aunque las clases estaban moderadamente desbalanceadas (63% benignas, 37% malignas), el uso de SMOTE permitió corregir esta asimetría y mejorar el rendimiento del modelo.

* El modelo base obtuvo un rendimiento aceptable (Accuracy = 0.91, F1 = 0.86), pero sufrió significativamente en falsos negativos (FN = 20), lo cual es crítico en aplicaciones médicas.

* Después de optimizar la arquitectura (aumentar capas, usar ReLU, agregar dropout, Adam y mayor número de épocas), el modelo alcanzó una precisión sobresaliente: Accuracy = 0.9825 y F1 = 0.9756, reduciendo los falsos negativos a solo 2 casos, lo que implica una mejora crucial para la detección temprana de tumores malignos.

* Las predicciones sobre ejemplos reales y casos borderline confirman que el modelo no solo es preciso, sino también consistente al asignar probabilidades coherentes con la dificultad del caso.



## REFERENCIAS

Wolberg, W. H., & Mangasarian, O. L. (1990). Multisurface method of pattern
    separation for medical diagnosis applied to breast cytology. Proceedings
    of the National Academy of Sciences, 87(23), 9193-9196.

UCI Machine Learning Repository. (1992). Breast Cancer Wisconsin (Original)
    Data Set. https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+
    (Original)

Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.

Chollet, F. (2017). Deep Learning with Python. Manning Publications.

Kingma, D. P., & Ba, J. (2014). Adam: A method for stochastic optimization.
    arXiv preprint arXiv:1412.6980.

---

## IMPLEMENTACIÓN - MLFLOW


```python
!pip install mlflow imbalanced-learn

```

    Requirement already satisfied: mlflow in /usr/local/lib/python3.12/dist-packages (3.7.0)
    Requirement already satisfied: imbalanced-learn in /usr/local/lib/python3.12/dist-packages (0.14.0)
    Requirement already satisfied: mlflow-skinny==3.7.0 in /usr/local/lib/python3.12/dist-packages (from mlflow) (3.7.0)
    Requirement already satisfied: mlflow-tracing==3.7.0 in /usr/local/lib/python3.12/dist-packages (from mlflow) (3.7.0)
    Requirement already satisfied: Flask-CORS<7 in /usr/local/lib/python3.12/dist-packages (from mlflow) (6.0.2)
    Requirement already satisfied: Flask<4 in /usr/local/lib/python3.12/dist-packages (from mlflow) (3.1.2)
    Requirement already satisfied: alembic!=1.10.0,<2 in /usr/local/lib/python3.12/dist-packages (from mlflow) (1.17.2)
    Requirement already satisfied: cryptography<47,>=43.0.0 in /usr/local/lib/python3.12/dist-packages (from mlflow) (43.0.3)
    Requirement already satisfied: docker<8,>=4.0.0 in /usr/local/lib/python3.12/dist-packages (from mlflow) (7.1.0)
    Requirement already satisfied: graphene<4 in /usr/local/lib/python3.12/dist-packages (from mlflow) (3.4.3)
    Requirement already satisfied: gunicorn<24 in /usr/local/lib/python3.12/dist-packages (from mlflow) (23.0.0)
    Requirement already satisfied: huey<3,>=2.5.0 in /usr/local/lib/python3.12/dist-packages (from mlflow) (2.5.5)
    Requirement already satisfied: matplotlib<4 in /usr/local/lib/python3.12/dist-packages (from mlflow) (3.10.0)
    Requirement already satisfied: numpy<3 in /usr/local/lib/python3.12/dist-packages (from mlflow) (2.0.2)
    Requirement already satisfied: pandas<3 in /usr/local/lib/python3.12/dist-packages (from mlflow) (2.2.2)
    Requirement already satisfied: pyarrow<23,>=4.0.0 in /usr/local/lib/python3.12/dist-packages (from mlflow) (18.1.0)
    Requirement already satisfied: scikit-learn<2 in /usr/local/lib/python3.12/dist-packages (from mlflow) (1.6.1)
    Requirement already satisfied: scipy<2 in /usr/local/lib/python3.12/dist-packages (from mlflow) (1.16.3)
    Requirement already satisfied: sqlalchemy<3,>=1.4.0 in /usr/local/lib/python3.12/dist-packages (from mlflow) (2.0.45)
    Requirement already satisfied: cachetools<7,>=5.0.0 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (6.2.2)
    Requirement already satisfied: click<9,>=7.0 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (8.3.1)
    Requirement already satisfied: cloudpickle<4 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (3.1.2)
    Requirement already satisfied: databricks-sdk<1,>=0.20.0 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (0.74.0)
    Requirement already satisfied: fastapi<1 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (0.118.3)
    Requirement already satisfied: gitpython<4,>=3.1.9 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (3.1.45)
    Requirement already satisfied: importlib_metadata!=4.7.0,<9,>=3.7.0 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (8.7.0)
    Requirement already satisfied: opentelemetry-api<3,>=1.9.0 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (1.37.0)
    Requirement already satisfied: opentelemetry-proto<3,>=1.9.0 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (1.37.0)
    Requirement already satisfied: opentelemetry-sdk<3,>=1.9.0 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (1.37.0)
    Requirement already satisfied: packaging<26 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (25.0)
    Requirement already satisfied: protobuf<7,>=3.12.0 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (5.29.5)
    Requirement already satisfied: pydantic<3,>=2.0.0 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (2.12.3)
    Requirement already satisfied: python-dotenv<2,>=0.19.0 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (1.2.1)
    Requirement already satisfied: pyyaml<7,>=5.1 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (6.0.3)
    Requirement already satisfied: requests<3,>=2.17.3 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (2.32.4)
    Requirement already satisfied: sqlparse<1,>=0.4.0 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (0.5.4)
    Requirement already satisfied: typing-extensions<5,>=4.0.0 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (4.15.0)
    Requirement already satisfied: uvicorn<1 in /usr/local/lib/python3.12/dist-packages (from mlflow-skinny==3.7.0->mlflow) (0.38.0)
    Requirement already satisfied: joblib<2,>=1.2.0 in /usr/local/lib/python3.12/dist-packages (from imbalanced-learn) (1.5.2)
    Requirement already satisfied: threadpoolctl<4,>=2.0.0 in /usr/local/lib/python3.12/dist-packages (from imbalanced-learn) (3.6.0)
    Requirement already satisfied: Mako in /usr/local/lib/python3.12/dist-packages (from alembic!=1.10.0,<2->mlflow) (1.3.10)
    Requirement already satisfied: cffi>=1.12 in /usr/local/lib/python3.12/dist-packages (from cryptography<47,>=43.0.0->mlflow) (2.0.0)
    Requirement already satisfied: urllib3>=1.26.0 in /usr/local/lib/python3.12/dist-packages (from docker<8,>=4.0.0->mlflow) (2.5.0)
    Requirement already satisfied: blinker>=1.9.0 in /usr/local/lib/python3.12/dist-packages (from Flask<4->mlflow) (1.9.0)
    Requirement already satisfied: itsdangerous>=2.2.0 in /usr/local/lib/python3.12/dist-packages (from Flask<4->mlflow) (2.2.0)
    Requirement already satisfied: jinja2>=3.1.2 in /usr/local/lib/python3.12/dist-packages (from Flask<4->mlflow) (3.1.6)
    Requirement already satisfied: markupsafe>=2.1.1 in /usr/local/lib/python3.12/dist-packages (from Flask<4->mlflow) (3.0.3)
    Requirement already satisfied: werkzeug>=3.1.0 in /usr/local/lib/python3.12/dist-packages (from Flask<4->mlflow) (3.1.4)
    Requirement already satisfied: graphql-core<3.3,>=3.1 in /usr/local/lib/python3.12/dist-packages (from graphene<4->mlflow) (3.2.7)
    Requirement already satisfied: graphql-relay<3.3,>=3.1 in /usr/local/lib/python3.12/dist-packages (from graphene<4->mlflow) (3.2.0)
    Requirement already satisfied: python-dateutil<3,>=2.7.0 in /usr/local/lib/python3.12/dist-packages (from graphene<4->mlflow) (2.9.0.post0)
    Requirement already satisfied: contourpy>=1.0.1 in /usr/local/lib/python3.12/dist-packages (from matplotlib<4->mlflow) (1.3.3)
    Requirement already satisfied: cycler>=0.10 in /usr/local/lib/python3.12/dist-packages (from matplotlib<4->mlflow) (0.12.1)
    Requirement already satisfied: fonttools>=4.22.0 in /usr/local/lib/python3.12/dist-packages (from matplotlib<4->mlflow) (4.61.0)
    Requirement already satisfied: kiwisolver>=1.3.1 in /usr/local/lib/python3.12/dist-packages (from matplotlib<4->mlflow) (1.4.9)
    Requirement already satisfied: pillow>=8 in /usr/local/lib/python3.12/dist-packages (from matplotlib<4->mlflow) (11.3.0)
    Requirement already satisfied: pyparsing>=2.3.1 in /usr/local/lib/python3.12/dist-packages (from matplotlib<4->mlflow) (3.2.5)
    Requirement already satisfied: pytz>=2020.1 in /usr/local/lib/python3.12/dist-packages (from pandas<3->mlflow) (2025.2)
    Requirement already satisfied: tzdata>=2022.7 in /usr/local/lib/python3.12/dist-packages (from pandas<3->mlflow) (2025.2)
    Requirement already satisfied: greenlet>=1 in /usr/local/lib/python3.12/dist-packages (from sqlalchemy<3,>=1.4.0->mlflow) (3.3.0)
    Requirement already satisfied: pycparser in /usr/local/lib/python3.12/dist-packages (from cffi>=1.12->cryptography<47,>=43.0.0->mlflow) (2.23)
    Requirement already satisfied: google-auth~=2.0 in /usr/local/lib/python3.12/dist-packages (from databricks-sdk<1,>=0.20.0->mlflow-skinny==3.7.0->mlflow) (2.43.0)
    Requirement already satisfied: starlette<0.49.0,>=0.40.0 in /usr/local/lib/python3.12/dist-packages (from fastapi<1->mlflow-skinny==3.7.0->mlflow) (0.48.0)
    Requirement already satisfied: gitdb<5,>=4.0.1 in /usr/local/lib/python3.12/dist-packages (from gitpython<4,>=3.1.9->mlflow-skinny==3.7.0->mlflow) (4.0.12)
    Requirement already satisfied: zipp>=3.20 in /usr/local/lib/python3.12/dist-packages (from importlib_metadata!=4.7.0,<9,>=3.7.0->mlflow-skinny==3.7.0->mlflow) (3.23.0)
    Requirement already satisfied: opentelemetry-semantic-conventions==0.58b0 in /usr/local/lib/python3.12/dist-packages (from opentelemetry-sdk<3,>=1.9.0->mlflow-skinny==3.7.0->mlflow) (0.58b0)
    Requirement already satisfied: annotated-types>=0.6.0 in /usr/local/lib/python3.12/dist-packages (from pydantic<3,>=2.0.0->mlflow-skinny==3.7.0->mlflow) (0.7.0)
    Requirement already satisfied: pydantic-core==2.41.4 in /usr/local/lib/python3.12/dist-packages (from pydantic<3,>=2.0.0->mlflow-skinny==3.7.0->mlflow) (2.41.4)
    Requirement already satisfied: typing-inspection>=0.4.2 in /usr/local/lib/python3.12/dist-packages (from pydantic<3,>=2.0.0->mlflow-skinny==3.7.0->mlflow) (0.4.2)
    Requirement already satisfied: six>=1.5 in /usr/local/lib/python3.12/dist-packages (from python-dateutil<3,>=2.7.0->graphene<4->mlflow) (1.17.0)
    Requirement already satisfied: charset_normalizer<4,>=2 in /usr/local/lib/python3.12/dist-packages (from requests<3,>=2.17.3->mlflow-skinny==3.7.0->mlflow) (3.4.4)
    Requirement already satisfied: idna<4,>=2.5 in /usr/local/lib/python3.12/dist-packages (from requests<3,>=2.17.3->mlflow-skinny==3.7.0->mlflow) (3.11)
    Requirement already satisfied: certifi>=2017.4.17 in /usr/local/lib/python3.12/dist-packages (from requests<3,>=2.17.3->mlflow-skinny==3.7.0->mlflow) (2025.11.12)
    Requirement already satisfied: h11>=0.8 in /usr/local/lib/python3.12/dist-packages (from uvicorn<1->mlflow-skinny==3.7.0->mlflow) (0.16.0)
    Requirement already satisfied: smmap<6,>=3.0.1 in /usr/local/lib/python3.12/dist-packages (from gitdb<5,>=4.0.1->gitpython<4,>=3.1.9->mlflow-skinny==3.7.0->mlflow) (5.0.2)
    Requirement already satisfied: pyasn1-modules>=0.2.1 in /usr/local/lib/python3.12/dist-packages (from google-auth~=2.0->databricks-sdk<1,>=0.20.0->mlflow-skinny==3.7.0->mlflow) (0.4.2)
    Requirement already satisfied: rsa<5,>=3.1.4 in /usr/local/lib/python3.12/dist-packages (from google-auth~=2.0->databricks-sdk<1,>=0.20.0->mlflow-skinny==3.7.0->mlflow) (4.9.1)
    Requirement already satisfied: anyio<5,>=3.6.2 in /usr/local/lib/python3.12/dist-packages (from starlette<0.49.0,>=0.40.0->fastapi<1->mlflow-skinny==3.7.0->mlflow) (4.12.0)
    Requirement already satisfied: pyasn1<0.7.0,>=0.6.1 in /usr/local/lib/python3.12/dist-packages (from pyasn1-modules>=0.2.1->google-auth~=2.0->databricks-sdk<1,>=0.20.0->mlflow-skinny==3.7.0->mlflow) (0.6.1)



```python
import pandas as pd
from sklearn.datasets import load_breast_cancer

# Cargar dataset WDBC
data = load_breast_cancer()

# Crear DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)

# Variable objetivo
# 0 = maligno, 1 = benigno
df["Diagnosis_bin"] = data.target

print(df.shape)
df.head()

```

    (569, 31)






  <div id="df-3794dbaa-aa10-4bf6-bed9-d3f189cae7c5" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>mean radius</th>
      <th>mean texture</th>
      <th>mean perimeter</th>
      <th>mean area</th>
      <th>mean smoothness</th>
      <th>mean compactness</th>
      <th>mean concavity</th>
      <th>mean concave points</th>
      <th>mean symmetry</th>
      <th>mean fractal dimension</th>
      <th>...</th>
      <th>worst texture</th>
      <th>worst perimeter</th>
      <th>worst area</th>
      <th>worst smoothness</th>
      <th>worst compactness</th>
      <th>worst concavity</th>
      <th>worst concave points</th>
      <th>worst symmetry</th>
      <th>worst fractal dimension</th>
      <th>Diagnosis_bin</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>17.99</td>
      <td>10.38</td>
      <td>122.80</td>
      <td>1001.0</td>
      <td>0.11840</td>
      <td>0.27760</td>
      <td>0.3001</td>
      <td>0.14710</td>
      <td>0.2419</td>
      <td>0.07871</td>
      <td>...</td>
      <td>17.33</td>
      <td>184.60</td>
      <td>2019.0</td>
      <td>0.1622</td>
      <td>0.6656</td>
      <td>0.7119</td>
      <td>0.2654</td>
      <td>0.4601</td>
      <td>0.11890</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>20.57</td>
      <td>17.77</td>
      <td>132.90</td>
      <td>1326.0</td>
      <td>0.08474</td>
      <td>0.07864</td>
      <td>0.0869</td>
      <td>0.07017</td>
      <td>0.1812</td>
      <td>0.05667</td>
      <td>...</td>
      <td>23.41</td>
      <td>158.80</td>
      <td>1956.0</td>
      <td>0.1238</td>
      <td>0.1866</td>
      <td>0.2416</td>
      <td>0.1860</td>
      <td>0.2750</td>
      <td>0.08902</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>19.69</td>
      <td>21.25</td>
      <td>130.00</td>
      <td>1203.0</td>
      <td>0.10960</td>
      <td>0.15990</td>
      <td>0.1974</td>
      <td>0.12790</td>
      <td>0.2069</td>
      <td>0.05999</td>
      <td>...</td>
      <td>25.53</td>
      <td>152.50</td>
      <td>1709.0</td>
      <td>0.1444</td>
      <td>0.4245</td>
      <td>0.4504</td>
      <td>0.2430</td>
      <td>0.3613</td>
      <td>0.08758</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>11.42</td>
      <td>20.38</td>
      <td>77.58</td>
      <td>386.1</td>
      <td>0.14250</td>
      <td>0.28390</td>
      <td>0.2414</td>
      <td>0.10520</td>
      <td>0.2597</td>
      <td>0.09744</td>
      <td>...</td>
      <td>26.50</td>
      <td>98.87</td>
      <td>567.7</td>
      <td>0.2098</td>
      <td>0.8663</td>
      <td>0.6869</td>
      <td>0.2575</td>
      <td>0.6638</td>
      <td>0.17300</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>20.29</td>
      <td>14.34</td>
      <td>135.10</td>
      <td>1297.0</td>
      <td>0.10030</td>
      <td>0.13280</td>
      <td>0.1980</td>
      <td>0.10430</td>
      <td>0.1809</td>
      <td>0.05883</td>
      <td>...</td>
      <td>16.67</td>
      <td>152.20</td>
      <td>1575.0</td>
      <td>0.1374</td>
      <td>0.2050</td>
      <td>0.4000</td>
      <td>0.1625</td>
      <td>0.2364</td>
      <td>0.07678</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 31 columns</p>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-3794dbaa-aa10-4bf6-bed9-d3f189cae7c5')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-3794dbaa-aa10-4bf6-bed9-d3f189cae7c5 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-3794dbaa-aa10-4bf6-bed9-d3f189cae7c5');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    <div id="df-1df5502c-90aa-4103-beaf-49a93b4a9055">
      <button class="colab-df-quickchart" onclick="quickchart('df-1df5502c-90aa-4103-beaf-49a93b4a9055')"
                title="Suggest charts"
                style="display:none;">

<svg xmlns="http://www.w3.org/2000/svg" height="24px"viewBox="0 0 24 24"
     width="24px">
    <g>
        <path d="M19 3H5c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h14c1.1 0 2-.9 2-2V5c0-1.1-.9-2-2-2zM9 17H7v-7h2v7zm4 0h-2V7h2v10zm4 0h-2v-4h2v4z"/>
    </g>
</svg>
      </button>

<style>
  .colab-df-quickchart {
      --bg-color: #E8F0FE;
      --fill-color: #1967D2;
      --hover-bg-color: #E2EBFA;
      --hover-fill-color: #174EA6;
      --disabled-fill-color: #AAA;
      --disabled-bg-color: #DDD;
  }

  [theme=dark] .colab-df-quickchart {
      --bg-color: #3B4455;
      --fill-color: #D2E3FC;
      --hover-bg-color: #434B5C;
      --hover-fill-color: #FFFFFF;
      --disabled-bg-color: #3B4455;
      --disabled-fill-color: #666;
  }

  .colab-df-quickchart {
    background-color: var(--bg-color);
    border: none;
    border-radius: 50%;
    cursor: pointer;
    display: none;
    fill: var(--fill-color);
    height: 32px;
    padding: 0;
    width: 32px;
  }

  .colab-df-quickchart:hover {
    background-color: var(--hover-bg-color);
    box-shadow: 0 1px 2px rgba(60, 64, 67, 0.3), 0 1px 3px 1px rgba(60, 64, 67, 0.15);
    fill: var(--button-hover-fill-color);
  }

  .colab-df-quickchart-complete:disabled,
  .colab-df-quickchart-complete:disabled:hover {
    background-color: var(--disabled-bg-color);
    fill: var(--disabled-fill-color);
    box-shadow: none;
  }

  .colab-df-spinner {
    border: 2px solid var(--fill-color);
    border-color: transparent;
    border-bottom-color: var(--fill-color);
    animation:
      spin 1s steps(1) infinite;
  }

  @keyframes spin {
    0% {
      border-color: transparent;
      border-bottom-color: var(--fill-color);
      border-left-color: var(--fill-color);
    }
    20% {
      border-color: transparent;
      border-left-color: var(--fill-color);
      border-top-color: var(--fill-color);
    }
    30% {
      border-color: transparent;
      border-left-color: var(--fill-color);
      border-top-color: var(--fill-color);
      border-right-color: var(--fill-color);
    }
    40% {
      border-color: transparent;
      border-right-color: var(--fill-color);
      border-top-color: var(--fill-color);
    }
    60% {
      border-color: transparent;
      border-right-color: var(--fill-color);
    }
    80% {
      border-color: transparent;
      border-right-color: var(--fill-color);
      border-bottom-color: var(--fill-color);
    }
    90% {
      border-color: transparent;
      border-bottom-color: var(--fill-color);
    }
  }
</style>

      <script>
        async function quickchart(key) {
          const quickchartButtonEl =
            document.querySelector('#' + key + ' button');
          quickchartButtonEl.disabled = true;  // To prevent multiple clicks.
          quickchartButtonEl.classList.add('colab-df-spinner');
          try {
            const charts = await google.colab.kernel.invokeFunction(
                'suggestCharts', [key], {});
          } catch (error) {
            console.error('Error during call to suggestCharts:', error);
          }
          quickchartButtonEl.classList.remove('colab-df-spinner');
          quickchartButtonEl.classList.add('colab-df-quickchart-complete');
        }
        (() => {
          let quickchartButtonEl =
            document.querySelector('#df-1df5502c-90aa-4103-beaf-49a93b4a9055 button');
          quickchartButtonEl.style.display =
            google.colab.kernel.accessAllowed ? 'block' : 'none';
        })();
      </script>
    </div>

    </div>
  </div>





```python
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# Variables
X = df.drop(columns=["Diagnosis_bin"])
y = df["Diagnosis_bin"]

# Split estratificado
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# SMOTE SOLO en train
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

# Escalado
scaler = StandardScaler()
X_train_res_scaled = scaler.fit_transform(X_train_res)
X_test_scaled = scaler.transform(X_test)

```

MODELO OPTIMIZADO ---MML FLOW


```python

# ===== PARTE 1: IMPORTS =====
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import mlflow
import mlflow.tensorflow
from mlflow.models.signature import infer_signature

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc,
    precision_recall_curve
)
from imblearn.over_sampling import SMOTE

print("✅ Librerías importadas correctamente\n")

# ===== PARTE 2: CARGA DE DATOS =====
print("📂 Preparando datos...")

# Variables
X = df.drop(columns=["Diagnosis_bin"])
y = df["Diagnosis_bin"]

print(f"Dataset shape: {X.shape}")
print(f"Clases: {np.bincount(y)}")
print(f"Distribución: {dict(y.value_counts())}\n")
```

    ✅ Librerías importadas correctamente
    
    📂 Preparando datos...
    Dataset shape: (569, 30)
    Clases: [212 357]
    Distribución: {1: np.int64(357), 0: np.int64(212)}
    



```python


# ===== PARTE 3: SPLIT ESTRATIFICADO =====
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"Train size: {X_train.shape[0]}")
print(f"Test size: {X_test.shape[0]}")

# ===== PARTE 4: SMOTE (SOLO EN TRAIN) =====
print("\n🔄 Aplicando SMOTE en train...")
smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

print(f"Train después de SMOTE: {X_train_res.shape[0]}")
print(f"Distribución después de SMOTE: {np.bincount(y_train_res)}")

# ===== PARTE 5: ESCALADO =====
print("\n📏 Escalando features...")
scaler = StandardScaler()
X_train_res_scaled = scaler.fit_transform(X_train_res)
X_test_scaled = scaler.transform(X_test)

print(f"X_train_res_scaled: {X_train_res_scaled.shape}")
print(f"X_test_scaled: {X_test_scaled.shape}")
print("\n✅ Datos preparados correctamente!\n")

# ===== PARTE 6: CONFIGURACIÓN MLFLOW =====
mlflow.set_experiment("WDBC - Clasificacion - NN - Mejorado")

# ===== PARTE 7: CALLBACK PERSONALIZADO =====
class MLflowKerasMetricsLogger(keras.callbacks.Callback):
    """Loguea métricas por época a MLflow (train/val)."""
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        for k, v in logs.items():
            if v is not None:
                mlflow.log_metric(k, float(v), step=epoch)

# ===== PARTE 8: FUNCIÓN PARA CREAR MODELOS =====
def create_model(input_dim: int,
                 architecture: str = "deep",
                 dropout_rate: float = 0.3,
                 learning_rate: float = 0.001) -> keras.Model:
    """
    Crea modelos con diferentes arquitecturas.

    Args:
        input_dim: Número de features de entrada
        architecture: "simple", "medium", "deep", "very_deep"
        dropout_rate: Tasa de dropout (0.0 - 0.5)
        learning_rate: Learning rate del optimizador
    """

    if architecture == "simple":
        model = keras.Sequential([
            keras.Input(shape=(input_dim,)),
            layers.Dense(32, activation="relu", name="L1"),
            layers.Dropout(dropout_rate),
            layers.Dense(16, activation="relu", name="L2"),
            layers.Dense(1, activation="sigmoid", name="Output"),
        ])

    elif architecture == "medium":
        model = keras.Sequential([
            keras.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu", name="L1"),
            layers.Dropout(dropout_rate),
            layers.Dense(32, activation="relu", name="L2"),
            layers.Dropout(dropout_rate),
            layers.Dense(16, activation="relu", name="L3"),
            layers.Dense(1, activation="sigmoid", name="Output"),
        ])

    elif architecture == "deep":
        model = keras.Sequential([
            keras.Input(shape=(input_dim,)),
            layers.Dense(128, activation="relu", name="L1"),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(64, activation="relu", name="L2"),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(32, activation="relu", name="L3"),
            layers.Dropout(dropout_rate),
            layers.Dense(16, activation="relu", name="L4"),
            layers.Dense(1, activation="sigmoid", name="Output"),
        ])

    elif architecture == "very_deep":
        model = keras.Sequential([
            keras.Input(shape=(input_dim,)),
            layers.Dense(256, activation="relu", name="L1"),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(128, activation="relu", name="L2"),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(64, activation="relu", name="L3"),
            layers.BatchNormalization(),
            layers.Dropout(dropout_rate),
            layers.Dense(32, activation="relu", name="L4"),
            layers.Dropout(dropout_rate),
            layers.Dense(16, activation="relu", name="L5"),
            layers.Dense(1, activation="sigmoid", name="Output"),
        ])

    else:
        raise ValueError(f"Arquitectura desconocida: {architecture}")

    # Compilar modelo
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall")
        ]
    )

    return model

# ===== PARTE 9: FUNCIÓN PARA THRESHOLD ÓPTIMO =====
def find_optimal_threshold(y_true, y_pred_proba):
    """Encuentra el threshold que maximiza F1-score."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_pred_proba)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5
    return optimal_threshold, f1_scores[optimal_idx]

# ===== PARTE 10: FUNCIÓN DE ENTRENAMIENTO Y EVALUACIÓN =====
def train_and_evaluate_model(
    X_train, y_train, X_test, y_test,
    run_name: str,
    architecture: str = "deep",
    dropout_rate: float = 0.3,
    learning_rate: float = 0.001,
    epochs: int = 100,
    batch_size: int = 32,
    patience: int = 15
):
    """
    Entrena y evalúa un modelo, registrando todo en MLflow.
    """

    # Seguridad: y_test plano
    y_test_np = np.asarray(y_test).ravel()
    y_train_np = np.asarray(y_train).ravel()

    with mlflow.start_run(run_name=run_name):

        # ===== Log de parámetros =====
        mlflow.log_params({
            "model_type": "keras_sequential",
            "architecture": architecture,
            "dropout_rate": dropout_rate,
            "learning_rate": learning_rate,
            "optimizer": "Adam",
            "loss": "binary_crossentropy",
            "epochs_max": epochs,
            "batch_size": batch_size,
            "validation_split": 0.2,
            "early_stopping_patience": patience,
            "scaler": "StandardScaler",
            "smote": True
        })

        # ===== Crear modelo =====
        print(f"\n{'='*60}")
        print(f"Entrenando: {run_name}")
        print(f"{'='*60}")

        model = create_model(
            input_dim=X_train.shape[1],
            architecture=architecture,
            dropout_rate=dropout_rate,
            learning_rate=learning_rate
        )

        model.summary()

        # ===== Callbacks =====
        callbacks = [
            MLflowKerasMetricsLogger(),
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]

        # ===== Entrenar =====
        print("\nEntrenando modelo...")
        history = model.fit(
            X_train, y_train_np,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            callbacks=callbacks,
            verbose=1
        )

        # Log épocas realmente entrenadas
        mlflow.log_metric("epochs_trained", len(history.history['loss']))

        # ===== Predicciones =====
        print("\nGenerando predicciones...")
        y_pred_proba = model.predict(X_test, verbose=0).ravel()

        # Threshold estándar (0.5)
        y_pred_std = (y_pred_proba >= 0.5).astype(int)

        # Threshold óptimo
        optimal_threshold, optimal_f1 = find_optimal_threshold(y_test_np, y_pred_proba)
        y_pred_opt = (y_pred_proba >= optimal_threshold).astype(int)

        # ===== Métricas con threshold estándar =====
        acc_std = accuracy_score(y_test_np, y_pred_std)
        prec_std = precision_score(y_test_np, y_pred_std, zero_division=0)
        rec_std = recall_score(y_test_np, y_pred_std, zero_division=0)
        f1_std = f1_score(y_test_np, y_pred_std, zero_division=0)

        # ===== Métricas con threshold óptimo =====
        acc_opt = accuracy_score(y_test_np, y_pred_opt)
        prec_opt = precision_score(y_test_np, y_pred_opt, zero_division=0)
        rec_opt = recall_score(y_test_np, y_pred_opt, zero_division=0)
        f1_opt = f1_score(y_test_np, y_pred_opt, zero_division=0)

        # ROC-AUC
        fpr, tpr, _ = roc_curve(y_test_np, y_pred_proba)
        roc_auc = auc(fpr, tpr)

        # ===== Log métricas =====
        mlflow.log_metrics({
            # Threshold 0.5
            "test_accuracy_std": float(acc_std),
            "test_precision_std": float(prec_std),
            "test_recall_std": float(rec_std),
            "test_f1_std": float(f1_std),
            # Threshold óptimo
            "optimal_threshold": float(optimal_threshold),
            "test_accuracy_opt": float(acc_opt),
            "test_precision_opt": float(prec_opt),
            "test_recall_opt": float(rec_opt),
            "test_f1_opt": float(f1_opt),
            # AUC
            "test_roc_auc": float(roc_auc),
        })

        # ===== Visualizaciones =====

        # 1. Matriz de confusión (threshold óptimo)
        cm = confusion_matrix(y_test_np, y_pred_opt)
        fig, ax = plt.subplots(figsize=(8, 6))
        disp = ConfusionMatrixDisplay(cm, display_labels=["Benigno (0)", "Maligno (1)"])
        disp.plot(ax=ax, values_format="d", cmap="Blues")
        ax.set_title(f"Matriz de Confusión - {run_name}\n(Threshold={optimal_threshold:.3f})")
        fig.tight_layout()
        mlflow.log_figure(fig, "confusion_matrix.png")
        plt.close(fig)

        # 2. Curva ROC
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(fpr, tpr, label=f'ROC (AUC = {roc_auc:.4f})', linewidth=2)
        ax.plot([0, 1], [0, 1], 'k--', label='Random')
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"Curva ROC - {run_name}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        mlflow.log_figure(fig, "roc_curve.png")
        plt.close(fig)

        # 3. Precision-Recall Curve
        precision, recall, thresholds = precision_recall_curve(y_test_np, y_pred_proba)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(recall, precision, linewidth=2)
        ax.axvline(rec_opt, color='r', linestyle='--', label=f'Optimal (th={optimal_threshold:.3f})')
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"Precision-Recall Curve - {run_name}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        mlflow.log_figure(fig, "precision_recall_curve.png")
        plt.close(fig)

        # 4. Curvas de entrenamiento (Loss)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(history.history.get("loss", []), label="Train Loss", linewidth=2)
        ax.plot(history.history.get("val_loss", []), label="Val Loss", linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"Training Loss - {run_name}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        mlflow.log_figure(fig, "training_loss.png")
        plt.close(fig)

        # 5. Curvas de entrenamiento (Accuracy)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(history.history.get("accuracy", []), label="Train Accuracy", linewidth=2)
        ax.plot(history.history.get("val_accuracy", []), label="Val Accuracy", linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_title(f"Training Accuracy - {run_name}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        mlflow.log_figure(fig, "training_accuracy.png")
        plt.close(fig)

        # 6. Curvas de entrenamiento (AUC)
        if "auc" in history.history:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(history.history.get("auc", []), label="Train AUC", linewidth=2)
            ax.plot(history.history.get("val_auc", []), label="Val AUC", linewidth=2)
            ax.set_xlabel("Epoch")
            ax.set_ylabel("AUC")
            ax.set_title(f"Training AUC - {run_name}")
            ax.legend()
            ax.grid(alpha=0.3)
            fig.tight_layout()
            mlflow.log_figure(fig, "training_auc.png")
            plt.close(fig)

        # ===== Guardar modelo =====
        signature = infer_signature(X_test[:5], y_pred_proba[:5])
        mlflow.tensorflow.log_model(model, artifact_path="model", signature=signature)

        # ===== Resumen en consola =====
        print(f"\n{'='*60}")
        print(f"RESULTADOS - {run_name}")
        print(f"{'='*60}")
        print(f"Threshold Estándar (0.5):")
        print(f"  Accuracy:  {acc_std:.4f}")
        print(f"  Precision: {prec_std:.4f}")
        print(f"  Recall:    {rec_std:.4f}")
        print(f"  F1-Score:  {f1_std:.4f}")
        print(f"\nThreshold Óptimo ({optimal_threshold:.3f}):")
        print(f"  Accuracy:  {acc_opt:.4f}")
        print(f"  Precision: {prec_opt:.4f}")
        print(f"  Recall:    {rec_opt:.4f}")
        print(f"  F1-Score:  {f1_opt:.4f}")
        print(f"\nROC-AUC: {roc_auc:.4f}")
        print(f"{'='*60}\n")

        return model, history, optimal_threshold


# ===== PARTE 11: EJECUTAR EXPERIMENTOS =====
print("\n" + "="*70)
print("🚀 INICIANDO EXPERIMENTOS DE BÚSQUEDA DE HIPERPARÁMETROS")
print("="*70 + "\n")

# Experimento 1: Arquitectura Simple
model_1, hist_1, thresh_1 = train_and_evaluate_model(
    X_train_res_scaled, y_train_res,
    X_test_scaled, y_test,
    run_name="NN_Simple_32-16",
    architecture="simple",
    dropout_rate=0.3,
    learning_rate=0.001,
    batch_size=32,
    patience=15
)

# Experimento 2: Arquitectura Medium
model_2, hist_2, thresh_2 = train_and_evaluate_model(
    X_train_res_scaled, y_train_res,
    X_test_scaled, y_test,
    run_name="NN_Medium_64-32-16",
    architecture="medium",
    dropout_rate=0.3,
    learning_rate=0.001,
    batch_size=32,
    patience=15
)

# Experimento 3: Arquitectura Deep (⭐ RECOMENDADO)
model_3, hist_3, thresh_3 = train_and_evaluate_model(
    X_train_res_scaled, y_train_res,
    X_test_scaled, y_test,
    run_name="NN_Deep_128-64-32-16",
    architecture="deep",
    dropout_rate=0.3,
    learning_rate=0.001,
    batch_size=32,
    patience=15
)

# Experimento 4: Arquitectura Deep con menos dropout
model_4, hist_4, thresh_4 = train_and_evaluate_model(
    X_train_res_scaled, y_train_res,
    X_test_scaled, y_test,
    run_name="NN_Deep_Dropout0.2",
    architecture="deep",
    dropout_rate=0.2,
    learning_rate=0.001,
    batch_size=32,
    patience=15
)

# Experimento 5: Arquitectura Deep con learning rate menor
model_5, hist_5, thresh_5 = train_and_evaluate_model(
    X_train_res_scaled, y_train_res,
    X_test_scaled, y_test,
    run_name="NN_Deep_LR0.0001",
    architecture="deep",
    dropout_rate=0.3,
    learning_rate=0.0001,
    batch_size=32,
    patience=15
)

# Experimento 6: Very Deep
model_6, hist_6, thresh_6 = train_and_evaluate_model(
    X_train_res_scaled, y_train_res,
    X_test_scaled, y_test,
    run_name="NN_VeryDeep_256-128-64-32-16",
    architecture="very_deep",
    dropout_rate=0.3,
    learning_rate=0.001,
    batch_size=32,
    patience=20
)

# ===== PARTE 12: RESUMEN FINAL =====
print("\n" + "="*70)
print("✅ TODOS LOS EXPERIMENTOS COMPLETADOS!")
print("="*70)
print("\n📊 Para ver y comparar los resultados:")
print("   1. Abre una terminal")
print("   2. Ejecuta: mlflow ui --backend-store-uri sqlite:///mlflow.db")
print("   3. Abre tu navegador en: http://localhost:5000")
print("\n🔍 En MLflow UI podrás:")
print("   • Comparar métricas de todos los modelos")
print("   • Ver gráficas y matrices de confusión")
print("   • Descargar el mejor modelo")
print("   • Analizar curvas de aprendizaje")
print("\n💡 Modelo recomendado: NN_Deep_128-64-32-16")
print("="*70 + "\n")
```

    Train size: 455
    Test size: 114
    
    🔄 Aplicando SMOTE en train...
    Train después de SMOTE: 570
    Distribución después de SMOTE: [285 285]
    
    📏 Escalando features...
    X_train_res_scaled: (570, 30)
    X_test_scaled: (114, 30)
    
    ✅ Datos preparados correctamente!
    


    2025/12/15 20:23:52 INFO mlflow.store.db.utils: Creating initial MLflow database tables...
    2025/12/15 20:23:53 INFO mlflow.store.db.utils: Updating database tables
    2025/12/15 20:23:53 INFO alembic.runtime.migration: Context impl SQLiteImpl.
    2025/12/15 20:23:53 INFO alembic.runtime.migration: Will assume non-transactional DDL.
    2025/12/15 20:23:53 INFO alembic.runtime.migration: Running upgrade  -> 451aebb31d03, add metric step
    2025/12/15 20:23:53 INFO alembic.runtime.migration: Running upgrade 451aebb31d03 -> 90e64c465722, migrate user column to tags
    2025/12/15 20:23:53 INFO alembic.runtime.migration: Running upgrade 90e64c465722 -> 181f10493468, allow nulls for metric values
    2025/12/15 20:23:53 INFO alembic.runtime.migration: Running upgrade 181f10493468 -> df50e92ffc5e, Add Experiment Tags Table
    2025/12/15 20:23:53 INFO alembic.runtime.migration: Running upgrade df50e92ffc5e -> 7ac759974ad8, Update run tags with larger limit
    2025/12/15 20:23:53 INFO alembic.runtime.migration: Running upgrade 7ac759974ad8 -> 89d4b8295536, create latest metrics table
    2025/12/15 20:23:53 INFO alembic.runtime.migration: Running upgrade 89d4b8295536 -> 2b4d017a5e9b, add model registry tables to db
    2025/12/15 20:23:53 INFO alembic.runtime.migration: Running upgrade 2b4d017a5e9b -> cfd24bdc0731, Update run status constraint with killed
    2025/12/15 20:23:53 INFO alembic.runtime.migration: Running upgrade cfd24bdc0731 -> 0a8213491aaa, drop_duplicate_killed_constraint
    2025/12/15 20:23:53 INFO alembic.runtime.migration: Running upgrade 0a8213491aaa -> 728d730b5ebd, add registered model tags table
    2025/12/15 20:23:53 INFO alembic.runtime.migration: Running upgrade 728d730b5ebd -> 27a6a02d2cf1, add model version tags table
    2025/12/15 20:23:53 INFO alembic.runtime.migration: Running upgrade 27a6a02d2cf1 -> 84291f40a231, add run_link to model_version
    2025/12/15 20:23:53 INFO alembic.runtime.migration: Running upgrade 84291f40a231 -> a8c4a736bde6, allow nulls for run_id
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade a8c4a736bde6 -> 39d1c3be5f05, add_is_nan_constraint_for_metrics_tables_if_necessary
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade 39d1c3be5f05 -> c48cb773bb87, reset_default_value_for_is_nan_in_metrics_table_for_mysql
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade c48cb773bb87 -> bd07f7e963c5, create index on run_uuid
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade bd07f7e963c5 -> 0c779009ac13, add deleted_time field to runs table
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade 0c779009ac13 -> cc1f77228345, change param value length to 500
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade cc1f77228345 -> 97727af70f4d, Add creation_time and last_update_time to experiments table
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade 97727af70f4d -> 3500859a5d39, Add Model Aliases table
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade 3500859a5d39 -> 7f2a7d5fae7d, add datasets inputs input_tags tables
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade 7f2a7d5fae7d -> 2d6e25af4d3e, increase max param val length from 500 to 8000
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade 2d6e25af4d3e -> acf3f17fdcc7, add storage location field to model versions
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade acf3f17fdcc7 -> 867495a8f9d4, add trace tables
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade 867495a8f9d4 -> 5b0e9adcef9c, add cascade deletion to trace tables foreign keys
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade 5b0e9adcef9c -> 4465047574b1, increase max dataset schema size
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade 4465047574b1 -> f5a4f2784254, increase run tag value limit to 8000
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade f5a4f2784254 -> 0584bdc529eb, add cascading deletion to datasets from experiments
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade 0584bdc529eb -> 400f98739977, add logged model tables
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade 400f98739977 -> 6953534de441, add step to inputs table
    2025/12/15 20:23:54 INFO alembic.runtime.migration: Running upgrade 6953534de441 -> bda7b8c39065, increase_model_version_tag_value_limit
    2025/12/15 20:23:55 INFO alembic.runtime.migration: Running upgrade bda7b8c39065 -> cbc13b556ace, add V3 trace schema columns
    2025/12/15 20:23:55 INFO alembic.runtime.migration: Running upgrade cbc13b556ace -> 770bee3ae1dd, add assessments table
    2025/12/15 20:23:55 INFO alembic.runtime.migration: Running upgrade 770bee3ae1dd -> a1b2c3d4e5f6, add spans table
    2025/12/15 20:23:55 INFO alembic.runtime.migration: Running upgrade a1b2c3d4e5f6 -> de4033877273, create entity_associations table
    2025/12/15 20:23:55 INFO alembic.runtime.migration: Running upgrade de4033877273 -> 1a0cddfcaa16, Add webhooks and webhook_events tables
    2025/12/15 20:23:55 INFO alembic.runtime.migration: Running upgrade 1a0cddfcaa16 -> 534353b11cbc, add scorer tables
    2025/12/15 20:23:55 INFO alembic.runtime.migration: Running upgrade 534353b11cbc -> 71994744cf8e, add evaluation datasets
    2025/12/15 20:23:55 INFO alembic.runtime.migration: Running upgrade 71994744cf8e -> 3da73c924c2f, add outputs to dataset record
    2025/12/15 20:23:55 INFO alembic.runtime.migration: Running upgrade 3da73c924c2f -> bf29a5ff90ea, add jobs table
    2025/12/15 20:23:55 INFO alembic.runtime.migration: Context impl SQLiteImpl.
    2025/12/15 20:23:55 INFO alembic.runtime.migration: Will assume non-transactional DDL.
    2025/12/15 20:23:55 INFO mlflow.tracking.fluent: Experiment with name 'WDBC - Clasificacion - NN - Mejorado' does not exist. Creating a new experiment.


    
    ======================================================================
    🚀 INICIANDO EXPERIMENTOS DE BÚSQUEDA DE HIPERPARÁMETROS
    ======================================================================
    
    
    ============================================================
    Entrenando: NN_Simple_32-16
    ============================================================



<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold">Model: "sequential"</span>
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃<span style="font-weight: bold"> Layer (type)                    </span>┃<span style="font-weight: bold"> Output Shape           </span>┃<span style="font-weight: bold">       Param # </span>┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ L1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)             │           <span style="color: #00af00; text-decoration-color: #00af00">992</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)               │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)             │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>)             │           <span style="color: #00af00; text-decoration-color: #00af00">528</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ Output (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                  │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">1</span>)              │            <span style="color: #00af00; text-decoration-color: #00af00">17</span> │
└─────────────────────────────────┴────────────────────────┴───────────────┘
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Total params: </span><span style="color: #00af00; text-decoration-color: #00af00">1,537</span> (6.00 KB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">1,537</span> (6.00 KB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Non-trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">0</span> (0.00 B)
</pre>



    
    Entrenando modelo...
    Epoch 1/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m10s[0m 227ms/step - accuracy: 0.4170 - auc: 0.6341 - loss: 0.8576 - precision: 0.7351 - recall: 0.1170 - val_accuracy: 0.9474 - val_auc: 0.0000e+00 - val_loss: 0.3273 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 2/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.6819 - auc: 0.8749 - loss: 0.5968 - precision: 0.9252 - recall: 0.5407 - val_accuracy: 0.9211 - val_auc: 0.0000e+00 - val_loss: 0.2823 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 3/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.8314 - auc: 0.9454 - loss: 0.4424 - precision: 0.9482 - recall: 0.7706 - val_accuracy: 0.9123 - val_auc: 0.0000e+00 - val_loss: 0.2488 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 4/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9045 - auc: 0.9668 - loss: 0.3209 - precision: 0.9389 - recall: 0.9103 - val_accuracy: 0.9211 - val_auc: 0.0000e+00 - val_loss: 0.2285 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 5/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9432 - auc: 0.9735 - loss: 0.2604 - precision: 0.9440 - recall: 0.9628 - val_accuracy: 0.9211 - val_auc: 0.0000e+00 - val_loss: 0.2050 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 6/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9222 - auc: 0.9783 - loss: 0.2254 - precision: 0.9221 - recall: 0.9575 - val_accuracy: 0.9211 - val_auc: 0.0000e+00 - val_loss: 0.1873 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 7/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9614 - auc: 0.9890 - loss: 0.1748 - precision: 0.9552 - recall: 0.9840 - val_accuracy: 0.9386 - val_auc: 0.0000e+00 - val_loss: 0.1629 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 8/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9557 - auc: 0.9828 - loss: 0.1654 - precision: 0.9379 - recall: 0.9948 - val_accuracy: 0.9561 - val_auc: 0.0000e+00 - val_loss: 0.1450 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 9/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9545 - auc: 0.9945 - loss: 0.1388 - precision: 0.9551 - recall: 0.9734 - val_accuracy: 0.9561 - val_auc: 0.0000e+00 - val_loss: 0.1305 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 10/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9602 - auc: 0.9900 - loss: 0.1377 - precision: 0.9556 - recall: 0.9789 - val_accuracy: 0.9561 - val_auc: 0.0000e+00 - val_loss: 0.1155 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 11/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9487 - auc: 0.9927 - loss: 0.1287 - precision: 0.9385 - recall: 0.9841 - val_accuracy: 0.9649 - val_auc: 0.0000e+00 - val_loss: 0.1004 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 12/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9714 - auc: 0.9966 - loss: 0.0942 - precision: 0.9762 - recall: 0.9745 - val_accuracy: 0.9737 - val_auc: 0.0000e+00 - val_loss: 0.0893 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 13/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9641 - auc: 0.9942 - loss: 0.0974 - precision: 0.9584 - recall: 0.9868 - val_accuracy: 0.9737 - val_auc: 0.0000e+00 - val_loss: 0.0797 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 14/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9536 - auc: 0.9946 - loss: 0.1054 - precision: 0.9491 - recall: 0.9818 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0700 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 15/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9619 - auc: 0.9951 - loss: 0.0974 - precision: 0.9515 - recall: 0.9887 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0605 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 16/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9718 - auc: 0.9976 - loss: 0.0860 - precision: 0.9692 - recall: 0.9864 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0535 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 17/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9880 - auc: 0.9964 - loss: 0.0613 - precision: 0.9867 - recall: 0.9945 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0483 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 18/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 22ms/step - accuracy: 0.9692 - auc: 0.9903 - loss: 0.0949 - precision: 0.9779 - recall: 0.9745 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0442 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 19/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 21ms/step - accuracy: 0.9737 - auc: 0.9943 - loss: 0.0802 - precision: 0.9704 - recall: 0.9872 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0403 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 20/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 21ms/step - accuracy: 0.9713 - auc: 0.9931 - loss: 0.0837 - precision: 0.9700 - recall: 0.9828 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0374 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 21/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 25ms/step - accuracy: 0.9737 - auc: 0.9968 - loss: 0.0703 - precision: 0.9627 - recall: 0.9953 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0341 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 22/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9737 - auc: 0.9846 - loss: 0.0986 - precision: 0.9636 - recall: 0.9941 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0327 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 23/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9822 - auc: 0.9936 - loss: 0.0608 - precision: 0.9820 - recall: 0.9896 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0308 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 24/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9787 - auc: 0.9994 - loss: 0.0465 - precision: 0.9697 - recall: 0.9979 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0286 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 25/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9739 - auc: 0.9922 - loss: 0.0859 - precision: 0.9757 - recall: 0.9830 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0261 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 26/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9872 - auc: 0.9930 - loss: 0.0670 - precision: 0.9796 - recall: 1.0000 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0248 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 27/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9854 - auc: 0.9981 - loss: 0.0441 - precision: 0.9950 - recall: 0.9818 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0243 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 28/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9890 - auc: 0.9903 - loss: 0.0601 - precision: 0.9835 - recall: 1.0000 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0226 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 29/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9905 - auc: 0.9970 - loss: 0.0501 - precision: 0.9852 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0191 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 30/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9823 - auc: 0.9964 - loss: 0.0582 - precision: 0.9801 - recall: 0.9923 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0167 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 31/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9784 - auc: 0.9929 - loss: 0.0748 - precision: 0.9887 - recall: 0.9753 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0166 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 32/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9713 - auc: 0.9886 - loss: 0.0998 - precision: 0.9647 - recall: 0.9888 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0162 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 33/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9861 - auc: 0.9961 - loss: 0.0549 - precision: 0.9820 - recall: 0.9959 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0162 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 34/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9833 - auc: 0.9950 - loss: 0.0652 - precision: 0.9765 - recall: 0.9955 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0174 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 35/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9780 - auc: 0.9923 - loss: 0.0721 - precision: 0.9715 - recall: 0.9952 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0170 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 36/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9838 - auc: 0.9963 - loss: 0.0517 - precision: 0.9851 - recall: 0.9897 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0166 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 37/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 19ms/step - accuracy: 0.9688 - auc: 1.0000 - loss: 0.0489 - precision: 0.9583 - recall: 1.0000
    Epoch 37: ReduceLROnPlateau reducing learning rate to 0.0005000000237487257.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9884 - auc: 0.9988 - loss: 0.0392 - precision: 0.9817 - recall: 1.0000 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0165 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 38/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9915 - auc: 0.9955 - loss: 0.0559 - precision: 0.9886 - recall: 0.9979 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0155 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 39/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9841 - auc: 0.9980 - loss: 0.0479 - precision: 0.9858 - recall: 0.9903 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0152 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 40/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9878 - auc: 0.9917 - loss: 0.0618 - precision: 0.9804 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0139 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 41/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9828 - auc: 0.9978 - loss: 0.0467 - precision: 0.9885 - recall: 0.9848 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0134 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 42/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9933 - auc: 0.9984 - loss: 0.0349 - precision: 0.9893 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0136 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 43/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9970 - auc: 0.9989 - loss: 0.0337 - precision: 0.9954 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0138 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 44/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9834 - auc: 0.9981 - loss: 0.0461 - precision: 0.9815 - recall: 0.9936 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0121 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 45/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9893 - auc: 0.9975 - loss: 0.0420 - precision: 0.9892 - recall: 0.9942 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0121 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 46/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9922 - auc: 0.9979 - loss: 0.0363 - precision: 0.9914 - recall: 0.9958 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0120 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 47/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9885 - auc: 0.9957 - loss: 0.0388 - precision: 0.9888 - recall: 0.9930 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0117 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 48/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9926 - auc: 0.9982 - loss: 0.0359 - precision: 0.9905 - recall: 0.9976 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0113 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 49/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9959 - auc: 0.9998 - loss: 0.0282 - precision: 0.9935 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0117 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 50/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9876 - auc: 0.9988 - loss: 0.0411 - precision: 0.9911 - recall: 0.9891 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0121 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 51/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9818 - auc: 0.9989 - loss: 0.0405 - precision: 0.9841 - recall: 0.9867 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0121 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 52/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9972 - auc: 0.9991 - loss: 0.0286 - precision: 0.9957 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0118 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 53/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 21ms/step - accuracy: 1.0000 - auc: 1.0000 - loss: 0.0177 - precision: 1.0000 - recall: 1.0000
    Epoch 53: ReduceLROnPlateau reducing learning rate to 0.0002500000118743628.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9930 - auc: 0.9980 - loss: 0.0326 - precision: 0.9891 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0118 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 54/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9904 - auc: 0.9979 - loss: 0.0419 - precision: 0.9866 - recall: 0.9988 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0117 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 55/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9942 - auc: 0.9978 - loss: 0.0464 - precision: 0.9915 - recall: 0.9991 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0115 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 56/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9876 - auc: 0.9969 - loss: 0.0580 - precision: 0.9840 - recall: 0.9955 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0118 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 57/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9785 - auc: 0.9984 - loss: 0.0502 - precision: 0.9661 - recall: 0.9949 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0123 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 58/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 21ms/step - accuracy: 0.9688 - auc: 1.0000 - loss: 0.0331 - precision: 1.0000 - recall: 0.9412
    Epoch 58: ReduceLROnPlateau reducing learning rate to 0.0001250000059371814.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9826 - auc: 0.9995 - loss: 0.0361 - precision: 0.9857 - recall: 0.9857 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0124 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 59/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9924 - auc: 0.9991 - loss: 0.0328 - precision: 0.9929 - recall: 0.9954 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0124 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.2500e-04
    Epoch 60/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9902 - auc: 0.9989 - loss: 0.0377 - precision: 0.9931 - recall: 0.9914 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0124 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.2500e-04
    Epoch 61/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9906 - auc: 0.9981 - loss: 0.0400 - precision: 0.9872 - recall: 0.9974 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0123 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.2500e-04
    Epoch 62/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9933 - auc: 0.9993 - loss: 0.0318 - precision: 0.9953 - recall: 0.9940 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0124 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.2500e-04
    Epoch 63/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 20ms/step - accuracy: 1.0000 - auc: 1.0000 - loss: 0.0091 - precision: 1.0000 - recall: 1.0000
    Epoch 63: ReduceLROnPlateau reducing learning rate to 6.25000029685907e-05.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9910 - auc: 0.9992 - loss: 0.0324 - precision: 0.9904 - recall: 0.9951 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0122 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.2500e-04
    Epoch 63: early stopping
    Restoring model weights from the end of the best epoch: 48.
    
    Generando predicciones...


    2025/12/15 20:24:29 WARNING mlflow.models.model: `artifact_path` is deprecated. Please use `name` instead.


    
    ============================================================
    RESULTADOS - NN_Simple_32-16
    ============================================================
    Threshold Estándar (0.5):
      Accuracy:  0.9737
      Precision: 0.9726
      Recall:    0.9861
      F1-Score:  0.9793
    
    Threshold Óptimo (0.468):
      Accuracy:  0.9825
      Precision: 0.9730
      Recall:    1.0000
      F1-Score:  0.9863
    
    ROC-AUC: 0.9937
    ============================================================
    
    
    ============================================================
    Entrenando: NN_Medium_64-32-16
    ============================================================



<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold">Model: "sequential_1"</span>
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃<span style="font-weight: bold"> Layer (type)                    </span>┃<span style="font-weight: bold"> Output Shape           </span>┃<span style="font-weight: bold">       Param # </span>┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ L1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │         <span style="color: #00af00; text-decoration-color: #00af00">1,984</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)             │         <span style="color: #00af00; text-decoration-color: #00af00">2,080</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)             │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>)             │           <span style="color: #00af00; text-decoration-color: #00af00">528</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ Output (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                  │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">1</span>)              │            <span style="color: #00af00; text-decoration-color: #00af00">17</span> │
└─────────────────────────────────┴────────────────────────┴───────────────┘
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Total params: </span><span style="color: #00af00; text-decoration-color: #00af00">4,609</span> (18.00 KB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">4,609</span> (18.00 KB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Non-trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">0</span> (0.00 B)
</pre>



    
    Entrenando modelo...
    Epoch 1/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m7s[0m 255ms/step - accuracy: 0.4741 - auc: 0.6383 - loss: 0.7415 - precision: 0.6772 - recall: 0.1407 - val_accuracy: 0.9298 - val_auc: 0.0000e+00 - val_loss: 0.4664 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 2/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 20ms/step - accuracy: 0.8117 - auc: 0.9204 - loss: 0.5291 - precision: 0.9234 - recall: 0.7752 - val_accuracy: 0.9035 - val_auc: 0.0000e+00 - val_loss: 0.4056 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 3/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 21ms/step - accuracy: 0.9212 - auc: 0.9697 - loss: 0.3785 - precision: 0.9335 - recall: 0.9411 - val_accuracy: 0.9474 - val_auc: 0.0000e+00 - val_loss: 0.2866 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 4/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 22ms/step - accuracy: 0.9460 - auc: 0.9759 - loss: 0.2676 - precision: 0.9425 - recall: 0.9751 - val_accuracy: 0.9474 - val_auc: 0.0000e+00 - val_loss: 0.2048 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 5/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 25ms/step - accuracy: 0.9452 - auc: 0.9748 - loss: 0.2078 - precision: 0.9437 - recall: 0.9731 - val_accuracy: 0.9561 - val_auc: 0.0000e+00 - val_loss: 0.1472 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 6/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9547 - auc: 0.9909 - loss: 0.1378 - precision: 0.9495 - recall: 0.9805 - val_accuracy: 0.9737 - val_auc: 0.0000e+00 - val_loss: 0.1055 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 7/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9622 - auc: 0.9713 - loss: 0.1453 - precision: 0.9548 - recall: 0.9886 - val_accuracy: 0.9737 - val_auc: 0.0000e+00 - val_loss: 0.0774 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 8/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9627 - auc: 0.9878 - loss: 0.1098 - precision: 0.9536 - recall: 0.9891 - val_accuracy: 0.9737 - val_auc: 0.0000e+00 - val_loss: 0.0615 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 9/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9773 - auc: 0.9908 - loss: 0.0949 - precision: 0.9742 - recall: 0.9886 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0509 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 10/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9700 - auc: 0.9916 - loss: 0.0931 - precision: 0.9609 - recall: 0.9920 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0471 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 11/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9683 - auc: 0.9989 - loss: 0.0604 - precision: 0.9658 - recall: 0.9847 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0465 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 12/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9804 - auc: 0.9937 - loss: 0.0845 - precision: 0.9743 - recall: 0.9934 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0448 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 13/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9828 - auc: 0.9975 - loss: 0.0552 - precision: 0.9738 - recall: 0.9988 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0404 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 14/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9797 - auc: 0.9962 - loss: 0.0589 - precision: 0.9812 - recall: 0.9870 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0363 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 15/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9842 - auc: 0.9954 - loss: 0.0593 - precision: 0.9791 - recall: 0.9968 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0312 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 16/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9822 - auc: 0.9972 - loss: 0.0607 - precision: 0.9749 - recall: 0.9965 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0293 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 17/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9890 - auc: 0.9978 - loss: 0.0584 - precision: 0.9879 - recall: 0.9938 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0309 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 18/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9911 - auc: 0.9980 - loss: 0.0502 - precision: 0.9906 - recall: 0.9950 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0287 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 19/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9762 - auc: 0.9926 - loss: 0.0779 - precision: 0.9728 - recall: 0.9893 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0255 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 20/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9728 - auc: 0.9979 - loss: 0.0567 - precision: 0.9710 - recall: 0.9861 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0240 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 21/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9865 - auc: 0.9953 - loss: 0.0554 - precision: 0.9862 - recall: 0.9917 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0235 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 22/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9913 - auc: 0.9991 - loss: 0.0322 - precision: 0.9917 - recall: 0.9945 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0243 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 23/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9887 - auc: 0.9980 - loss: 0.0413 - precision: 0.9830 - recall: 1.0000 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0189 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 24/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9904 - auc: 0.9982 - loss: 0.0383 - precision: 0.9886 - recall: 0.9958 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0119 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 25/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9772 - auc: 0.9973 - loss: 0.0573 - precision: 0.9880 - recall: 0.9721 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0139 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 26/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9788 - auc: 0.9987 - loss: 0.0449 - precision: 0.9917 - recall: 0.9725 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0158 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 27/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9846 - auc: 0.9987 - loss: 0.0418 - precision: 0.9791 - recall: 0.9966 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0138 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 28/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9811 - auc: 0.9963 - loss: 0.0588 - precision: 0.9793 - recall: 0.9907 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0162 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 29/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 22ms/step - accuracy: 0.9688 - auc: 1.0000 - loss: 0.0502 - precision: 1.0000 - recall: 0.9500
    Epoch 29: ReduceLROnPlateau reducing learning rate to 0.0005000000237487257.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9907 - auc: 0.9998 - loss: 0.0236 - precision: 0.9959 - recall: 0.9894 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0186 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 30/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9816 - auc: 0.9992 - loss: 0.0396 - precision: 0.9826 - recall: 0.9885 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0156 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 31/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9857 - auc: 0.9990 - loss: 0.0404 - precision: 0.9792 - recall: 0.9975 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0136 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 32/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9872 - auc: 0.9980 - loss: 0.0453 - precision: 0.9810 - recall: 0.9988 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0128 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 33/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9948 - auc: 0.9995 - loss: 0.0288 - precision: 0.9923 - recall: 0.9993 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0120 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 34/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9878 - auc: 0.9993 - loss: 0.0284 - precision: 0.9852 - recall: 0.9956 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0112 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 35/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9906 - auc: 0.9989 - loss: 0.0391 - precision: 0.9902 - recall: 0.9947 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0122 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 36/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9871 - auc: 0.9973 - loss: 0.0523 - precision: 0.9798 - recall: 1.0000 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0099 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 37/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9766 - auc: 0.9989 - loss: 0.0500 - precision: 0.9687 - recall: 0.9925 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0097 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 38/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9930 - auc: 0.9997 - loss: 0.0249 - precision: 0.9923 - recall: 0.9963 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0101 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 39/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9897 - auc: 0.9996 - loss: 0.0288 - precision: 0.9942 - recall: 0.9901 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0112 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 40/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9911 - auc: 0.9990 - loss: 0.0327 - precision: 0.9897 - recall: 0.9958 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0106 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 41/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9958 - auc: 0.9999 - loss: 0.0163 - precision: 0.9949 - recall: 0.9984 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0109 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 42/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 23ms/step - accuracy: 1.0000 - auc: 1.0000 - loss: 0.0231 - precision: 1.0000 - recall: 1.0000
    Epoch 42: ReduceLROnPlateau reducing learning rate to 0.0002500000118743628.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9919 - auc: 0.9990 - loss: 0.0286 - precision: 0.9876 - recall: 1.0000 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0103 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 43/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9841 - auc: 0.9991 - loss: 0.0414 - precision: 0.9817 - recall: 0.9942 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0097 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 44/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9860 - auc: 0.9992 - loss: 0.0367 - precision: 0.9852 - recall: 0.9924 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0092 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 45/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9935 - auc: 0.9992 - loss: 0.0263 - precision: 0.9923 - recall: 0.9975 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0079 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 46/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9804 - auc: 0.9978 - loss: 0.0559 - precision: 0.9846 - recall: 0.9835 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0085 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 47/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 23ms/step - accuracy: 0.9904 - auc: 0.9996 - loss: 0.0273 - precision: 0.9976 - recall: 0.9873 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0098 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 48/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 22ms/step - accuracy: 0.9924 - auc: 0.9994 - loss: 0.0273 - precision: 0.9880 - recall: 1.0000 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0091 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 49/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9965 - auc: 0.9996 - loss: 0.0220 - precision: 0.9945 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0068 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 50/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 24ms/step - accuracy: 0.9914 - auc: 0.9986 - loss: 0.0393 - precision: 0.9862 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0063 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 51/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9927 - auc: 0.9997 - loss: 0.0257 - precision: 0.9979 - recall: 0.9909 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0067 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 52/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9927 - auc: 0.9993 - loss: 0.0277 - precision: 0.9954 - recall: 0.9929 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0072 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 53/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9861 - auc: 0.9992 - loss: 0.0363 - precision: 0.9871 - recall: 0.9907 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0073 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 54/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9901 - auc: 0.9996 - loss: 0.0306 - precision: 0.9959 - recall: 0.9884 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0080 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 55/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 25ms/step - accuracy: 1.0000 - auc: 1.0000 - loss: 0.0490 - precision: 1.0000 - recall: 1.0000
    Epoch 55: ReduceLROnPlateau reducing learning rate to 0.0001250000059371814.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9947 - auc: 0.9997 - loss: 0.0256 - precision: 0.9975 - recall: 0.9942 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0081 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 56/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 25ms/step - accuracy: 0.9947 - auc: 0.9999 - loss: 0.0198 - precision: 0.9917 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0077 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.2500e-04
    Epoch 57/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9871 - auc: 0.9981 - loss: 0.0488 - precision: 0.9804 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0071 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.2500e-04
    Epoch 58/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9917 - auc: 0.9984 - loss: 0.0332 - precision: 0.9870 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0068 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.2500e-04
    Epoch 59/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9870 - auc: 0.9995 - loss: 0.0255 - precision: 0.9892 - recall: 0.9892 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0067 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.2500e-04
    Epoch 60/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 23ms/step - accuracy: 1.0000 - auc: 1.0000 - loss: 0.0301 - precision: 1.0000 - recall: 1.0000
    Epoch 60: ReduceLROnPlateau reducing learning rate to 6.25000029685907e-05.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9894 - auc: 0.9993 - loss: 0.0303 - precision: 0.9839 - recall: 0.9988 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0067 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.2500e-04
    Epoch 61/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9917 - auc: 0.9993 - loss: 0.0278 - precision: 0.9866 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0066 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 6.2500e-05
    Epoch 62/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9930 - auc: 0.9986 - loss: 0.0326 - precision: 0.9906 - recall: 0.9982 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0066 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 6.2500e-05
    Epoch 63/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 18ms/step - accuracy: 0.9922 - auc: 0.9997 - loss: 0.0268 - precision: 0.9878 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0067 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 6.2500e-05
    Epoch 64/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9901 - auc: 0.9994 - loss: 0.0249 - precision: 0.9900 - recall: 0.9938 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0066 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 6.2500e-05
    Epoch 65/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 71ms/step - accuracy: 0.9688 - auc: 0.9955 - loss: 0.0722 - precision: 0.9565 - recall: 1.0000
    Epoch 65: ReduceLROnPlateau reducing learning rate to 3.125000148429535e-05.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9930 - auc: 0.9994 - loss: 0.0260 - precision: 0.9896 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0068 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 6.2500e-05
    Epoch 65: early stopping
    Restoring model weights from the end of the best epoch: 50.
    
    Generando predicciones...


    2025/12/15 20:25:10 WARNING mlflow.models.model: `artifact_path` is deprecated. Please use `name` instead.


    
    ============================================================
    RESULTADOS - NN_Medium_64-32-16
    ============================================================
    Threshold Estándar (0.5):
      Accuracy:  0.9649
      Precision: 0.9722
      Recall:    0.9722
      F1-Score:  0.9722
    
    Threshold Óptimo (0.121):
      Accuracy:  0.9825
      Precision: 0.9730
      Recall:    1.0000
      F1-Score:  0.9863
    
    ROC-AUC: 0.9921
    ============================================================
    
    
    ============================================================
    Entrenando: NN_Deep_128-64-32-16
    ============================================================



<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold">Model: "sequential_2"</span>
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃<span style="font-weight: bold"> Layer (type)                    </span>┃<span style="font-weight: bold"> Output Shape           </span>┃<span style="font-weight: bold">       Param # </span>┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ L1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)            │         <span style="color: #00af00; text-decoration-color: #00af00">3,968</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)            │           <span style="color: #00af00; text-decoration-color: #00af00">512</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)            │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │         <span style="color: #00af00; text-decoration-color: #00af00">8,256</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_1           │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │           <span style="color: #00af00; text-decoration-color: #00af00">256</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_4 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)             │         <span style="color: #00af00; text-decoration-color: #00af00">2,080</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_5 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)             │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L4 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>)             │           <span style="color: #00af00; text-decoration-color: #00af00">528</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ Output (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                  │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">1</span>)              │            <span style="color: #00af00; text-decoration-color: #00af00">17</span> │
└─────────────────────────────────┴────────────────────────┴───────────────┘
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Total params: </span><span style="color: #00af00; text-decoration-color: #00af00">15,617</span> (61.00 KB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">15,233</span> (59.50 KB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Non-trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">384</span> (1.50 KB)
</pre>



    
    Entrenando modelo...
    Epoch 1/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m11s[0m 337ms/step - accuracy: 0.5530 - auc: 0.7257 - loss: 0.7680 - precision: 0.8237 - recall: 0.3883 - val_accuracy: 0.9035 - val_auc: 0.0000e+00 - val_loss: 0.4388 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 2/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.8155 - auc: 0.9196 - loss: 0.3827 - precision: 0.8937 - recall: 0.7953 - val_accuracy: 0.8772 - val_auc: 0.0000e+00 - val_loss: 0.4165 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 3/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.8880 - auc: 0.9509 - loss: 0.2958 - precision: 0.9115 - recall: 0.9065 - val_accuracy: 0.9211 - val_auc: 0.0000e+00 - val_loss: 0.3817 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 4/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9210 - auc: 0.9693 - loss: 0.2220 - precision: 0.9413 - recall: 0.9351 - val_accuracy: 0.9474 - val_auc: 0.0000e+00 - val_loss: 0.3129 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 5/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9331 - auc: 0.9807 - loss: 0.1865 - precision: 0.9674 - recall: 0.9257 - val_accuracy: 0.9737 - val_auc: 0.0000e+00 - val_loss: 0.2662 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 6/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9443 - auc: 0.9857 - loss: 0.1529 - precision: 0.9497 - recall: 0.9633 - val_accuracy: 0.9737 - val_auc: 0.0000e+00 - val_loss: 0.2209 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 7/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9588 - auc: 0.9892 - loss: 0.1401 - precision: 0.9684 - recall: 0.9649 - val_accuracy: 0.9737 - val_auc: 0.0000e+00 - val_loss: 0.1844 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 8/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9700 - auc: 0.9935 - loss: 0.1101 - precision: 0.9791 - recall: 0.9729 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.1583 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 9/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9395 - auc: 0.9782 - loss: 0.1688 - precision: 0.9451 - recall: 0.9592 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.1335 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 10/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 19ms/step - accuracy: 0.9522 - auc: 0.9938 - loss: 0.1064 - precision: 0.9737 - recall: 0.9501 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1109 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 11/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9591 - auc: 0.9936 - loss: 0.1050 - precision: 0.9733 - recall: 0.9621 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0904 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 12/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 24ms/step - accuracy: 0.9625 - auc: 0.9909 - loss: 0.1081 - precision: 0.9602 - recall: 0.9800 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0767 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 13/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 20ms/step - accuracy: 0.9439 - auc: 0.9909 - loss: 0.1202 - precision: 0.9607 - recall: 0.9509 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0626 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 14/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 16ms/step - accuracy: 0.9801 - auc: 0.9980 - loss: 0.0603 - precision: 0.9865 - recall: 0.9816 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0548 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 15/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9543 - auc: 0.9790 - loss: 0.1837 - precision: 0.9709 - recall: 0.9584 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0516 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 16/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9672 - auc: 0.9943 - loss: 0.0862 - precision: 0.9756 - recall: 0.9738 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0471 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 17/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9812 - auc: 0.9953 - loss: 0.0719 - precision: 0.9833 - recall: 0.9871 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0417 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 18/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9662 - auc: 0.9961 - loss: 0.0805 - precision: 0.9720 - recall: 0.9758 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0355 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 19/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9777 - auc: 0.9945 - loss: 0.0879 - precision: 0.9749 - recall: 0.9882 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0243 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 20/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9727 - auc: 0.9931 - loss: 0.1030 - precision: 0.9797 - recall: 0.9768 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0258 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 21/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9818 - auc: 0.9971 - loss: 0.0594 - precision: 0.9818 - recall: 0.9892 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0242 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 22/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9664 - auc: 0.9960 - loss: 0.0778 - precision: 0.9646 - recall: 0.9832 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0271 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 23/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9836 - auc: 0.9978 - loss: 0.0594 - precision: 0.9771 - recall: 0.9961 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0228 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 24/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9840 - auc: 0.9977 - loss: 0.0571 - precision: 0.9770 - recall: 0.9970 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0241 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 25/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9605 - auc: 0.9931 - loss: 0.0871 - precision: 0.9669 - recall: 0.9707 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0209 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 26/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9771 - auc: 0.9988 - loss: 0.0504 - precision: 0.9888 - recall: 0.9753 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0161 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 27/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9915 - auc: 0.9988 - loss: 0.0434 - precision: 0.9928 - recall: 0.9933 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0140 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 28/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9630 - auc: 0.9946 - loss: 0.1017 - precision: 0.9669 - recall: 0.9744 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0110 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 29/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9800 - auc: 0.9984 - loss: 0.0499 - precision: 0.9787 - recall: 0.9901 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0109 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 30/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9803 - auc: 0.9986 - loss: 0.0525 - precision: 0.9755 - recall: 0.9927 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0091 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 31/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9811 - auc: 0.9966 - loss: 0.0597 - precision: 0.9886 - recall: 0.9810 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0083 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 32/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9726 - auc: 0.9990 - loss: 0.0463 - precision: 0.9722 - recall: 0.9819 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0078 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 33/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9641 - auc: 0.9936 - loss: 0.0858 - precision: 0.9746 - recall: 0.9665 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0074 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 34/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9832 - auc: 0.9973 - loss: 0.0516 - precision: 0.9866 - recall: 0.9868 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0087 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 35/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9576 - auc: 0.9968 - loss: 0.1050 - precision: 0.9410 - recall: 0.9873 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0075 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 36/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9799 - auc: 0.9985 - loss: 0.0512 - precision: 0.9837 - recall: 0.9843 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0095 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 37/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9593 - auc: 0.9925 - loss: 0.1084 - precision: 0.9438 - recall: 0.9886 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0130 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 38/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 22ms/step - accuracy: 1.0000 - auc: 1.0000 - loss: 0.0142 - precision: 1.0000 - recall: 1.0000
    Epoch 38: ReduceLROnPlateau reducing learning rate to 0.0005000000237487257.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9824 - auc: 0.9974 - loss: 0.0538 - precision: 0.9810 - recall: 0.9914 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0161 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 39/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9767 - auc: 0.9970 - loss: 0.0705 - precision: 0.9806 - recall: 0.9823 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0159 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 40/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9895 - auc: 0.9998 - loss: 0.0316 - precision: 0.9831 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0142 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 41/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9827 - auc: 0.9986 - loss: 0.0538 - precision: 0.9916 - recall: 0.9816 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0123 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 42/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9799 - auc: 0.9902 - loss: 0.0847 - precision: 0.9755 - recall: 0.9919 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0108 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 43/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 23ms/step - accuracy: 0.9688 - auc: 1.0000 - loss: 0.0500 - precision: 0.9500 - recall: 1.0000
    Epoch 43: ReduceLROnPlateau reducing learning rate to 0.0002500000118743628.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9743 - auc: 0.9980 - loss: 0.0524 - precision: 0.9733 - recall: 0.9863 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0100 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 44/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9853 - auc: 0.9981 - loss: 0.0589 - precision: 0.9900 - recall: 0.9873 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0108 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 45/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9775 - auc: 0.9983 - loss: 0.0549 - precision: 0.9895 - recall: 0.9743 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0106 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 46/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9826 - auc: 0.9986 - loss: 0.0517 - precision: 0.9880 - recall: 0.9828 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0103 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 47/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9943 - auc: 0.9997 - loss: 0.0298 - precision: 0.9933 - recall: 0.9976 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0096 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 48/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 24ms/step - accuracy: 1.0000 - auc: 1.0000 - loss: 0.0119 - precision: 1.0000 - recall: 1.0000
    Epoch 48: ReduceLROnPlateau reducing learning rate to 0.0001250000059371814.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9880 - auc: 0.9995 - loss: 0.0334 - precision: 0.9901 - recall: 0.9910 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0093 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 48: early stopping
    Restoring model weights from the end of the best epoch: 33.
    
    Generando predicciones...


    WARNING:tensorflow:5 out of the last 9 calls to <function TensorFlowTrainer.make_predict_function.<locals>.one_step_on_data_distributed at 0x7f266815d760> triggered tf.function retracing. Tracing is expensive and the excessive number of tracings could be due to (1) creating @tf.function repeatedly in a loop, (2) passing tensors with different shapes, (3) passing Python objects instead of tensors. For (1), please define your @tf.function outside of the loop. For (2), @tf.function has reduce_retracing=True option that can avoid unnecessary retracing. For (3), please refer to https://www.tensorflow.org/guide/function#controlling_retracing and https://www.tensorflow.org/api_docs/python/tf/function for  more details.
    WARNING:tensorflow:6 out of the last 12 calls to <function TensorFlowTrainer.make_predict_function.<locals>.one_step_on_data_distributed at 0x7f266815d760> triggered tf.function retracing. Tracing is expensive and the excessive number of tracings could be due to (1) creating @tf.function repeatedly in a loop, (2) passing tensors with different shapes, (3) passing Python objects instead of tensors. For (1), please define your @tf.function outside of the loop. For (2), @tf.function has reduce_retracing=True option that can avoid unnecessary retracing. For (3), please refer to https://www.tensorflow.org/guide/function#controlling_retracing and https://www.tensorflow.org/api_docs/python/tf/function for  more details.
    2025/12/15 20:25:52 WARNING mlflow.models.model: `artifact_path` is deprecated. Please use `name` instead.


    
    ============================================================
    RESULTADOS - NN_Deep_128-64-32-16
    ============================================================
    Threshold Estándar (0.5):
      Accuracy:  0.9561
      Precision: 0.9855
      Recall:    0.9444
      F1-Score:  0.9645
    
    Threshold Óptimo (0.147):
      Accuracy:  0.9825
      Precision: 0.9730
      Recall:    1.0000
      F1-Score:  0.9863
    
    ROC-AUC: 0.9957
    ============================================================
    
    
    ============================================================
    Entrenando: NN_Deep_Dropout0.2
    ============================================================



<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold">Model: "sequential_3"</span>
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃<span style="font-weight: bold"> Layer (type)                    </span>┃<span style="font-weight: bold"> Output Shape           </span>┃<span style="font-weight: bold">       Param # </span>┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ L1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)            │         <span style="color: #00af00; text-decoration-color: #00af00">3,968</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_2           │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)            │           <span style="color: #00af00; text-decoration-color: #00af00">512</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_6 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)            │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │         <span style="color: #00af00; text-decoration-color: #00af00">8,256</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_3           │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │           <span style="color: #00af00; text-decoration-color: #00af00">256</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_7 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)             │         <span style="color: #00af00; text-decoration-color: #00af00">2,080</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_8 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)             │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L4 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>)             │           <span style="color: #00af00; text-decoration-color: #00af00">528</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ Output (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                  │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">1</span>)              │            <span style="color: #00af00; text-decoration-color: #00af00">17</span> │
└─────────────────────────────────┴────────────────────────┴───────────────┘
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Total params: </span><span style="color: #00af00; text-decoration-color: #00af00">15,617</span> (61.00 KB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">15,233</span> (59.50 KB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Non-trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">384</span> (1.50 KB)
</pre>



    
    Entrenando modelo...
    Epoch 1/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m9s[0m 309ms/step - accuracy: 0.4738 - auc: 0.6629 - loss: 0.7326 - precision: 0.7139 - recall: 0.2380 - val_accuracy: 0.7982 - val_auc: 0.0000e+00 - val_loss: 0.5765 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 2/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.8790 - auc: 0.9652 - loss: 0.4121 - precision: 0.9675 - recall: 0.8349 - val_accuracy: 0.8684 - val_auc: 0.0000e+00 - val_loss: 0.4806 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 3/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9416 - auc: 0.9854 - loss: 0.2923 - precision: 0.9707 - recall: 0.9374 - val_accuracy: 0.9123 - val_auc: 0.0000e+00 - val_loss: 0.3698 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 4/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 23ms/step - accuracy: 0.9526 - auc: 0.9839 - loss: 0.2044 - precision: 0.9690 - recall: 0.9543 - val_accuracy: 0.9211 - val_auc: 0.0000e+00 - val_loss: 0.2775 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 5/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 20ms/step - accuracy: 0.9737 - auc: 0.9936 - loss: 0.1499 - precision: 0.9843 - recall: 0.9741 - val_accuracy: 0.9298 - val_auc: 0.0000e+00 - val_loss: 0.2208 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 6/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9572 - auc: 0.9891 - loss: 0.1486 - precision: 0.9781 - recall: 0.9527 - val_accuracy: 0.9649 - val_auc: 0.0000e+00 - val_loss: 0.1782 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 7/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 24ms/step - accuracy: 0.9783 - auc: 0.9924 - loss: 0.1014 - precision: 0.9825 - recall: 0.9822 - val_accuracy: 0.9649 - val_auc: 0.0000e+00 - val_loss: 0.1381 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 8/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9676 - auc: 0.9951 - loss: 0.0927 - precision: 0.9589 - recall: 0.9909 - val_accuracy: 0.9737 - val_auc: 0.0000e+00 - val_loss: 0.1121 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 9/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9736 - auc: 0.9946 - loss: 0.0893 - precision: 0.9649 - recall: 0.9933 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0881 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 10/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9785 - auc: 0.9929 - loss: 0.0860 - precision: 0.9835 - recall: 0.9835 - val_accuracy: 0.9737 - val_auc: 0.0000e+00 - val_loss: 0.1074 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 11/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9688 - auc: 0.9916 - loss: 0.1019 - precision: 0.9657 - recall: 0.9836 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.0829 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 12/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9823 - auc: 0.9959 - loss: 0.0698 - precision: 0.9845 - recall: 0.9868 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0631 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 13/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9741 - auc: 0.9944 - loss: 0.0813 - precision: 0.9662 - recall: 0.9930 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0448 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 14/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9874 - auc: 0.9995 - loss: 0.0438 - precision: 0.9887 - recall: 0.9912 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0352 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 15/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9887 - auc: 0.9978 - loss: 0.0483 - precision: 0.9909 - recall: 0.9912 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0333 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 16/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9810 - auc: 0.9962 - loss: 0.0577 - precision: 0.9840 - recall: 0.9867 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0207 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 17/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9783 - auc: 0.9976 - loss: 0.0611 - precision: 0.9651 - recall: 0.9968 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0141 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 18/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9860 - auc: 0.9993 - loss: 0.0448 - precision: 0.9961 - recall: 0.9818 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0208 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 19/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9842 - auc: 0.9959 - loss: 0.0612 - precision: 0.9834 - recall: 0.9924 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0206 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 20/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9852 - auc: 0.9967 - loss: 0.0542 - precision: 0.9792 - recall: 0.9975 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0155 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 21/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9931 - auc: 0.9999 - loss: 0.0255 - precision: 0.9903 - recall: 0.9985 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0104 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 22/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9815 - auc: 0.9992 - loss: 0.0455 - precision: 0.9973 - recall: 0.9730 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0142 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 23/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9925 - auc: 0.9993 - loss: 0.0322 - precision: 0.9973 - recall: 0.9907 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0169 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 24/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9792 - auc: 0.9969 - loss: 0.0717 - precision: 0.9783 - recall: 0.9898 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0130 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 25/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9877 - auc: 0.9989 - loss: 0.0456 - precision: 0.9944 - recall: 0.9871 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0127 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 26/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9809 - auc: 0.9945 - loss: 0.0747 - precision: 0.9763 - recall: 0.9942 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0059 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 27/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9883 - auc: 0.9994 - loss: 0.0336 - precision: 0.9876 - recall: 0.9941 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0054 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 28/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9906 - auc: 0.9999 - loss: 0.0259 - precision: 0.9845 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0064 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 29/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9772 - auc: 0.9982 - loss: 0.0629 - precision: 0.9822 - recall: 0.9815 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0062 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 30/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9764 - auc: 0.9982 - loss: 0.0568 - precision: 0.9710 - recall: 0.9920 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0062 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 31/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9945 - auc: 0.9983 - loss: 0.0411 - precision: 0.9958 - recall: 0.9956 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0058 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 32/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9927 - auc: 0.9991 - loss: 0.0307 - precision: 0.9908 - recall: 0.9975 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0044 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 33/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9815 - auc: 0.9982 - loss: 0.0573 - precision: 0.9756 - recall: 0.9939 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0032 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 34/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9873 - auc: 0.9990 - loss: 0.0399 - precision: 0.9887 - recall: 0.9916 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0043 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 35/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9915 - auc: 0.9995 - loss: 0.0321 - precision: 0.9900 - recall: 0.9967 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0063 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 36/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9567 - auc: 0.9949 - loss: 0.1287 - precision: 0.9417 - recall: 0.9842 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0044 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 37/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9813 - auc: 0.9994 - loss: 0.0477 - precision: 0.9744 - recall: 0.9960 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0037 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 38/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9894 - auc: 0.9994 - loss: 0.0362 - precision: 0.9910 - recall: 0.9930 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0026 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 39/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9778 - auc: 0.9912 - loss: 0.0889 - precision: 0.9753 - recall: 0.9856 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0025 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 40/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9856 - auc: 0.9994 - loss: 0.0397 - precision: 0.9765 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0021 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 41/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9838 - auc: 0.9994 - loss: 0.0409 - precision: 0.9801 - recall: 0.9938 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0023 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 42/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9967 - auc: 0.9998 - loss: 0.0183 - precision: 0.9976 - recall: 0.9971 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0018 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 43/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9879 - auc: 0.9997 - loss: 0.0275 - precision: 0.9923 - recall: 0.9880 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0011 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 44/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9819 - auc: 0.9997 - loss: 0.0467 - precision: 0.9988 - recall: 0.9715 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0017 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 45/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9960 - auc: 0.9998 - loss: 0.0186 - precision: 0.9936 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0021 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 46/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9692 - auc: 0.9991 - loss: 0.0589 - precision: 0.9524 - recall: 0.9965 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0020 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 47/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 21ms/step - accuracy: 0.9936 - auc: 0.9999 - loss: 0.0197 - precision: 0.9933 - recall: 0.9961 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0017 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 48/100
    [1m13/15[0m [32m━━━━━━━━━━━━━━━━━[0m[37m━━━[0m [1m0s[0m 4ms/step - accuracy: 0.9918 - auc: 0.9994 - loss: 0.0281 - precision: 0.9938 - recall: 0.9936 
    Epoch 48: ReduceLROnPlateau reducing learning rate to 0.0005000000237487257.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 24ms/step - accuracy: 0.9904 - auc: 0.9994 - loss: 0.0299 - precision: 0.9917 - recall: 0.9934 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0014 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 49/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 20ms/step - accuracy: 0.9813 - auc: 0.9994 - loss: 0.0366 - precision: 0.9829 - recall: 0.9873 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0015 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 50/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9928 - auc: 0.9987 - loss: 0.0350 - precision: 0.9901 - recall: 0.9986 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0020 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 51/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9886 - auc: 0.9992 - loss: 0.0306 - precision: 0.9880 - recall: 0.9938 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0018 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 52/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9907 - auc: 0.9998 - loss: 0.0202 - precision: 0.9979 - recall: 0.9881 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0017 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 53/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 23ms/step - accuracy: 1.0000 - auc: 1.0000 - loss: 0.0063 - precision: 1.0000 - recall: 1.0000
    Epoch 53: ReduceLROnPlateau reducing learning rate to 0.0002500000118743628.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9906 - auc: 0.9989 - loss: 0.0321 - precision: 0.9926 - recall: 0.9928 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0024 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 54/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9934 - auc: 0.9991 - loss: 0.0345 - precision: 0.9896 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0024 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 55/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9945 - auc: 1.0000 - loss: 0.0162 - precision: 0.9924 - recall: 0.9988 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0023 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 56/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9965 - auc: 1.0000 - loss: 0.0145 - precision: 0.9944 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0020 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 57/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9834 - auc: 0.9982 - loss: 0.0453 - precision: 0.9800 - recall: 0.9942 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0020 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 58/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 23ms/step - accuracy: 1.0000 - auc: 1.0000 - loss: 0.0109 - precision: 1.0000 - recall: 1.0000
    Epoch 58: ReduceLROnPlateau reducing learning rate to 0.0001250000059371814.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9974 - auc: 0.9997 - loss: 0.0183 - precision: 0.9959 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0017 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 58: early stopping
    Restoring model weights from the end of the best epoch: 43.
    
    Generando predicciones...


    2025/12/15 20:26:32 WARNING mlflow.models.model: `artifact_path` is deprecated. Please use `name` instead.


    
    ============================================================
    RESULTADOS - NN_Deep_Dropout0.2
    ============================================================
    Threshold Estándar (0.5):
      Accuracy:  0.9561
      Precision: 0.9855
      Recall:    0.9444
      F1-Score:  0.9645
    
    Threshold Óptimo (0.050):
      Accuracy:  0.9825
      Precision: 0.9730
      Recall:    1.0000
      F1-Score:  0.9863
    
    ROC-AUC: 0.9967
    ============================================================
    
    
    ============================================================
    Entrenando: NN_Deep_LR0.0001
    ============================================================



<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold">Model: "sequential_4"</span>
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃<span style="font-weight: bold"> Layer (type)                    </span>┃<span style="font-weight: bold"> Output Shape           </span>┃<span style="font-weight: bold">       Param # </span>┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ L1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)            │         <span style="color: #00af00; text-decoration-color: #00af00">3,968</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_4           │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)            │           <span style="color: #00af00; text-decoration-color: #00af00">512</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_9 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)             │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)            │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │         <span style="color: #00af00; text-decoration-color: #00af00">8,256</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_5           │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │           <span style="color: #00af00; text-decoration-color: #00af00">256</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_10 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)            │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)             │         <span style="color: #00af00; text-decoration-color: #00af00">2,080</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_11 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)            │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)             │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L4 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>)             │           <span style="color: #00af00; text-decoration-color: #00af00">528</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ Output (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                  │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">1</span>)              │            <span style="color: #00af00; text-decoration-color: #00af00">17</span> │
└─────────────────────────────────┴────────────────────────┴───────────────┘
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Total params: </span><span style="color: #00af00; text-decoration-color: #00af00">15,617</span> (61.00 KB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">15,233</span> (59.50 KB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Non-trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">384</span> (1.50 KB)
</pre>



    
    Entrenando modelo...
    Epoch 1/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m10s[0m 362ms/step - accuracy: 0.3684 - auc: 0.5929 - loss: 0.9853 - precision: 0.4824 - recall: 0.0406 - val_accuracy: 0.9649 - val_auc: 0.0000e+00 - val_loss: 0.5401 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 2/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m3s[0m 18ms/step - accuracy: 0.3984 - auc: 0.6461 - loss: 0.9165 - precision: 0.7650 - recall: 0.0747 - val_accuracy: 0.9737 - val_auc: 0.0000e+00 - val_loss: 0.5335 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 3/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.4419 - auc: 0.7424 - loss: 0.8487 - precision: 0.8704 - recall: 0.1536 - val_accuracy: 0.9737 - val_auc: 0.0000e+00 - val_loss: 0.5207 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 4/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.4641 - auc: 0.7585 - loss: 0.7670 - precision: 0.7687 - recall: 0.1434 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.5036 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 5/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.4839 - auc: 0.7800 - loss: 0.7939 - precision: 0.8999 - recall: 0.2116 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.4815 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 6/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.5373 - auc: 0.8247 - loss: 0.7234 - precision: 0.9362 - recall: 0.2705 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.4591 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 7/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.5846 - auc: 0.8699 - loss: 0.6467 - precision: 0.9305 - recall: 0.3397 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.4356 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 8/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.5626 - auc: 0.8375 - loss: 0.6613 - precision: 0.8746 - recall: 0.3355 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.4157 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 9/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.6317 - auc: 0.8708 - loss: 0.6028 - precision: 0.9067 - recall: 0.4488 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.3974 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 10/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.6258 - auc: 0.8789 - loss: 0.6012 - precision: 0.9115 - recall: 0.4251 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.3795 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 11/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.6372 - auc: 0.8595 - loss: 0.6145 - precision: 0.9284 - recall: 0.4608 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.3633 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 12/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.6840 - auc: 0.8877 - loss: 0.5673 - precision: 0.9159 - recall: 0.5487 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.3466 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 13/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.7206 - auc: 0.9328 - loss: 0.5245 - precision: 0.9768 - recall: 0.5637 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.3288 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 14/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.7695 - auc: 0.9292 - loss: 0.5014 - precision: 0.9605 - recall: 0.6547 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.3119 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 15/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.7441 - auc: 0.9207 - loss: 0.5208 - precision: 0.9581 - recall: 0.6321 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.2980 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 16/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.7955 - auc: 0.9374 - loss: 0.4811 - precision: 0.9844 - recall: 0.6811 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.2872 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 17/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.8056 - auc: 0.9273 - loss: 0.4851 - precision: 0.9569 - recall: 0.7277 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.2752 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 18/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.8611 - auc: 0.9546 - loss: 0.4122 - precision: 0.9471 - recall: 0.8133 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.2639 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 19/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.8396 - auc: 0.9409 - loss: 0.4359 - precision: 0.9421 - recall: 0.7837 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.2530 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 20/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.8348 - auc: 0.9421 - loss: 0.4440 - precision: 0.9457 - recall: 0.7797 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.2433 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 21/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.8730 - auc: 0.9524 - loss: 0.3859 - precision: 0.9280 - recall: 0.8530 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.2356 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 22/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 18ms/step - accuracy: 0.8992 - auc: 0.9825 - loss: 0.3516 - precision: 0.9771 - recall: 0.8576 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.2275 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 23/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 22ms/step - accuracy: 0.8887 - auc: 0.9543 - loss: 0.3808 - precision: 0.9631 - recall: 0.8565 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.2210 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 24/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 21ms/step - accuracy: 0.8829 - auc: 0.9557 - loss: 0.3613 - precision: 0.9446 - recall: 0.8599 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.2119 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 25/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 24ms/step - accuracy: 0.8791 - auc: 0.9435 - loss: 0.3793 - precision: 0.9430 - recall: 0.8542 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.2070 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 26/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 21ms/step - accuracy: 0.8815 - auc: 0.9481 - loss: 0.3748 - precision: 0.9487 - recall: 0.8659 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.2024 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 27/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 18ms/step - accuracy: 0.9060 - auc: 0.9765 - loss: 0.3366 - precision: 0.9806 - recall: 0.8705 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1940 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 28/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9046 - auc: 0.9615 - loss: 0.3148 - precision: 0.9463 - recall: 0.8964 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1884 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 29/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9042 - auc: 0.9557 - loss: 0.3201 - precision: 0.9407 - recall: 0.8911 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1809 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 30/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9195 - auc: 0.9631 - loss: 0.3102 - precision: 0.9545 - recall: 0.9166 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1765 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 31/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.8979 - auc: 0.9687 - loss: 0.2869 - precision: 0.9307 - recall: 0.9071 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1726 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 32/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9241 - auc: 0.9826 - loss: 0.2598 - precision: 0.9596 - recall: 0.9182 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1671 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 33/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9331 - auc: 0.9761 - loss: 0.2600 - precision: 0.9490 - recall: 0.9427 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1604 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 34/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9168 - auc: 0.9724 - loss: 0.2774 - precision: 0.9655 - recall: 0.9035 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1589 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 35/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9347 - auc: 0.9706 - loss: 0.2652 - precision: 0.9527 - recall: 0.9376 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1537 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 36/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9025 - auc: 0.9731 - loss: 0.2563 - precision: 0.9350 - recall: 0.9072 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1506 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 37/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9529 - auc: 0.9845 - loss: 0.2262 - precision: 0.9723 - recall: 0.9515 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1463 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 38/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9102 - auc: 0.9740 - loss: 0.2414 - precision: 0.9318 - recall: 0.9221 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1418 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 39/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9241 - auc: 0.9791 - loss: 0.2304 - precision: 0.9303 - recall: 0.9455 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1383 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 40/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9348 - auc: 0.9789 - loss: 0.2282 - precision: 0.9672 - recall: 0.9295 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1353 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 41/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9287 - auc: 0.9864 - loss: 0.2122 - precision: 0.9617 - recall: 0.9244 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1325 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 42/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9469 - auc: 0.9854 - loss: 0.2087 - precision: 0.9739 - recall: 0.9427 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1284 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 43/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9347 - auc: 0.9845 - loss: 0.2075 - precision: 0.9561 - recall: 0.9370 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1259 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 44/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9415 - auc: 0.9825 - loss: 0.1989 - precision: 0.9615 - recall: 0.9431 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1223 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 45/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9504 - auc: 0.9863 - loss: 0.2038 - precision: 0.9620 - recall: 0.9595 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1192 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 46/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9426 - auc: 0.9825 - loss: 0.1881 - precision: 0.9645 - recall: 0.9431 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1161 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 47/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9654 - auc: 0.9937 - loss: 0.1663 - precision: 0.9864 - recall: 0.9590 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1147 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 48/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9154 - auc: 0.9757 - loss: 0.2198 - precision: 0.9524 - recall: 0.9129 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1141 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 49/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9589 - auc: 0.9867 - loss: 0.1679 - precision: 0.9622 - recall: 0.9747 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1119 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 50/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9406 - auc: 0.9862 - loss: 0.1845 - precision: 0.9482 - recall: 0.9593 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1086 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 51/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9478 - auc: 0.9791 - loss: 0.1946 - precision: 0.9696 - recall: 0.9458 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1059 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 52/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9327 - auc: 0.9804 - loss: 0.1925 - precision: 0.9471 - recall: 0.9447 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.1028 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 53/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9449 - auc: 0.9890 - loss: 0.1609 - precision: 0.9570 - recall: 0.9567 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0980 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 54/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9579 - auc: 0.9857 - loss: 0.1726 - precision: 0.9560 - recall: 0.9750 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0966 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 55/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9576 - auc: 0.9852 - loss: 0.1675 - precision: 0.9656 - recall: 0.9665 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0934 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 56/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9365 - auc: 0.9864 - loss: 0.1780 - precision: 0.9718 - recall: 0.9314 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0911 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 57/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9580 - auc: 0.9840 - loss: 0.1657 - precision: 0.9759 - recall: 0.9584 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0890 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 58/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9458 - auc: 0.9888 - loss: 0.1479 - precision: 0.9443 - recall: 0.9708 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0878 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 59/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9713 - auc: 0.9951 - loss: 0.1370 - precision: 0.9641 - recall: 0.9894 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0850 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 60/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9518 - auc: 0.9819 - loss: 0.1784 - precision: 0.9729 - recall: 0.9528 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0834 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 61/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9373 - auc: 0.9822 - loss: 0.1872 - precision: 0.9587 - recall: 0.9455 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0823 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 62/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9517 - auc: 0.9932 - loss: 0.1227 - precision: 0.9604 - recall: 0.9640 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0799 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 63/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 14ms/step - accuracy: 0.9727 - auc: 0.9942 - loss: 0.1318 - precision: 0.9731 - recall: 0.9839 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0803 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 64/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9559 - auc: 0.9904 - loss: 0.1445 - precision: 0.9673 - recall: 0.9649 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0780 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 65/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9767 - auc: 0.9937 - loss: 0.1202 - precision: 0.9723 - recall: 0.9902 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0745 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 66/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 23ms/step - accuracy: 0.9655 - auc: 0.9905 - loss: 0.1328 - precision: 0.9695 - recall: 0.9764 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0736 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 67/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 22ms/step - accuracy: 0.9538 - auc: 0.9929 - loss: 0.1246 - precision: 0.9531 - recall: 0.9723 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0720 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 68/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 22ms/step - accuracy: 0.9771 - auc: 0.9942 - loss: 0.1167 - precision: 0.9819 - recall: 0.9816 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0701 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 69/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9654 - auc: 0.9937 - loss: 0.1176 - precision: 0.9694 - recall: 0.9778 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0697 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 70/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9633 - auc: 0.9951 - loss: 0.1201 - precision: 0.9682 - recall: 0.9719 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0660 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 71/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9380 - auc: 0.9869 - loss: 0.1512 - precision: 0.9411 - recall: 0.9554 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0640 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 72/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9562 - auc: 0.9907 - loss: 0.1288 - precision: 0.9429 - recall: 0.9877 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0619 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 73/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9812 - auc: 0.9930 - loss: 0.1017 - precision: 0.9845 - recall: 0.9857 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0604 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 74/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9613 - auc: 0.9925 - loss: 0.1193 - precision: 0.9603 - recall: 0.9771 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0596 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 75/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9629 - auc: 0.9915 - loss: 0.1160 - precision: 0.9634 - recall: 0.9776 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0587 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 76/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9594 - auc: 0.9893 - loss: 0.1351 - precision: 0.9635 - recall: 0.9712 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0571 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 77/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9773 - auc: 0.9916 - loss: 0.1126 - precision: 0.9840 - recall: 0.9800 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0563 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 78/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9642 - auc: 0.9864 - loss: 0.1389 - precision: 0.9783 - recall: 0.9650 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0552 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 79/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9584 - auc: 0.9945 - loss: 0.1079 - precision: 0.9573 - recall: 0.9718 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0541 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 80/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9778 - auc: 0.9980 - loss: 0.0809 - precision: 0.9787 - recall: 0.9849 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0527 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 81/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9528 - auc: 0.9907 - loss: 0.1304 - precision: 0.9554 - recall: 0.9681 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0517 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 82/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9525 - auc: 0.9914 - loss: 0.1243 - precision: 0.9458 - recall: 0.9779 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0504 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 83/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9658 - auc: 0.9926 - loss: 0.1077 - precision: 0.9712 - recall: 0.9758 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0489 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 84/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9715 - auc: 0.9923 - loss: 0.1049 - precision: 0.9720 - recall: 0.9837 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0467 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 85/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9846 - auc: 0.9975 - loss: 0.0846 - precision: 0.9843 - recall: 0.9913 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0456 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 86/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9484 - auc: 0.9907 - loss: 0.1256 - precision: 0.9680 - recall: 0.9485 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0441 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 87/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9594 - auc: 0.9912 - loss: 0.1161 - precision: 0.9643 - recall: 0.9714 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0452 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 88/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9635 - auc: 0.9904 - loss: 0.1159 - precision: 0.9739 - recall: 0.9688 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0461 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 89/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9430 - auc: 0.9874 - loss: 0.1441 - precision: 0.9609 - recall: 0.9480 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0447 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 90/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9645 - auc: 0.9939 - loss: 0.1073 - precision: 0.9727 - recall: 0.9709 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0438 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 91/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9853 - auc: 0.9968 - loss: 0.0853 - precision: 0.9815 - recall: 0.9949 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0429 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 92/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9638 - auc: 0.9940 - loss: 0.1059 - precision: 0.9713 - recall: 0.9721 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0432 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 93/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9843 - auc: 0.9950 - loss: 0.0773 - precision: 0.9929 - recall: 0.9821 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0426 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 94/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9734 - auc: 0.9974 - loss: 0.0892 - precision: 0.9657 - recall: 0.9899 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0410 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 95/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9721 - auc: 0.9957 - loss: 0.0953 - precision: 0.9703 - recall: 0.9866 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0418 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 96/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9717 - auc: 0.9946 - loss: 0.0955 - precision: 0.9751 - recall: 0.9804 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0408 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 97/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9755 - auc: 0.9967 - loss: 0.0867 - precision: 0.9765 - recall: 0.9832 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0383 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 98/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9509 - auc: 0.9925 - loss: 0.1066 - precision: 0.9661 - recall: 0.9572 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0381 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 99/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9825 - auc: 0.9921 - loss: 0.1000 - precision: 0.9812 - recall: 0.9912 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0365 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Epoch 100/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9508 - auc: 0.9931 - loss: 0.1127 - precision: 0.9766 - recall: 0.9480 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0364 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.0000e-04
    Restoring model weights from the end of the best epoch: 100.
    
    Generando predicciones...


    2025/12/15 20:27:26 WARNING mlflow.models.model: `artifact_path` is deprecated. Please use `name` instead.


    
    ============================================================
    RESULTADOS - NN_Deep_LR0.0001
    ============================================================
    Threshold Estándar (0.5):
      Accuracy:  0.9649
      Precision: 0.9857
      Recall:    0.9583
      F1-Score:  0.9718
    
    Threshold Óptimo (0.244):
      Accuracy:  0.9825
      Precision: 0.9730
      Recall:    1.0000
      F1-Score:  0.9863
    
    ROC-AUC: 0.9950
    ============================================================
    
    
    ============================================================
    Entrenando: NN_VeryDeep_256-128-64-32-16
    ============================================================



<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold">Model: "sequential_5"</span>
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace">┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃<span style="font-weight: bold"> Layer (type)                    </span>┃<span style="font-weight: bold"> Output Shape           </span>┃<span style="font-weight: bold">       Param # </span>┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ L1 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">256</span>)            │         <span style="color: #00af00; text-decoration-color: #00af00">7,936</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_6           │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">256</span>)            │         <span style="color: #00af00; text-decoration-color: #00af00">1,024</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_12 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)            │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">256</span>)            │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L2 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)            │        <span style="color: #00af00; text-decoration-color: #00af00">32,896</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_7           │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)            │           <span style="color: #00af00; text-decoration-color: #00af00">512</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_13 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)            │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">128</span>)            │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L3 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │         <span style="color: #00af00; text-decoration-color: #00af00">8,256</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ batch_normalization_8           │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │           <span style="color: #00af00; text-decoration-color: #00af00">256</span> │
│ (<span style="color: #0087ff; text-decoration-color: #0087ff">BatchNormalization</span>)            │                        │               │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_14 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)            │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">64</span>)             │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L4 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)             │         <span style="color: #00af00; text-decoration-color: #00af00">2,080</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dropout_15 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dropout</span>)            │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">32</span>)             │             <span style="color: #00af00; text-decoration-color: #00af00">0</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ L5 (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                      │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">16</span>)             │           <span style="color: #00af00; text-decoration-color: #00af00">528</span> │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ Output (<span style="color: #0087ff; text-decoration-color: #0087ff">Dense</span>)                  │ (<span style="color: #00d7ff; text-decoration-color: #00d7ff">None</span>, <span style="color: #00af00; text-decoration-color: #00af00">1</span>)              │            <span style="color: #00af00; text-decoration-color: #00af00">17</span> │
└─────────────────────────────────┴────────────────────────┴───────────────┘
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Total params: </span><span style="color: #00af00; text-decoration-color: #00af00">53,505</span> (209.00 KB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">52,609</span> (205.50 KB)
</pre>




<pre style="white-space:pre;overflow-x:auto;line-height:normal;font-family:Menlo,'DejaVu Sans Mono',consolas,'Courier New',monospace"><span style="font-weight: bold"> Non-trainable params: </span><span style="color: #00af00; text-decoration-color: #00af00">896</span> (3.50 KB)
</pre>



    
    Entrenando modelo...
    Epoch 1/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m14s[0m 476ms/step - accuracy: 0.5272 - auc: 0.6623 - loss: 0.8632 - precision: 0.8159 - recall: 0.3641 - val_accuracy: 0.8421 - val_auc: 0.0000e+00 - val_loss: 0.5286 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 2/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.8164 - auc: 0.9042 - loss: 0.4262 - precision: 0.8943 - recall: 0.7880 - val_accuracy: 0.7807 - val_auc: 0.0000e+00 - val_loss: 0.5143 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 3/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9072 - auc: 0.9736 - loss: 0.2811 - precision: 0.9597 - recall: 0.8895 - val_accuracy: 0.7895 - val_auc: 0.0000e+00 - val_loss: 0.5078 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 4/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9334 - auc: 0.9782 - loss: 0.2116 - precision: 0.9432 - recall: 0.9512 - val_accuracy: 0.7982 - val_auc: 0.0000e+00 - val_loss: 0.4876 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 5/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9247 - auc: 0.9794 - loss: 0.1932 - precision: 0.9191 - recall: 0.9616 - val_accuracy: 0.7982 - val_auc: 0.0000e+00 - val_loss: 0.4493 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 6/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9581 - auc: 0.9869 - loss: 0.1423 - precision: 0.9771 - recall: 0.9567 - val_accuracy: 0.8070 - val_auc: 0.0000e+00 - val_loss: 0.4257 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 7/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9650 - auc: 0.9893 - loss: 0.1358 - precision: 0.9736 - recall: 0.9715 - val_accuracy: 0.8860 - val_auc: 0.0000e+00 - val_loss: 0.3571 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 8/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 18ms/step - accuracy: 0.9572 - auc: 0.9860 - loss: 0.1430 - precision: 0.9630 - recall: 0.9660 - val_accuracy: 0.9298 - val_auc: 0.0000e+00 - val_loss: 0.2514 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 9/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9491 - auc: 0.9914 - loss: 0.1256 - precision: 0.9615 - recall: 0.9581 - val_accuracy: 0.9386 - val_auc: 0.0000e+00 - val_loss: 0.2271 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 10/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9597 - auc: 0.9919 - loss: 0.1163 - precision: 0.9798 - recall: 0.9565 - val_accuracy: 0.9474 - val_auc: 0.0000e+00 - val_loss: 0.2002 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 11/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 18ms/step - accuracy: 0.9530 - auc: 0.9913 - loss: 0.1280 - precision: 0.9829 - recall: 0.9483 - val_accuracy: 0.9561 - val_auc: 0.0000e+00 - val_loss: 0.1841 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 12/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9506 - auc: 0.9897 - loss: 0.1225 - precision: 0.9448 - recall: 0.9781 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.1349 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 13/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9681 - auc: 0.9902 - loss: 0.1189 - precision: 0.9841 - recall: 0.9668 - val_accuracy: 0.9825 - val_auc: 0.0000e+00 - val_loss: 0.1070 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 14/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9399 - auc: 0.9723 - loss: 0.2152 - precision: 0.9250 - recall: 0.9766 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0839 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 15/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9674 - auc: 0.9973 - loss: 0.0740 - precision: 0.9752 - recall: 0.9709 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0691 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 16/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9870 - auc: 0.9972 - loss: 0.0558 - precision: 0.9861 - recall: 0.9932 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0564 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 17/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9554 - auc: 0.9939 - loss: 0.0974 - precision: 0.9595 - recall: 0.9687 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0494 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 18/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9767 - auc: 0.9986 - loss: 0.0606 - precision: 0.9904 - recall: 0.9741 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0441 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 19/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9773 - auc: 0.9968 - loss: 0.0701 - precision: 0.9849 - recall: 0.9802 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0380 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 20/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 19ms/step - accuracy: 0.9631 - auc: 0.9976 - loss: 0.0822 - precision: 0.9542 - recall: 0.9855 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0260 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 21/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9819 - auc: 0.9976 - loss: 0.0613 - precision: 0.9863 - recall: 0.9853 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0264 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 22/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9790 - auc: 0.9966 - loss: 0.0642 - precision: 0.9862 - recall: 0.9800 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0301 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 23/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9822 - auc: 0.9987 - loss: 0.0535 - precision: 0.9877 - recall: 0.9840 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0225 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 24/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9799 - auc: 0.9986 - loss: 0.0508 - precision: 0.9923 - recall: 0.9759 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0166 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 25/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9684 - auc: 0.9975 - loss: 0.0779 - precision: 0.9924 - recall: 0.9582 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0172 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 26/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9842 - auc: 0.9988 - loss: 0.0411 - precision: 0.9969 - recall: 0.9786 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0138 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 27/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 18ms/step - accuracy: 0.9639 - auc: 0.9979 - loss: 0.0721 - precision: 0.9683 - recall: 0.9737 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0122 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 28/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9811 - auc: 0.9980 - loss: 0.0540 - precision: 0.9826 - recall: 0.9870 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0122 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 29/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9781 - auc: 0.9993 - loss: 0.0425 - precision: 0.9708 - recall: 0.9940 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0104 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 30/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9810 - auc: 0.9971 - loss: 0.0628 - precision: 0.9800 - recall: 0.9899 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0085 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 31/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9741 - auc: 0.9949 - loss: 0.0699 - precision: 0.9771 - recall: 0.9822 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0070 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 32/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 18ms/step - accuracy: 0.9732 - auc: 0.9985 - loss: 0.0614 - precision: 0.9698 - recall: 0.9856 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0104 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 33/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9887 - auc: 0.9986 - loss: 0.0490 - precision: 0.9854 - recall: 0.9966 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0263 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 34/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9781 - auc: 0.9973 - loss: 0.0709 - precision: 0.9761 - recall: 0.9874 - val_accuracy: 0.9912 - val_auc: 0.0000e+00 - val_loss: 0.0202 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 35/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9836 - auc: 0.9976 - loss: 0.0578 - precision: 0.9802 - recall: 0.9937 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0095 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 36/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9659 - auc: 0.9970 - loss: 0.0696 - precision: 0.9789 - recall: 0.9667 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0060 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 37/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 20ms/step - accuracy: 0.9765 - auc: 0.9969 - loss: 0.0790 - precision: 0.9820 - recall: 0.9785 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0065 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 38/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 20ms/step - accuracy: 0.9620 - auc: 0.9833 - loss: 0.1631 - precision: 0.9825 - recall: 0.9598 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0100 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 39/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 19ms/step - accuracy: 0.9663 - auc: 0.9959 - loss: 0.0953 - precision: 0.9520 - recall: 0.9926 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0090 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 40/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m1s[0m 23ms/step - accuracy: 0.9708 - auc: 0.9935 - loss: 0.0757 - precision: 0.9824 - recall: 0.9702 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0116 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 41/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 26ms/step - accuracy: 1.0000 - auc: 1.0000 - loss: 0.0371 - precision: 1.0000 - recall: 1.0000
    Epoch 41: ReduceLROnPlateau reducing learning rate to 0.0005000000237487257.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9843 - auc: 0.9981 - loss: 0.0525 - precision: 0.9889 - recall: 0.9858 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0134 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 0.0010
    Epoch 42/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9677 - auc: 0.9990 - loss: 0.0535 - precision: 0.9954 - recall: 0.9530 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0116 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 43/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9818 - auc: 0.9989 - loss: 0.0457 - precision: 0.9851 - recall: 0.9857 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0100 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 44/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9815 - auc: 0.9990 - loss: 0.0473 - precision: 0.9836 - recall: 0.9863 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0080 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 45/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9775 - auc: 0.9924 - loss: 0.0728 - precision: 0.9742 - recall: 0.9909 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0060 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 46/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 28ms/step - accuracy: 0.9688 - auc: 1.0000 - loss: 0.0525 - precision: 1.0000 - recall: 0.9565
    Epoch 46: ReduceLROnPlateau reducing learning rate to 0.0002500000118743628.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9879 - auc: 0.9997 - loss: 0.0402 - precision: 0.9964 - recall: 0.9851 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0060 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 5.0000e-04
    Epoch 47/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9862 - auc: 0.9984 - loss: 0.0555 - precision: 0.9856 - recall: 0.9908 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0051 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 48/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9930 - auc: 0.9997 - loss: 0.0258 - precision: 0.9946 - recall: 0.9943 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0045 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 49/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9879 - auc: 0.9997 - loss: 0.0322 - precision: 0.9850 - recall: 0.9947 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0040 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 50/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9861 - auc: 0.9973 - loss: 0.0668 - precision: 0.9808 - recall: 0.9961 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0035 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 51/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9854 - auc: 0.9997 - loss: 0.0330 - precision: 0.9932 - recall: 0.9838 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0048 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 52/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9807 - auc: 0.9983 - loss: 0.0529 - precision: 0.9706 - recall: 0.9976 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0043 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 53/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9777 - auc: 0.9977 - loss: 0.0602 - precision: 0.9829 - recall: 0.9824 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0045 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 54/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9827 - auc: 0.9995 - loss: 0.0344 - precision: 0.9761 - recall: 0.9958 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0044 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 55/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 32ms/step - accuracy: 1.0000 - auc: 1.0000 - loss: 0.0087 - precision: 1.0000 - recall: 1.0000
    Epoch 55: ReduceLROnPlateau reducing learning rate to 0.0001250000059371814.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9919 - auc: 0.9987 - loss: 0.0316 - precision: 0.9882 - recall: 0.9988 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0043 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 2.5000e-04
    Epoch 56/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9908 - auc: 0.9990 - loss: 0.0399 - precision: 0.9937 - recall: 0.9921 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0043 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.2500e-04
    Epoch 57/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9865 - auc: 0.9989 - loss: 0.0371 - precision: 0.9901 - recall: 0.9884 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0043 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.2500e-04
    Epoch 58/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9790 - auc: 0.9991 - loss: 0.0446 - precision: 0.9722 - recall: 0.9933 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0038 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.2500e-04
    Epoch 59/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9767 - auc: 0.9949 - loss: 0.0724 - precision: 0.9813 - recall: 0.9817 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0039 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.2500e-04
    Epoch 60/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 23ms/step - accuracy: 1.0000 - auc: 1.0000 - loss: 0.0159 - precision: 1.0000 - recall: 1.0000
    Epoch 60: ReduceLROnPlateau reducing learning rate to 6.25000029685907e-05.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9856 - auc: 0.9985 - loss: 0.0594 - precision: 0.9930 - recall: 0.9851 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0042 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 1.2500e-04
    Epoch 61/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9943 - auc: 0.9996 - loss: 0.0341 - precision: 0.9959 - recall: 0.9950 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0041 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 6.2500e-05
    Epoch 62/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9910 - auc: 0.9996 - loss: 0.0301 - precision: 0.9926 - recall: 0.9931 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0043 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 6.2500e-05
    Epoch 63/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 17ms/step - accuracy: 0.9878 - auc: 0.9991 - loss: 0.0366 - precision: 0.9959 - recall: 0.9849 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0044 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 6.2500e-05
    Epoch 64/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9940 - auc: 0.9992 - loss: 0.0330 - precision: 0.9934 - recall: 0.9971 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0042 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 6.2500e-05
    Epoch 65/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 24ms/step - accuracy: 1.0000 - auc: 1.0000 - loss: 0.0193 - precision: 1.0000 - recall: 1.0000
    Epoch 65: ReduceLROnPlateau reducing learning rate to 3.125000148429535e-05.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9950 - auc: 0.9998 - loss: 0.0265 - precision: 0.9962 - recall: 0.9960 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0042 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 6.2500e-05
    Epoch 66/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9876 - auc: 0.9994 - loss: 0.0368 - precision: 0.9836 - recall: 0.9964 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0043 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 3.1250e-05
    Epoch 67/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9849 - auc: 0.9995 - loss: 0.0395 - precision: 1.0000 - recall: 0.9756 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0041 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 3.1250e-05
    Epoch 68/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9899 - auc: 0.9988 - loss: 0.0411 - precision: 0.9843 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0039 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 3.1250e-05
    Epoch 69/100
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 15ms/step - accuracy: 0.9662 - auc: 0.9954 - loss: 0.0703 - precision: 0.9668 - recall: 0.9799 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0037 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 3.1250e-05
    Epoch 70/100
    [1m 1/15[0m [32m━[0m[37m━━━━━━━━━━━━━━━━━━━[0m [1m0s[0m 27ms/step - accuracy: 1.0000 - auc: 1.0000 - loss: 0.0028 - precision: 1.0000 - recall: 1.0000
    Epoch 70: ReduceLROnPlateau reducing learning rate to 1.5625000742147677e-05.
    [1m15/15[0m [32m━━━━━━━━━━━━━━━━━━━━[0m[37m[0m [1m0s[0m 16ms/step - accuracy: 0.9969 - auc: 0.9999 - loss: 0.0244 - precision: 0.9952 - recall: 1.0000 - val_accuracy: 1.0000 - val_auc: 0.0000e+00 - val_loss: 0.0040 - val_precision: 0.0000e+00 - val_recall: 0.0000e+00 - learning_rate: 3.1250e-05
    Epoch 70: early stopping
    Restoring model weights from the end of the best epoch: 50.
    
    Generando predicciones...


    2025/12/15 20:28:14 WARNING mlflow.models.model: `artifact_path` is deprecated. Please use `name` instead.


    
    ============================================================
    RESULTADOS - NN_VeryDeep_256-128-64-32-16
    ============================================================
    Threshold Estándar (0.5):
      Accuracy:  0.9561
      Precision: 0.9855
      Recall:    0.9444
      F1-Score:  0.9645
    
    Threshold Óptimo (0.250):
      Accuracy:  0.9912
      Precision: 0.9863
      Recall:    1.0000
      F1-Score:  0.9931
    
    ROC-AUC: 0.9970
    ============================================================
    
    
    ======================================================================
    ✅ TODOS LOS EXPERIMENTOS COMPLETADOS!
    ======================================================================
    
    📊 Para ver y comparar los resultados:
       1. Abre una terminal
       2. Ejecuta: mlflow ui --backend-store-uri sqlite:///mlflow.db
       3. Abre tu navegador en: http://localhost:5000
    
    🔍 En MLflow UI podrás:
       • Comparar métricas de todos los modelos
       • Ver gráficas y matrices de confusión
       • Descargar el mejor modelo
       • Analizar curvas de aprendizaje
    
    💡 Modelo recomendado: NN_Deep_128-64-32-16
    ======================================================================
    



```python
import mlflow
import pandas as pd

# Configurar tracking URI
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Obtener el experimento
experiment = mlflow.get_experiment_by_name("WDBC - Clasificacion - NN - Mejorado")

# Obtener todos los runs
runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])

# Mostrar tabla comparativa
print("📊 COMPARACIÓN DE MODELOS:\n")
columnas_importantes = [
    'run_name',
    'metrics.test_accuracy_opt',
    'metrics.test_f1_opt',
    'metrics.test_roc_auc',
    'metrics.optimal_threshold',
    'params.architecture',
    'params.dropout_rate',
    'params.learning_rate'
]

# Filtrar columnas que existen
columnas_existentes = [col for col in columnas_importantes if col in runs.columns]
df_comparacion = runs[columnas_existentes].sort_values(
    by='metrics.test_f1_opt',
    ascending=False
)

display(df_comparacion)

# Mejor modelo
mejor_run = runs.loc[runs['metrics.test_f1_opt'].idxmax()]
print(f"\n🏆 MEJOR MODELO: {mejor_run['tags.mlflow.runName']}")
print(f"   F1-Score: {mejor_run['metrics.test_f1_opt']:.4f}")
print(f"   Accuracy: {mejor_run['metrics.test_accuracy_opt']:.4f}")
print(f"   ROC-AUC: {mejor_run['metrics.test_roc_auc']:.4f}")
```

    📊 COMPARACIÓN DE MODELOS:
    




  <div id="df-8e632e30-ced6-4fd4-b134-ad118a557bf6" class="colab-df-container">
    <div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>metrics.test_accuracy_opt</th>
      <th>metrics.test_f1_opt</th>
      <th>metrics.test_roc_auc</th>
      <th>metrics.optimal_threshold</th>
      <th>params.architecture</th>
      <th>params.dropout_rate</th>
      <th>params.learning_rate</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.991228</td>
      <td>0.993103</td>
      <td>0.997024</td>
      <td>0.250005</td>
      <td>very_deep</td>
      <td>0.3</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.982456</td>
      <td>0.986301</td>
      <td>0.995040</td>
      <td>0.243839</td>
      <td>deep</td>
      <td>0.3</td>
      <td>0.0001</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.982456</td>
      <td>0.986301</td>
      <td>0.996693</td>
      <td>0.050273</td>
      <td>deep</td>
      <td>0.2</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.982456</td>
      <td>0.986301</td>
      <td>0.995701</td>
      <td>0.147016</td>
      <td>deep</td>
      <td>0.3</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.982456</td>
      <td>0.986301</td>
      <td>0.992063</td>
      <td>0.121384</td>
      <td>medium</td>
      <td>0.3</td>
      <td>0.001</td>
    </tr>
    <tr>
      <th>5</th>
      <td>0.982456</td>
      <td>0.986301</td>
      <td>0.993717</td>
      <td>0.467841</td>
      <td>simple</td>
      <td>0.3</td>
      <td>0.001</td>
    </tr>
  </tbody>
</table>
</div>
    <div class="colab-df-buttons">

  <div class="colab-df-container">
    <button class="colab-df-convert" onclick="convertToInteractive('df-8e632e30-ced6-4fd4-b134-ad118a557bf6')"
            title="Convert this dataframe to an interactive table."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px" viewBox="0 -960 960 960">
    <path d="M120-120v-720h720v720H120Zm60-500h600v-160H180v160Zm220 220h160v-160H400v160Zm0 220h160v-160H400v160ZM180-400h160v-160H180v160Zm440 0h160v-160H620v160ZM180-180h160v-160H180v160Zm440 0h160v-160H620v160Z"/>
  </svg>
    </button>

  <style>
    .colab-df-container {
      display:flex;
      gap: 12px;
    }

    .colab-df-convert {
      background-color: #E8F0FE;
      border: none;
      border-radius: 50%;
      cursor: pointer;
      display: none;
      fill: #1967D2;
      height: 32px;
      padding: 0 0 0 0;
      width: 32px;
    }

    .colab-df-convert:hover {
      background-color: #E2EBFA;
      box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
      fill: #174EA6;
    }

    .colab-df-buttons div {
      margin-bottom: 4px;
    }

    [theme=dark] .colab-df-convert {
      background-color: #3B4455;
      fill: #D2E3FC;
    }

    [theme=dark] .colab-df-convert:hover {
      background-color: #434B5C;
      box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
      filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
      fill: #FFFFFF;
    }
  </style>

    <script>
      const buttonEl =
        document.querySelector('#df-8e632e30-ced6-4fd4-b134-ad118a557bf6 button.colab-df-convert');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      async function convertToInteractive(key) {
        const element = document.querySelector('#df-8e632e30-ced6-4fd4-b134-ad118a557bf6');
        const dataTable =
          await google.colab.kernel.invokeFunction('convertToInteractive',
                                                    [key], {});
        if (!dataTable) return;

        const docLinkHtml = 'Like what you see? Visit the ' +
          '<a target="_blank" href=https://colab.research.google.com/notebooks/data_table.ipynb>data table notebook</a>'
          + ' to learn more about interactive tables.';
        element.innerHTML = '';
        dataTable['output_type'] = 'display_data';
        await google.colab.output.renderOutput(dataTable, element);
        const docLink = document.createElement('div');
        docLink.innerHTML = docLinkHtml;
        element.appendChild(docLink);
      }
    </script>
  </div>


    <div id="df-fda1fee4-89a9-41ef-9fa2-d3bf1a08ed63">
      <button class="colab-df-quickchart" onclick="quickchart('df-fda1fee4-89a9-41ef-9fa2-d3bf1a08ed63')"
                title="Suggest charts"
                style="display:none;">

<svg xmlns="http://www.w3.org/2000/svg" height="24px"viewBox="0 0 24 24"
     width="24px">
    <g>
        <path d="M19 3H5c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h14c1.1 0 2-.9 2-2V5c0-1.1-.9-2-2-2zM9 17H7v-7h2v7zm4 0h-2V7h2v10zm4 0h-2v-4h2v4z"/>
    </g>
</svg>
      </button>

<style>
  .colab-df-quickchart {
      --bg-color: #E8F0FE;
      --fill-color: #1967D2;
      --hover-bg-color: #E2EBFA;
      --hover-fill-color: #174EA6;
      --disabled-fill-color: #AAA;
      --disabled-bg-color: #DDD;
  }

  [theme=dark] .colab-df-quickchart {
      --bg-color: #3B4455;
      --fill-color: #D2E3FC;
      --hover-bg-color: #434B5C;
      --hover-fill-color: #FFFFFF;
      --disabled-bg-color: #3B4455;
      --disabled-fill-color: #666;
  }

  .colab-df-quickchart {
    background-color: var(--bg-color);
    border: none;
    border-radius: 50%;
    cursor: pointer;
    display: none;
    fill: var(--fill-color);
    height: 32px;
    padding: 0;
    width: 32px;
  }

  .colab-df-quickchart:hover {
    background-color: var(--hover-bg-color);
    box-shadow: 0 1px 2px rgba(60, 64, 67, 0.3), 0 1px 3px 1px rgba(60, 64, 67, 0.15);
    fill: var(--button-hover-fill-color);
  }

  .colab-df-quickchart-complete:disabled,
  .colab-df-quickchart-complete:disabled:hover {
    background-color: var(--disabled-bg-color);
    fill: var(--disabled-fill-color);
    box-shadow: none;
  }

  .colab-df-spinner {
    border: 2px solid var(--fill-color);
    border-color: transparent;
    border-bottom-color: var(--fill-color);
    animation:
      spin 1s steps(1) infinite;
  }

  @keyframes spin {
    0% {
      border-color: transparent;
      border-bottom-color: var(--fill-color);
      border-left-color: var(--fill-color);
    }
    20% {
      border-color: transparent;
      border-left-color: var(--fill-color);
      border-top-color: var(--fill-color);
    }
    30% {
      border-color: transparent;
      border-left-color: var(--fill-color);
      border-top-color: var(--fill-color);
      border-right-color: var(--fill-color);
    }
    40% {
      border-color: transparent;
      border-right-color: var(--fill-color);
      border-top-color: var(--fill-color);
    }
    60% {
      border-color: transparent;
      border-right-color: var(--fill-color);
    }
    80% {
      border-color: transparent;
      border-right-color: var(--fill-color);
      border-bottom-color: var(--fill-color);
    }
    90% {
      border-color: transparent;
      border-bottom-color: var(--fill-color);
    }
  }
</style>

      <script>
        async function quickchart(key) {
          const quickchartButtonEl =
            document.querySelector('#' + key + ' button');
          quickchartButtonEl.disabled = true;  // To prevent multiple clicks.
          quickchartButtonEl.classList.add('colab-df-spinner');
          try {
            const charts = await google.colab.kernel.invokeFunction(
                'suggestCharts', [key], {});
          } catch (error) {
            console.error('Error during call to suggestCharts:', error);
          }
          quickchartButtonEl.classList.remove('colab-df-spinner');
          quickchartButtonEl.classList.add('colab-df-quickchart-complete');
        }
        (() => {
          let quickchartButtonEl =
            document.querySelector('#df-fda1fee4-89a9-41ef-9fa2-d3bf1a08ed63 button');
          quickchartButtonEl.style.display =
            google.colab.kernel.accessAllowed ? 'block' : 'none';
        })();
      </script>
    </div>

  <div id="id_4b46b308-c9d8-4139-ac0b-4ef436f4b0c4">
    <style>
      .colab-df-generate {
        background-color: #E8F0FE;
        border: none;
        border-radius: 50%;
        cursor: pointer;
        display: none;
        fill: #1967D2;
        height: 32px;
        padding: 0 0 0 0;
        width: 32px;
      }

      .colab-df-generate:hover {
        background-color: #E2EBFA;
        box-shadow: 0px 1px 2px rgba(60, 64, 67, 0.3), 0px 1px 3px 1px rgba(60, 64, 67, 0.15);
        fill: #174EA6;
      }

      [theme=dark] .colab-df-generate {
        background-color: #3B4455;
        fill: #D2E3FC;
      }

      [theme=dark] .colab-df-generate:hover {
        background-color: #434B5C;
        box-shadow: 0px 1px 3px 1px rgba(0, 0, 0, 0.15);
        filter: drop-shadow(0px 1px 2px rgba(0, 0, 0, 0.3));
        fill: #FFFFFF;
      }
    </style>
    <button class="colab-df-generate" onclick="generateWithVariable('df_comparacion')"
            title="Generate code using this dataframe."
            style="display:none;">

  <svg xmlns="http://www.w3.org/2000/svg" height="24px"viewBox="0 0 24 24"
       width="24px">
    <path d="M7,19H8.4L18.45,9,17,7.55,7,17.6ZM5,21V16.75L18.45,3.32a2,2,0,0,1,2.83,0l1.4,1.43a1.91,1.91,0,0,1,.58,1.4,1.91,1.91,0,0,1-.58,1.4L9.25,21ZM18.45,9,17,7.55Zm-12,3A5.31,5.31,0,0,0,4.9,8.1,5.31,5.31,0,0,0,1,6.5,5.31,5.31,0,0,0,4.9,4.9,5.31,5.31,0,0,0,6.5,1,5.31,5.31,0,0,0,8.1,4.9,5.31,5.31,0,0,0,12,6.5,5.46,5.46,0,0,0,6.5,12Z"/>
  </svg>
    </button>
    <script>
      (() => {
      const buttonEl =
        document.querySelector('#id_4b46b308-c9d8-4139-ac0b-4ef436f4b0c4 button.colab-df-generate');
      buttonEl.style.display =
        google.colab.kernel.accessAllowed ? 'block' : 'none';

      buttonEl.onclick = () => {
        google.colab.notebook.generateWithVariable('df_comparacion');
      }
      })();
    </script>
  </div>

    </div>
  </div>



    
    🏆 MEJOR MODELO: NN_VeryDeep_256-128-64-32-16
       F1-Score: 0.9931
       Accuracy: 0.9912
       ROC-AUC: 0.9970



```python
import mlflow
from PIL import Image
import matplotlib.pyplot as plt

# Obtener el mejor run
mlflow.set_tracking_uri("sqlite:///mlflow.db")
experiment = mlflow.get_experiment_by_name("WDBC - Clasificacion - NN - Mejorado")
runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
mejor_run_id = runs.loc[runs['metrics.test_f1_opt'].idxmax(), 'run_id']

# Descargar artefactos
client = mlflow.tracking.MlflowClient()
artifacts = client.list_artifacts(mejor_run_id)

print("📁 Artefactos disponibles:")
for artifact in artifacts:
    print(f"  • {artifact.path}")

# Ver una gráfica específica
artifact_path = client.download_artifacts(mejor_run_id, "confusion_matrix.png")
img = Image.open(artifact_path)
plt.figure(figsize=(10, 8))
plt.imshow(img)
plt.axis('off')
plt.title("Matriz de Confusión - Mejor Modelo")
plt.show()

# Ver ROC
artifact_path = client.download_artifacts(mejor_run_id, "roc_curve.png")
img = Image.open(artifact_path)
plt.figure(figsize=(10, 8))
plt.imshow(img)
plt.axis('off')
plt.title("Curva ROC - Mejor Modelo")
plt.show()
```

    📁 Artefactos disponibles:
      • confusion_matrix.png
      • precision_recall_curve.png
      • roc_curve.png
      • training_accuracy.png
      • training_auc.png
      • training_loss.png



    Downloading artifacts:   0%|          | 0/1 [00:00<?, ?it/s]



    
![png](IA_MLFLOW_files/IA_MLFLOW_42_2.png)
    



    Downloading artifacts:   0%|          | 0/1 [00:00<?, ?it/s]



    
![png](IA_MLFLOW_files/IA_MLFLOW_42_4.png)
    



