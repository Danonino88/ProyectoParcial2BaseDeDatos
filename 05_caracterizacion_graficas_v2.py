# -*- coding: utf-8 -*-
"""
05_caracterizacion_graficas_v2.py

Genera gráficas de Fase 1 y Fase 2.
Incluye formatos ya usados en prácticas anteriores:
- barras / histogramas
- scatter 2D
- PCA 2D coloreado por clase real
- un 3D SOLO cuando aporta a una interacción explícita

IMPORTANTE:
Los PCA de este archivo son EXPLORATORIOS para visualización.
NO se reutilizan para entrenar modelos.
El PCA del experimento final se volverá a ajustar SOLO con TRAIN.
"""

import sqlite3
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
ETL = ROOT / "salidas_parcial2" / "02_etl"
OUT = ROOT / "salidas_parcial2" / "03_caracterizacion_graficas"
OUT.mkdir(parents=True, exist_ok=True)

DBF = ETL / "fintech_fraud_limpia.db"
DBC = ETL / "ecommerce_churn_limpia.db"
DBE = ETL / "smart_grid_energy_limpia.db"


def con(path):
    if not path.exists():
        raise FileNotFoundError(f"Falta {path}. Ejecuta primero los ETL.")
    c = sqlite3.connect(path)
    c.execute("PRAGMA query_only=ON")
    c.execute("PRAGMA temp_store=FILE")
    return c


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=170, bbox_inches="tight")
    plt.close()


def median_impute(X):
    X = np.asarray(X, dtype=float)
    for j in range(X.shape[1]):
        col = X[:, j]
        med = np.nanmedian(col)
        if not np.isfinite(med):
            med = 0.0
        col[~np.isfinite(col)] = med
        X[:, j] = col
    return X


def standardize(X):
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def pca2(X):
    Xs = standardize(median_impute(X.copy()))
    cov = np.cov(Xs, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)
    idx = np.argsort(vals)[::-1]
    vals = vals[idx]
    vecs = vecs[:, idx]
    coords = Xs @ vecs[:, :2]
    ratio = vals / vals.sum()
    return coords, ratio


def rows_array(cursor, ncols):
    data = cursor.fetchall()
    X = np.empty((len(data), ncols), dtype=float)
    for i, row in enumerate(data):
        for j in range(ncols):
            X[i, j] = np.nan if row[j] is None else float(row[j])
    return X, data


def grafica_fraude():
    c = con(DBF)

    # F01: distribución real de clases.
    d = c.execute("""
      SELECT is_fraud,COUNT(*) FROM dataset_fraude_base
      GROUP BY is_fraud ORDER BY is_fraud
    """).fetchall()
    labels = ["Legítima","Fraude"]
    values = [d[0][1],d[1][1]]
    plt.figure(figsize=(7,5))
    bars = plt.bar(labels,values)
    plt.ylabel("Transacciones")
    plt.title("Distribución de clases - Fraude")
    for b,v in zip(bars,values):
        plt.text(b.get_x()+b.get_width()/2,v,f"{v:,}",ha="center",va="bottom")
    save("F01_distribucion_clases_fraude.png")

    # F02: temporal; responde si madrugada tiene mayor riesgo.
    d = c.execute("""
      SELECT hora,100.0*AVG(CAST(is_fraud AS REAL))
      FROM dataset_fraude_base
      WHERE hora IS NOT NULL
      GROUP BY hora ORDER BY hora
    """).fetchall()
    plt.figure(figsize=(10,5))
    plt.plot([r[0] for r in d],[r[1] for r in d],marker="o")
    plt.xticks(range(24))
    plt.xlabel("Hora del día")
    plt.ylabel("Fraude (%)")
    plt.title("Tasa de fraude por hora")
    plt.grid(alpha=.25)
    save("F02_tasa_fraude_por_hora.png")

    # F03: tasa por rango de monto.
    d = c.execute("""
      SELECT rango,AVG(is_fraud)*100.0
      FROM (
        SELECT is_fraud,
          CASE WHEN monto<100 THEN 'Menos de 100'
               WHEN monto<500 THEN '100-499'
               WHEN monto<1000 THEN '500-999'
               WHEN monto<2500 THEN '1000-2499'
               ELSE '2500 o más' END rango,
          CASE WHEN monto<100 THEN 1 WHEN monto<500 THEN 2 WHEN monto<1000 THEN 3
               WHEN monto<2500 THEN 4 ELSE 5 END orden
        FROM dataset_fraude_base WHERE monto IS NOT NULL
      )
      GROUP BY rango,orden ORDER BY orden
    """).fetchall()
    plt.figure(figsize=(9,5))
    bars = plt.bar([r[0] for r in d],[r[1] for r in d])
    plt.ylabel("Fraude (%)")
    plt.title("Tasa de fraude por monto")
    plt.xticks(rotation=15)
    for b,r in zip(bars,d):
        plt.text(b.get_x()+b.get_width()/2,r[1],f"{r[1]:.2f}%",ha="center",va="bottom")
    save("F03_tasa_fraude_por_monto.png")

    # F04: riesgo histórico.
    d = c.execute("""
      SELECT rango,AVG(is_fraud)*100.0
      FROM (
        SELECT is_fraud,
          CASE WHEN riesgo_historico<.05 THEN '<0.05'
               WHEN riesgo_historico<.10 THEN '0.05-0.09'
               WHEN riesgo_historico<.15 THEN '0.10-0.14'
               ELSE '>=0.15' END rango,
          CASE WHEN riesgo_historico<.05 THEN 1 WHEN riesgo_historico<.10 THEN 2
               WHEN riesgo_historico<.15 THEN 3 ELSE 4 END orden
        FROM dataset_fraude_base WHERE riesgo_historico IS NOT NULL
      )
      GROUP BY rango,orden ORDER BY orden
    """).fetchall()
    plt.figure(figsize=(8,5))
    bars = plt.bar([r[0] for r in d],[r[1] for r in d])
    plt.ylabel("Fraude (%)")
    plt.xlabel("Riesgo histórico del comercio")
    plt.title("Fraude según riesgo histórico del comercio")
    save("F04_fraude_por_riesgo_comercio.png")

    # Muestra determinista: SOLO visualización, no entrenamiento.
    q = """
      SELECT monto,intentos_pin,hora,edad,ingreso_anual,score_buro,
             antiguedad_meses,riesgo_historico,is_fraud
      FROM dataset_fraude_base
      WHERE tx_id % 167 = 0
    """
    data = c.execute(q).fetchall()
    X = np.array([
        [np.nan if v is None else float(v) for v in row[:-1]]
        for row in data
    ], dtype=float)
    y = np.array([int(row[-1]) for row in data])

    # Reducimos sesgo de variables monetarias antes del PCA exploratorio.
    for j in (0,4):
        col = X[:,j]
        mask = np.isfinite(col) & (col >= 0)
        col[mask] = np.log1p(col[mask])
        X[:,j] = col

    coords, ratio = pca2(X)
    plt.figure(figsize=(8,6))
    for cls,name in [(0,"Legítima"),(1,"Fraude")]:
        m = y==cls
        plt.scatter(coords[m,0],coords[m,1],s=12,alpha=.35,label=name)
    plt.xlabel(f"PC1 ({ratio[0]*100:.1f}% var.)")
    plt.ylabel(f"PC2 ({ratio[1]*100:.1f}% var.)")
    plt.title("PCA 2D exploratorio - clase real de fraude")
    plt.legend()
    save("F05_pca_2d_clase_real.png")

    # Scatter tipo prácticas anteriores: 2 variables + color de clase.
    q = """
      SELECT monto,riesgo_historico,is_fraud
      FROM dataset_fraude_base
      WHERE tx_id % 211 = 0
        AND monto IS NOT NULL AND riesgo_historico IS NOT NULL
    """
    d = c.execute(q).fetchall()
    monto = np.array([r[0] for r in d],float)
    riesgo = np.array([r[1] for r in d],float)
    yy = np.array([r[2] for r in d],int)
    plt.figure(figsize=(8,6))
    for cls,name in [(0,"Legítima"),(1,"Fraude")]:
        m=yy==cls
        plt.scatter(np.log1p(monto[m]),riesgo[m],s=13,alpha=.35,label=name)
    plt.xlabel("log(1 + monto)")
    plt.ylabel("Riesgo histórico del comercio")
    plt.title("Monto vs riesgo del comercio - clase real")
    plt.legend()
    save("F06_scatter_monto_riesgo.png")

    # 3D justificado por la pregunta: monto + horario + riesgo MCC/comercio.
    q = """
      SELECT monto,hora,riesgo_historico,is_fraud
      FROM dataset_fraude_base
      WHERE tx_id % 503 = 0
        AND monto IS NOT NULL AND hora IS NOT NULL AND riesgo_historico IS NOT NULL
    """
    d = c.execute(q).fetchall()
    fig = plt.figure(figsize=(9,7))
    ax = fig.add_subplot(111, projection="3d")
    for cls,name in [(0,"Legítima"),(1,"Fraude")]:
        rr=[r for r in d if r[3]==cls]
        ax.scatter(
            [np.log1p(r[0]) for r in rr],
            [r[1] for r in rr],
            [r[2] for r in rr],
            s=10, alpha=.3, label=name
        )
    ax.set_xlabel("log(1 + monto)")
    ax.set_ylabel("Hora")
    ax.set_zlabel("Riesgo comercio")
    ax.set_title("Interacción 3D: monto + hora + riesgo")
    ax.legend()
    save("F07_interaccion_riesgo_3d.png")

    c.close()


def grafica_churn():
    c = con(DBC)

    d = c.execute("""
      SELECT riesgo_abandono,COUNT(*) FROM dataset_churn_base
      GROUP BY riesgo_abandono ORDER BY riesgo_abandono
    """).fetchall()
    plt.figure(figsize=(8,5))
    bars=plt.bar([f"Clase {r[0]}" for r in d],[r[1] for r in d])
    plt.ylabel("Usuarios")
    plt.title("Distribución de riesgo de abandono")
    save("C01_distribucion_clases_churn.png")

    variables = [
        ("tasa_rebote","Tasa de rebote","C02_tasa_rebote_por_clase.png"),
        ("duracion_promedio_sesion","Duración promedio de sesión (s)","C03_duracion_por_clase.png"),
        ("dias_envio_promedio","Días de envío promedio","C04_dias_envio_por_clase.png"),
        ("tasa_devoluciones","Tasa de devoluciones","C05_devoluciones_por_clase.png"),
    ]
    for col,label,filename in variables:
        d=c.execute(f"""
          SELECT riesgo_abandono,AVG({col})
          FROM dataset_churn_base
          GROUP BY riesgo_abandono ORDER BY riesgo_abandono
        """).fetchall()
        plt.figure(figsize=(8,5))
        bars=plt.bar([f"Clase {r[0]}" for r in d],[r[1] for r in d])
        plt.ylabel(label)
        plt.title(f"{label} por clase de riesgo")
        save(filename)

    d=c.execute("""
      SELECT canal_adquisicion,
             100.0*AVG(CASE WHEN riesgo_abandono=2 THEN 1.0 ELSE 0.0 END)
      FROM dataset_churn_base
      WHERE canal_adquisicion IS NOT NULL
      GROUP BY canal_adquisicion
      ORDER BY 2 DESC
    """).fetchall()
    plt.figure(figsize=(10,5))
    plt.bar([r[0] for r in d],[r[1] for r in d])
    plt.ylabel("Usuarios Clase 2 (%)")
    plt.title("Proporción de riesgo alto por canal")
    plt.xticks(rotation=20)
    save("C06_riesgo_alto_por_canal.png")

    # PCA 2D exploratorio coloreado por clase real.
    q="""
      SELECT edad,suscripcion_prime,sesiones_count,duracion_promedio_sesion,
             paginas_promedio,tasa_rebote,ordenes_count,gasto_total,ticket_promedio,
             dias_envio_promedio,tasa_devoluciones,calificacion_promedio,
             riesgo_abandono
      FROM dataset_churn_base
      WHERE user_id % 31 = 0
    """
    d=c.execute(q).fetchall()
    X=np.array([
        [np.nan if v is None else float(v) for v in row[:-1]]
        for row in d
    ],float)
    y=np.array([int(row[-1]) for row in d])
    # Log en variables muy sesgadas.
    for j in (2,6,7,8):
        col=X[:,j]
        m=np.isfinite(col)&(col>=0)
        col[m]=np.log1p(col[m])
        X[:,j]=col
    coords,ratio=pca2(X)
    plt.figure(figsize=(8,6))
    for cls in (0,1,2):
        m=y==cls
        plt.scatter(coords[m,0],coords[m,1],s=12,alpha=.35,label=f"Clase {cls}")
    plt.xlabel(f"PC1 ({ratio[0]*100:.1f}% var.)")
    plt.ylabel(f"PC2 ({ratio[1]*100:.1f}% var.)")
    plt.title("PCA 2D exploratorio - clases reales de churn")
    plt.legend()
    save("C07_pca_2d_clase_real.png")

    # Scatter 2D directo: variables explícitas de la pregunta.
    q="""
      SELECT tasa_rebote,duracion_promedio_sesion,riesgo_abandono
      FROM dataset_churn_base
      WHERE user_id % 41 = 0
        AND tasa_rebote IS NOT NULL
        AND duracion_promedio_sesion IS NOT NULL
    """
    d=c.execute(q).fetchall()
    plt.figure(figsize=(8,6))
    for cls in (0,1,2):
        rr=[r for r in d if r[2]==cls]
        plt.scatter([r[0] for r in rr],[r[1] for r in rr],
                    s=12,alpha=.3,label=f"Clase {cls}")
    plt.xlabel("Tasa de rebote")
    plt.ylabel("Duración promedio de sesión")
    plt.title("Navegación: rebote vs duración - clase real")
    plt.legend()
    save("C08_scatter_rebote_duracion.png")

    c.close()


def grafica_energy():
    c=con(DBE)

    # Muestras deterministas SOLO para histogramas/scatter.
    d=c.execute("""
      SELECT voltaje_v FROM dataset_energy_base
      WHERE lectura_id % 101 = 0 AND voltaje_v IS NOT NULL
    """).fetchall()
    plt.figure(figsize=(8,5))
    plt.hist([r[0] for r in d],bins=35,edgecolor="black")
    plt.xlabel("Voltaje (V)")
    plt.ylabel("Frecuencia")
    plt.title("Distribución de voltaje")
    save("E01_distribucion_voltaje.png")

    d=c.execute("""
      SELECT corriente_a FROM dataset_energy_base
      WHERE lectura_id % 101 = 0 AND corriente_a IS NOT NULL
    """).fetchall()
    plt.figure(figsize=(8,5))
    plt.hist([r[0] for r in d],bins=35,edgecolor="black")
    plt.xlabel("Corriente (A)")
    plt.ylabel("Frecuencia")
    plt.title("Distribución de corriente")
    save("E02_distribucion_corriente.png")

    d=c.execute("""
      SELECT zona,AVG(temperatura_c)
      FROM dataset_energy_base
      WHERE temperatura_c IS NOT NULL
      GROUP BY zona ORDER BY zona
    """).fetchall()
    plt.figure(figsize=(10,5))
    plt.bar([r[0] for r in d],[r[1] for r in d])
    plt.ylabel("Temperatura promedio (°C)")
    plt.title("Temperatura promedio por zona")
    plt.xticks(rotation=20)
    save("E03_temperatura_por_zona.png")

    d=c.execute("""
      SELECT infraestructura_antigua,COUNT(DISTINCT substation_id)
      FROM dataset_energy_base GROUP BY infraestructura_antigua
      ORDER BY infraestructura_antigua
    """).fetchall()
    names=["Moderna (>=2005)" if r[0]==0 else "Antigua (<2005)" for r in d]
    plt.figure(figsize=(7,5))
    plt.bar(names,[r[1] for r in d])
    plt.ylabel("Subestaciones")
    plt.title("Infraestructura antigua vs moderna")
    save("E04_antiguedad_subestaciones.png")

    d=c.execute("""
      SELECT zona,AVG(consumo_kwh)
      FROM dataset_energy_base
      WHERE consumo_kwh IS NOT NULL
      GROUP BY zona ORDER BY AVG(consumo_kwh) DESC
    """).fetchall()
    plt.figure(figsize=(10,5))
    plt.bar([r[0] for r in d],[r[1] for r in d])
    plt.ylabel("Consumo promedio (kWh)")
    plt.title("Consumo promedio por zona")
    plt.xticks(rotation=20)
    save("E05_consumo_por_zona.png")

    # PCA exploratorio: todavía NO existe la clase objetivo 0/1/2.
    q="""
      SELECT voltaje_v,corriente_a,factor_potencia,consumo_kwh,
             temperatura_c,humedad_pct,velocidad_viento,capacidad_mw,
             anio_instalacion,zona
      FROM dataset_energy_base
      WHERE lectura_id % 181 = 0
    """
    d=c.execute(q).fetchall()
    X=np.array([
        [np.nan if v is None else float(v) for v in row[:-1]]
        for row in d
    ],float)
    zones=np.array([str(row[-1]) for row in d])
    coords,ratio=pca2(X)
    plt.figure(figsize=(8,6))
    for z in sorted(set(zones)):
        m=zones==z
        plt.scatter(coords[m,0],coords[m,1],s=11,alpha=.3,label=z)
    plt.xlabel(f"PC1 ({ratio[0]*100:.1f}% var.)")
    plt.ylabel(f"PC2 ({ratio[1]*100:.1f}% var.)")
    plt.title("PCA 2D exploratorio de lecturas - color por zona")
    plt.legend(fontsize=8)
    save("E06_pca_2d_por_zona.png")

    c.close()


def main():
    print("Generando gráficas de caracterización...")
    grafica_fraude()
    print("  Fraude listo.")
    grafica_churn()
    print("  Churn listo.")
    grafica_energy()
    print("  Energía listo.")
    print("\nSalida:",OUT)
    print("\nNOTA:")
    print("- PCA de este script = visualización exploratoria.")
    print("- Para modelado, PCA se ajustará nuevamente SOLO con TRAIN.")
    print("- La gráfica 3D de fraude se justifica por la interacción monto+hora+riesgo.")
    print("- Energía no se colorea por Clase 0/1/2 porque esa etiqueta aún no existe.")


if __name__=="__main__":
    main()
