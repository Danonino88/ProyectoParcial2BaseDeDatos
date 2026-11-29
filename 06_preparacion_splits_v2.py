# -*- coding: utf-8 -*-
"""
06_preparacion_splits_v2.py

Define divisiones reproducibles SIN fuga de información.

Fraude:
    división TEMPORAL.
    Train: 2025-01-01 a 2025-08-31
    Valid: 2025-09-01 a 2025-10-31
    Test : 2025-11-01 a 2025-12-31

Churn:
    división ESTRATIFICADA y DETERMINISTA por usuario.
    70% train / 15% valid / 15% test.
    NO divide sesiones: ya existe una sola fila por usuario.

Energía:
    división TEMPORAL por hora_idx:
    70% / 15% / 15%.

Genera:
    salidas_parcial2/04_splits/
"""

import csv
import json
import sqlite3
from pathlib import Path

ROOT=Path(__file__).resolve().parent
ETL=ROOT/"salidas_parcial2"/"02_etl"
OUT=ROOT/"salidas_parcial2"/"04_splits"
OUT.mkdir(parents=True,exist_ok=True)

DBF=ETL/"fintech_fraud_limpia.db"
DBC=ETL/"ecommerce_churn_limpia.db"
DBE=ETL/"smart_grid_energy_limpia.db"
SPLIT_DB=OUT/"splits_churn.db"


def fraud_summary():
    c=sqlite3.connect(DBF)
    sql="""
    SELECT split,is_fraud,COUNT(*) FROM (
      SELECT is_fraud,
        CASE
          WHEN timestamp<'2025-09-01' THEN 'train'
          WHEN timestamp<'2025-11-01' THEN 'valid'
          ELSE 'test'
        END split
      FROM dataset_fraude_base
    )
    GROUP BY split,is_fraud ORDER BY split,is_fraud
    """
    d=c.execute(sql).fetchall()
    c.close()
    return d


def create_churn_split():
    if SPLIT_DB.exists():
        SPLIT_DB.unlink()
    out=sqlite3.connect(SPLIT_DB)
    out.execute("ATTACH DATABASE ? AS clean",(str(DBC),))
    # Orden pseudoaleatorio DETERMINISTA dentro de cada clase.
    # No depende del orden físico de las filas.
    out.executescript("""
    CREATE TABLE churn_split AS
    WITH base AS (
      SELECT
        user_id,
        riesgo_abandono,
        ROW_NUMBER() OVER (
          PARTITION BY riesgo_abandono
          ORDER BY ABS((user_id*1103515245 + 12345) % 2147483647)
        ) rn,
        COUNT(*) OVER(PARTITION BY riesgo_abandono) n
      FROM clean.dataset_churn_base
    )
    SELECT
      user_id,
      riesgo_abandono,
      CASE
        WHEN rn <= CAST(n*0.70 AS INTEGER) THEN 'train'
        WHEN rn <= CAST(n*0.85 AS INTEGER) THEN 'valid'
        ELSE 'test'
      END split
    FROM base;

    CREATE UNIQUE INDEX idx_churn_split_user ON churn_split(user_id);
    CREATE INDEX idx_churn_split_set ON churn_split(split);
    """)
    d=out.execute("""
      SELECT split,riesgo_abandono,COUNT(*)
      FROM churn_split
      GROUP BY split,riesgo_abandono
      ORDER BY split,riesgo_abandono
    """).fetchall()
    out.commit()
    out.close()
    return d


def energy_summary():
    c=sqlite3.connect(DBE)
    mn,mx=c.execute("SELECT MIN(hora_idx),MAX(hora_idx) FROM dataset_energy_base").fetchone()
    total_hours=mx-mn+1
    train_end=mn+int(total_hours*0.70)-1
    valid_end=mn+int(total_hours*0.85)-1
    d=c.execute("""
      SELECT split,COUNT(*) FROM (
        SELECT CASE
          WHEN hora_idx<=? THEN 'train'
          WHEN hora_idx<=? THEN 'valid'
          ELSE 'test'
        END split
        FROM dataset_energy_base
      )
      GROUP BY split ORDER BY split
    """,(train_end,valid_end)).fetchall()
    c.close()
    return d,(mn,train_end,valid_end,mx)


def main():
    for p in (DBF,DBC,DBE):
        if not p.exists():
            raise FileNotFoundError(f"Falta {p}. Ejecuta ETL primero.")

    f=fraud_summary()
    c=create_churn_split()
    e,bounds=energy_summary()

    with open(OUT/"resumen_splits.csv","w",newline="",encoding="utf-8-sig") as fh:
        w=csv.writer(fh)
        w.writerow(["dataset","split","clase","registros"])
        for split,cls,n in f:
            w.writerow(["fraude",split,cls,n])
        for split,cls,n in c:
            w.writerow(["churn",split,cls,n])
        for split,n in e:
            w.writerow(["energia",split,"sin_clase_definida",n])

    config={
      "fraude":{
        "criterio":"temporal",
        "train":"timestamp < 2025-09-01",
        "valid":"2025-09-01 <= timestamp < 2025-11-01",
        "test":"timestamp >= 2025-11-01"
      },
      "churn":{
        "criterio":"estratificado_determinista_por_usuario",
        "proporciones":[0.70,0.15,0.15],
        "seed_o_azar":"NO: orden pseudo-hash determinista"
      },
      "energia":{
        "criterio":"temporal_por_hora_idx",
        "limites":{
          "min":bounds[0],
          "train_end":bounds[1],
          "valid_end":bounds[2],
          "max":bounds[3]
        }
      }
    }
    with open(OUT/"config_splits.json","w",encoding="utf-8") as fh:
        json.dump(config,fh,ensure_ascii=False,indent=2)

    print("\nFRAUDE")
    for r in f: print(r)
    print("\nCHURN")
    for r in c: print(r)
    print("\nENERGÍA")
    for r in e: print(r)
    print("Límites hora_idx:",bounds)
    print("\nSalida:",OUT)


if __name__=="__main__":
    main()
