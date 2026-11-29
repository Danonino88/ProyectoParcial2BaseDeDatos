# -*- coding: utf-8 -*-
"""
03_etl_churn_v2.py

Crea:
    salidas_parcial2/02_etl/ecommerce_churn_limpia.db

Regla central:
primero se limpian y agregan sesiones/órdenes;
después queda UNA FILA POR USUARIO.
La división train/validación/test se hace posteriormente por usuario.
"""

import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "ecommerce_churn_ltv.db"
OUTDIR = ROOT / "salidas_parcial2" / "02_etl"
OUTDIR.mkdir(parents=True, exist_ok=True)
DST = OUTDIR / "ecommerce_churn_limpia.db"


def main():
    if not SRC.exists():
        raise FileNotFoundError(SRC)
    if DST.exists():
        DST.unlink()

    con = sqlite3.connect(DST)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("PRAGMA temp_store=FILE")
    con.execute("ATTACH DATABASE ? AS src", (str(SRC),))

    print("1/5 Usuarios...")
    con.executescript("""
    CREATE TABLE usuarios_limpios AS
    WITH d AS (
      SELECT *,
             ROW_NUMBER() OVER(PARTITION BY user_id ORDER BY rowid) rn
      FROM src.usuarios
    )
    SELECT
      user_id,
      CASE
        WHEN edad IS NULL OR edad IN (-999,-50,999999.9)
          OR edad < 18 OR edad > 100
        THEN NULL ELSE edad
      END edad,
      CASE
        WHEN canal_adquisicion IS NULL OR TRIM(canal_adquisicion)=''
        THEN NULL ELSE LOWER(TRIM(canal_adquisicion))
      END canal_adquisicion,
      CASE WHEN suscripcion_prime IN (0,1) THEN suscripcion_prime END suscripcion_prime,
      CASE WHEN riesgo_abandono IN (0,1,2) THEN riesgo_abandono END riesgo_abandono
    FROM d WHERE rn=1;

    CREATE UNIQUE INDEX idx_users ON usuarios_limpios(user_id);
    """)

    print("2/5 Sesiones...")
    con.executescript("""
    CREATE TABLE sesiones_limpias AS
    WITH d AS (
      SELECT *,
             ROW_NUMBER() OVER(PARTITION BY session_id ORDER BY rowid) rn
      FROM src.sesiones_web
    )
    SELECT
      session_id,
      user_id,
      CASE
        WHEN duracion_seg IS NULL OR duracion_seg IN (-999,-50,999999.9)
          OR duracion_seg < 0
        THEN NULL ELSE duracion_seg
      END duracion_seg,
      CASE
        WHEN paginas_vistas IS NULL OR paginas_vistas IN (-999,-50,999999.9)
          OR paginas_vistas < 0
        THEN NULL ELSE paginas_vistas
      END paginas_vistas,
      CASE
        WHEN dispositivo_os IS NULL OR TRIM(dispositivo_os)=''
        THEN NULL ELSE LOWER(TRIM(dispositivo_os))
      END dispositivo_os,
      CASE WHEN rebote IN (0,1) THEN rebote END rebote
    FROM d WHERE rn=1;

    CREATE UNIQUE INDEX idx_sessions ON sesiones_limpias(session_id);
    CREATE INDEX idx_sessions_user ON sesiones_limpias(user_id);
    """)

    print("3/5 Órdenes...")
    con.executescript("""
    CREATE TABLE ordenes_limpias AS
    WITH d AS (
      SELECT *,
             ROW_NUMBER() OVER(PARTITION BY order_id ORDER BY rowid) rn
      FROM src.ordenes_compra
    )
    SELECT
      order_id,
      user_id,
      CASE
        WHEN total_pagado IS NULL OR total_pagado IN (-999,-50,999999.9)
          OR total_pagado < 0
        THEN NULL ELSE total_pagado
      END total_pagado,
      CASE WHEN dias_envio BETWEEN 0 AND 365 THEN dias_envio END dias_envio,
      CASE WHEN devuelto IN (0,1) THEN devuelto END devuelto,
      CASE
        WHEN calificacion_estrellas IS NULL
          OR calificacion_estrellas IN (-999,-50,999999.9)
          OR calificacion_estrellas < 1 OR calificacion_estrellas > 5
        THEN NULL ELSE calificacion_estrellas
      END calificacion_estrellas
    FROM d WHERE rn=1;

    CREATE UNIQUE INDEX idx_orders ON ordenes_limpias(order_id);
    CREATE INDEX idx_orders_user ON ordenes_limpias(user_id);
    """)

    print("4/5 Agregaciones por usuario...")
    con.executescript("""
    CREATE TABLE sesiones_por_usuario AS
    SELECT
      user_id,
      COUNT(*) sesiones_count,
      AVG(duracion_seg) duracion_promedio_sesion,
      AVG(paginas_vistas) paginas_promedio,
      AVG(CAST(rebote AS REAL)) tasa_rebote,
      AVG(CASE WHEN dispositivo_os='android' THEN 1.0 ELSE 0.0 END) prop_android,
      AVG(CASE WHEN dispositivo_os='ios' THEN 1.0 ELSE 0.0 END) prop_ios,
      AVG(CASE WHEN dispositivo_os='windows' THEN 1.0 ELSE 0.0 END) prop_windows,
      AVG(CASE WHEN dispositivo_os='macos' THEN 1.0 ELSE 0.0 END) prop_macos
    FROM sesiones_limpias
    GROUP BY user_id;

    CREATE UNIQUE INDEX idx_sessions_agg ON sesiones_por_usuario(user_id);

    CREATE TABLE ordenes_por_usuario AS
    SELECT
      user_id,
      COUNT(*) ordenes_count,
      SUM(total_pagado) gasto_total,
      AVG(total_pagado) ticket_promedio,
      AVG(dias_envio) dias_envio_promedio,
      AVG(CAST(devuelto AS REAL)) tasa_devoluciones,
      AVG(calificacion_estrellas) calificacion_promedio
    FROM ordenes_limpias
    GROUP BY user_id;

    CREATE UNIQUE INDEX idx_orders_agg ON ordenes_por_usuario(user_id);
    """)

    print("5/5 Dataset una fila por usuario...")
    con.executescript("""
    CREATE TABLE dataset_churn_base AS
    SELECT
      u.user_id,
      u.edad,
      u.canal_adquisicion,
      u.suscripcion_prime,

      COALESCE(s.sesiones_count,0) sesiones_count,
      s.duracion_promedio_sesion,
      s.paginas_promedio,
      s.tasa_rebote,
      s.prop_android,
      s.prop_ios,
      s.prop_windows,
      s.prop_macos,
      CASE WHEN s.user_id IS NULL THEN 1 ELSE 0 END sin_sesiones,

      COALESCE(o.ordenes_count,0) ordenes_count,
      o.gasto_total,
      o.ticket_promedio,
      o.dias_envio_promedio,
      o.tasa_devoluciones,
      o.calificacion_promedio,
      CASE WHEN o.user_id IS NULL THEN 1 ELSE 0 END sin_ordenes,

      u.riesgo_abandono
    FROM usuarios_limpios u
    LEFT JOIN sesiones_por_usuario s USING(user_id)
    LEFT JOIN ordenes_por_usuario o USING(user_id);

    CREATE UNIQUE INDEX idx_churn_dataset_user ON dataset_churn_base(user_id);
    CREATE INDEX idx_churn_y ON dataset_churn_base(riesgo_abandono);
    CREATE INDEX idx_churn_channel ON dataset_churn_base(canal_adquisicion);
    """)

    print("\nVERIFICACIÓN")
    checks = [
        ("Usuarios originales", "SELECT COUNT(*) FROM src.usuarios"),
        ("Usuarios únicos", "SELECT COUNT(*) FROM usuarios_limpios"),
        ("Sesiones originales", "SELECT COUNT(*) FROM src.sesiones_web"),
        ("Sesiones únicas", "SELECT COUNT(*) FROM sesiones_limpias"),
        ("Órdenes originales", "SELECT COUNT(*) FROM src.ordenes_compra"),
        ("Órdenes únicas", "SELECT COUNT(*) FROM ordenes_limpias"),
        ("Dataset final", "SELECT COUNT(*) FROM dataset_churn_base"),
    ]
    for name, sql in checks:
        print(f"{name:25s}: {con.execute(sql).fetchone()[0]:,}")

    print("\nClases:")
    for row in con.execute("""
      SELECT riesgo_abandono, COUNT(*),
             ROUND(100.0*COUNT(*)/(SELECT COUNT(*) FROM dataset_churn_base),3)
      FROM dataset_churn_base
      GROUP BY riesgo_abandono ORDER BY riesgo_abandono
    """):
        print(row)

    con.commit()
    con.close()
    print("\nLISTO:", DST)


if __name__ == "__main__":
    main()
