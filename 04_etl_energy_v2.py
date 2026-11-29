# -*- coding: utf-8 -*-
"""
04_etl_energy_v2.py

Crea:
    salidas_parcial2/02_etl/smart_grid_energy_limpia.db

Corrige:
- duplicados
- voltaje almacenado como texto ("217.35 V")
- sentinelas -999, -50, 999999.9
- zonas con espacios/capitalización
- JOIN de clima sin multiplicar lecturas

NO inventa Clase 0/1/2.
"""

import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "smart_grid_energy.db"
OUTDIR = ROOT / "salidas_parcial2" / "02_etl"
OUTDIR.mkdir(parents=True, exist_ok=True)
DST = OUTDIR / "smart_grid_energy_limpia.db"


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

    print("1/5 Subestaciones...")
    con.executescript("""
    CREATE TABLE subestaciones_limpias AS
    SELECT
      substation_id,
      LOWER(TRIM(zona)) zona,
      CASE WHEN capacidad_mw > 0 THEN capacidad_mw END capacidad_mw,
      CASE WHEN anio_instalacion BETWEEN 1900 AND 2026 THEN anio_instalacion END anio_instalacion
    FROM src.subestaciones;

    CREATE UNIQUE INDEX idx_substation ON subestaciones_limpias(substation_id);
    """)

    print("2/5 Lecturas...")
    con.executescript("""
    CREATE TABLE lecturas_limpias AS
    WITH d AS (
      SELECT *,
             ROW_NUMBER() OVER(PARTITION BY lectura_id ORDER BY rowid) rn
      FROM src.lecturas_medidores
    ),
    p AS (
      SELECT
        lectura_id,
        substation_id,
        CASE WHEN zona IS NULL OR TRIM(zona)='' THEN NULL ELSE LOWER(TRIM(zona)) END zona_lectura,
        hora_idx,
        CASE
          WHEN voltaje_v IS NULL OR TRIM(voltaje_v)='' THEN NULL
          ELSE CAST(REPLACE(LOWER(TRIM(voltaje_v)),' v','') AS REAL)
        END volt_num,
        corriente_a,
        factor_potencia,
        consumo_kwh
      FROM d WHERE rn=1
    )
    SELECT
      lectura_id,
      substation_id,
      zona_lectura,
      hora_idx,
      CASE
        WHEN volt_num IN (-999,-50,999999.9)
          OR volt_num <= 0 OR volt_num > 1000
        THEN NULL ELSE volt_num
      END voltaje_v,
      CASE
        WHEN corriente_a IS NULL OR corriente_a IN (-999,-50,999999.9)
          OR corriente_a < 0 OR corriente_a > 100000
        THEN NULL ELSE corriente_a
      END corriente_a,
      CASE
        WHEN factor_potencia IS NULL OR factor_potencia IN (-999,-50,999999.9)
          OR factor_potencia <= 0 OR factor_potencia > 1
        THEN NULL ELSE factor_potencia
      END factor_potencia,
      CASE
        WHEN consumo_kwh IS NULL OR consumo_kwh IN (-999,-50,999999.9)
          OR consumo_kwh < 0
        THEN NULL ELSE consumo_kwh
      END consumo_kwh
    FROM p;

    CREATE UNIQUE INDEX idx_reading ON lecturas_limpias(lectura_id);
    CREATE INDEX idx_reading_sub ON lecturas_limpias(substation_id);
    CREATE INDEX idx_reading_hour ON lecturas_limpias(hora_idx);
    """)

    print("3/5 Clima...")
    con.executescript("""
    CREATE TABLE clima_limpio AS
    WITH d AS (
      SELECT *,
             ROW_NUMBER() OVER(PARTITION BY clima_id ORDER BY rowid) rn
      FROM src.telemetria_clima
    )
    SELECT
      clima_id,
      CASE WHEN zona IS NULL OR TRIM(zona)='' THEN NULL ELSE LOWER(TRIM(zona)) END zona,
      hora_idx,
      CASE
        WHEN temperatura_c IS NULL OR temperatura_c IN (-999,-50,999999.9)
          OR temperatura_c < -80 OR temperatura_c > 80
        THEN NULL ELSE temperatura_c
      END temperatura_c,
      CASE
        WHEN humedad_pct IS NULL OR humedad_pct IN (-999,-50,999999.9)
          OR humedad_pct < 0 OR humedad_pct > 100
        THEN NULL ELSE humedad_pct
      END humedad_pct,
      CASE
        WHEN velocidad_viento IS NULL OR velocidad_viento IN (-999,-50,999999.9)
          OR velocidad_viento < 0 OR velocidad_viento > 200
        THEN NULL ELSE velocidad_viento
      END velocidad_viento
    FROM d WHERE rn=1;

    CREATE UNIQUE INDEX idx_weather ON clima_limpio(clima_id);
    CREATE INDEX idx_weather_zone_hour ON clima_limpio(zona,hora_idx);
    """)

    print("4/5 Clima una fila por zona/hora...")
    con.executescript("""
    CREATE TABLE clima_por_zona_hora AS
    SELECT
      zona,
      hora_idx,
      AVG(temperatura_c) temperatura_c,
      AVG(humedad_pct) humedad_pct,
      AVG(velocidad_viento) velocidad_viento,
      COUNT(*) mediciones_clima
    FROM clima_limpio
    WHERE zona IS NOT NULL
    GROUP BY zona,hora_idx;

    CREATE UNIQUE INDEX idx_weather_zh ON clima_por_zona_hora(zona,hora_idx);
    """)

    print("5/5 Dataset integrado...")
    con.executescript("""
    CREATE TABLE dataset_energy_base AS
    SELECT
      l.lectura_id,
      l.substation_id,
      s.zona,
      l.zona_lectura,
      l.hora_idx,
      l.voltaje_v,
      l.corriente_a,
      l.factor_potencia,
      l.consumo_kwh,
      s.capacidad_mw,
      s.anio_instalacion,
      c.temperatura_c,
      c.humedad_pct,
      c.velocidad_viento,
      CASE WHEN s.anio_instalacion < 2005 THEN 1 ELSE 0 END infraestructura_antigua,
      CASE
        WHEN l.voltaje_v IS NOT NULL
         AND l.corriente_a IS NOT NULL
         AND l.factor_potencia IS NOT NULL
        THEN (l.voltaje_v*l.corriente_a*l.factor_potencia)/1000.0
      END potencia_kw_estimada
    FROM lecturas_limpias l
    LEFT JOIN subestaciones_limpias s USING(substation_id)
    LEFT JOIN clima_por_zona_hora c
      ON c.zona=s.zona AND c.hora_idx=l.hora_idx;

    CREATE UNIQUE INDEX idx_energy_dataset_reading ON dataset_energy_base(lectura_id);
    CREATE INDEX idx_energy_dataset_hour ON dataset_energy_base(hora_idx);
    CREATE INDEX idx_energy_dataset_sub ON dataset_energy_base(substation_id);
    CREATE INDEX idx_energy_dataset_zone ON dataset_energy_base(zona);
    """)

    print("\nVERIFICACIÓN")
    checks = [
        ("Lecturas originales", "SELECT COUNT(*) FROM src.lecturas_medidores"),
        ("Lecturas únicas", "SELECT COUNT(*) FROM lecturas_limpias"),
        ("Clima original", "SELECT COUNT(*) FROM src.telemetria_clima"),
        ("Clima único", "SELECT COUNT(*) FROM clima_limpio"),
        ("Dataset final", "SELECT COUNT(*) FROM dataset_energy_base"),
    ]
    for name, sql in checks:
        print(f"{name:25s}: {con.execute(sql).fetchone()[0]:,}")

    print("Rango hora_idx:", con.execute(
        "SELECT MIN(hora_idx),MAX(hora_idx) FROM dataset_energy_base"
    ).fetchone())

    print("\nIMPORTANTE: todavía NO se crea Clase 0/1/2.")
    con.commit()
    con.close()
    print("\nLISTO:", DST)


if __name__ == "__main__":
    main()
