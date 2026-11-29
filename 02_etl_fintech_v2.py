# -*- coding: utf-8 -*-
"""
02_etl_fintech_v2.py

Crea:
    salidas_parcial2/02_etl/fintech_fraud_limpia.db

No modifica fintech_fraud.db.

Limpieza:
- deduplicación por ID
- -999, -50, 999999.9 -> NULL cuando son sentinelas
- normalización de textos
- unión transacción + cliente + comercio
- variables de calendario
- NO imputación, NO escalado, NO PCA todavía
"""

import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "fintech_fraud.db"
OUTDIR = ROOT / "salidas_parcial2" / "02_etl"
OUTDIR.mkdir(parents=True, exist_ok=True)
DST = OUTDIR / "fintech_fraud_limpia.db"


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

    print("1/4 Clientes...")
    con.executescript("""
    CREATE TABLE clientes_limpios AS
    WITH d AS (
      SELECT *,
             ROW_NUMBER() OVER(PARTITION BY client_id ORDER BY rowid) rn
      FROM src.clientes
    )
    SELECT
      client_id,
      CASE WHEN edad BETWEEN 18 AND 100 THEN edad END edad,
      CASE
        WHEN ingreso_anual IS NULL OR ingreso_anual IN (-999,-50,999999.9)
             OR ingreso_anual <= 0
        THEN NULL ELSE ingreso_anual
      END ingreso_anual,
      CASE
        WHEN score_buro IS NULL OR score_buro IN (-999,-50,999999.9)
             OR score_buro < 300 OR score_buro > 850
        THEN NULL ELSE score_buro
      END score_buro,
      CASE WHEN antiguedad_meses >= 0 THEN antiguedad_meses END antiguedad_meses,
      CASE
        WHEN segmento IS NULL OR TRIM(segmento)='' THEN NULL
        ELSE LOWER(TRIM(segmento))
      END segmento
    FROM d WHERE rn=1;

    CREATE UNIQUE INDEX idx_cliente ON clientes_limpios(client_id);
    """)

    print("2/4 Comercios...")
    con.executescript("""
    CREATE TABLE comercios_limpios AS
    WITH d AS (
      SELECT *,
             ROW_NUMBER() OVER(PARTITION BY merchant_id ORDER BY rowid) rn
      FROM src.comercios
    )
    SELECT
      merchant_id,
      CASE
        WHEN categoria_mcc IS NULL OR TRIM(categoria_mcc)='' THEN NULL
        ELSE LOWER(TRIM(categoria_mcc))
      END categoria_mcc,
      CASE
        WHEN pais IS NULL OR TRIM(pais)='' THEN NULL
        ELSE UPPER(TRIM(pais))
      END pais,
      CASE
        WHEN riesgo_historico IS NULL
          OR riesgo_historico IN (-999,-50,999999.9)
          OR riesgo_historico < 0 OR riesgo_historico > 1
        THEN NULL ELSE riesgo_historico
      END riesgo_historico
    FROM d WHERE rn=1;

    CREATE UNIQUE INDEX idx_merchant ON comercios_limpios(merchant_id);
    """)

    print("3/4 Transacciones...")
    con.executescript("""
    CREATE TABLE transacciones_limpias AS
    WITH d AS (
      SELECT *,
             ROW_NUMBER() OVER(PARTITION BY tx_id ORDER BY rowid) rn
      FROM src.transacciones
    )
    SELECT
      tx_id,
      client_id,
      merchant_id,
      timestamp,
      CASE
        WHEN monto IS NULL OR monto IN (-999,-50,999999.9) OR monto <= 0
        THEN NULL ELSE monto
      END monto,
      CASE
        WHEN moneda IS NULL OR TRIM(moneda)='' THEN NULL
        ELSE UPPER(TRIM(moneda))
      END moneda,
      CASE
        WHEN dispositivo IS NULL OR TRIM(dispositivo)='' THEN NULL
        ELSE LOWER(TRIM(dispositivo))
      END dispositivo,
      CASE WHEN intentos_pin BETWEEN 0 AND 20 THEN intentos_pin END intentos_pin,
      CASE WHEN is_fraud IN (0,1) THEN is_fraud END is_fraud,
      CAST(STRFTIME('%H', timestamp) AS INTEGER) hora,
      CAST(STRFTIME('%m', timestamp) AS INTEGER) mes,
      CAST(STRFTIME('%w', timestamp) AS INTEGER) dia_semana,
      CASE
        WHEN CAST(STRFTIME('%H', timestamp) AS INTEGER) BETWEEN 1 AND 5
        THEN 1 ELSE 0
      END madrugada
    FROM d WHERE rn=1;

    CREATE UNIQUE INDEX idx_tx ON transacciones_limpias(tx_id);
    CREATE INDEX idx_tx_time ON transacciones_limpias(timestamp);
    CREATE INDEX idx_tx_client ON transacciones_limpias(client_id);
    CREATE INDEX idx_tx_merchant ON transacciones_limpias(merchant_id);
    """)

    print("4/4 Dataset integrado...")
    con.executescript("""
    CREATE TABLE dataset_fraude_base AS
    SELECT
      t.tx_id,
      t.timestamp,
      t.client_id,
      t.merchant_id,
      t.monto,
      t.moneda,
      t.dispositivo,
      t.intentos_pin,
      t.hora,
      t.mes,
      t.dia_semana,
      t.madrugada,
      c.edad,
      c.ingreso_anual,
      c.score_buro,
      c.antiguedad_meses,
      c.segmento,
      m.categoria_mcc,
      m.pais,
      m.riesgo_historico,
      t.is_fraud
    FROM transacciones_limpias t
    LEFT JOIN clientes_limpios c USING(client_id)
    LEFT JOIN comercios_limpios m USING(merchant_id);

    CREATE UNIQUE INDEX idx_fraud_dataset_tx ON dataset_fraude_base(tx_id);
    CREATE INDEX idx_fraud_dataset_time ON dataset_fraude_base(timestamp);
    CREATE INDEX idx_fraud_dataset_y ON dataset_fraude_base(is_fraud);
    """)

    print("\nVERIFICACIÓN")
    checks = [
        ("Transacciones originales", "SELECT COUNT(*) FROM src.transacciones"),
        ("Transacciones únicas", "SELECT COUNT(*) FROM transacciones_limpias"),
        ("Dataset final", "SELECT COUNT(*) FROM dataset_fraude_base"),
        ("Fraude", "SELECT COUNT(*) FROM dataset_fraude_base WHERE is_fraud=1"),
        ("Legítimo", "SELECT COUNT(*) FROM dataset_fraude_base WHERE is_fraud=0"),
    ]
    for name, sql in checks:
        print(f"{name:25s}: {con.execute(sql).fetchone()[0]:,}")

    print("\nTasa de fraude:")
    for row in con.execute("""
      SELECT is_fraud, COUNT(*),
             ROUND(100.0*COUNT(*)/(SELECT COUNT(*) FROM dataset_fraude_base),4)
      FROM dataset_fraude_base
      GROUP BY is_fraud ORDER BY is_fraud
    """):
        print(row)

    con.commit()
    con.close()
    print("\nLISTO:", DST)


if __name__ == "__main__":
    main()
