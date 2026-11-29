# -*- coding: utf-8 -*-
"""
01_auditoria_bases_v2.py
Auditoría profunda SIN modificar las bases originales.

Colocar junto a:
- fintech_fraud.db
- ecommerce_churn_ltv.db
- smart_grid_energy.db

Ejecutar:
    py 01_auditoria_bases_v2.py

Salida:
    salidas_parcial2/01_auditoria/
"""

import csv
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "salidas_parcial2" / "01_auditoria"
OUT.mkdir(parents=True, exist_ok=True)

DATABASES = {
    "fintech_fraud.db": {
        "clientes": {
            "id": "client_id",
            "categorical": ["segmento"],
            "numeric": ["edad", "ingreso_anual", "score_buro", "antiguedad_meses"],
        },
        "comercios": {
            "id": "merchant_id",
            "categorical": ["categoria_mcc", "pais"],
            "numeric": ["riesgo_historico"],
        },
        "transacciones": {
            "id": "tx_id",
            "categorical": ["moneda", "dispositivo"],
            "numeric": ["monto", "intentos_pin", "is_fraud"],
        },
    },
    "ecommerce_churn_ltv.db": {
        "usuarios": {
            "id": "user_id",
            "categorical": ["canal_adquisicion"],
            "numeric": ["edad", "suscripcion_prime", "riesgo_abandono"],
        },
        "sesiones_web": {
            "id": "session_id",
            "categorical": ["dispositivo_os"],
            "numeric": ["duracion_seg", "paginas_vistas", "rebote"],
        },
        "ordenes_compra": {
            "id": "order_id",
            "categorical": [],
            "numeric": [
                "total_pagado", "dias_envio", "devuelto",
                "calificacion_estrellas"
            ],
        },
    },
    "smart_grid_energy.db": {
        "subestaciones": {
            "id": "substation_id",
            "categorical": ["zona"],
            "numeric": ["capacidad_mw", "anio_instalacion"],
        },
        "lecturas_medidores": {
            "id": "lectura_id",
            "categorical": ["zona"],
            "numeric": ["corriente_a", "factor_potencia", "consumo_kwh"],
        },
        "telemetria_clima": {
            "id": "clima_id",
            "categorical": ["zona"],
            "numeric": ["temperatura_c", "humedad_pct", "velocidad_viento"],
        },
    },
}

SENTINELS = (-999.0, -50.0, 999999.9)


def qi(x):
    return '"' + x.replace('"', '""') + '"'


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def audit_db(db_name, tables):
    path = ROOT / db_name
    if not path.exists():
        raise FileNotFoundError(path)

    con = sqlite3.connect(path)
    con.execute("PRAGMA query_only=ON")
    con.execute("PRAGMA temp_store=FILE")

    summary = []
    nulls = []
    sentinels = []
    cats = []

    print("\n" + "=" * 88)
    print("AUDITORÍA:", db_name)
    print("=" * 88)

    for table, cfg in tables.items():
        total = con.execute(f"SELECT COUNT(*) FROM {qi(table)}").fetchone()[0]
        unique_ids = con.execute(
            f"SELECT COUNT(DISTINCT {qi(cfg['id'])}) FROM {qi(table)}"
        ).fetchone()[0]
        dups = total - unique_ids

        print(f"\n[{table}]")
        print(f"  Filas totales      : {total:,}")
        print(f"  IDs únicos         : {unique_ids:,}")
        print(f"  Duplicados por ID  : {dups:,}")

        summary.append([db_name, table, total, unique_ids, dups])

        cols = [r[1] for r in con.execute(f"PRAGMA table_info({qi(table)})")]
        for col in cols:
            n = con.execute(
                f"SELECT COUNT(*) FROM {qi(table)} WHERE {qi(col)} IS NULL"
            ).fetchone()[0]
            nulls.append([db_name, table, col, n])

        for col in cfg["numeric"]:
            for val in SENTINELS:
                n = con.execute(
                    f"SELECT COUNT(*) FROM {qi(table)} WHERE {qi(col)}=?",
                    (val,),
                ).fetchone()[0]
                if n:
                    print(f"  Sentinel {col}={val:g}: {n:,}")
                    sentinels.append([db_name, table, col, val, n])

        for col in cfg["categorical"]:
            print(f"  Variantes de {col}:")
            data = con.execute(
                f"""
                SELECT {qi(col)}, COUNT(*) n
                FROM {qi(table)}
                GROUP BY {qi(col)}
                ORDER BY n DESC
                LIMIT 20
                """
            ).fetchall()
            for value, n in data:
                normalized = None if value is None else str(value).strip().lower()
                print(f"    {value!r:30s} -> {normalized!r:24s} {n:,}")
                cats.append([db_name, table, col, value, normalized, n])

    # Auditorías específicas que no se capturan con tipo numérico.
    if db_name == "smart_grid_energy.db":
        total_v = con.execute(
            "SELECT COUNT(*) FROM lecturas_medidores WHERE LOWER(voltaje_v) LIKE '%v%'"
        ).fetchone()[0]
        print(f"\nVoltajes almacenados con 'V' como texto: {total_v:,}")

        invalid_pf = con.execute("""
            SELECT COUNT(*) FROM lecturas_medidores
            WHERE factor_potencia IS NOT NULL
              AND factor_potencia NOT IN (-999,-50,999999.9)
              AND (factor_potencia <= 0 OR factor_potencia > 1)
        """).fetchone()[0]
        print(f"Factor de potencia fuera de (0,1]: {invalid_pf:,}")

        invalid_current = con.execute("""
            SELECT COUNT(*) FROM lecturas_medidores
            WHERE corriente_a IS NOT NULL
              AND corriente_a NOT IN (-999,-50,999999.9)
              AND corriente_a < 0
        """).fetchone()[0]
        print(f"Corrientes negativas no-sentinel: {invalid_current:,}")

    con.close()
    return summary, nulls, sentinels, cats


def main():
    all_summary = []
    all_nulls = []
    all_sentinels = []
    all_cats = []

    for db, tables in DATABASES.items():
        a, b, c, d = audit_db(db, tables)
        all_summary += a
        all_nulls += b
        all_sentinels += c
        all_cats += d

    write_csv(
        OUT / "01_resumen_registros.csv",
        ["base", "tabla", "filas", "ids_unicos", "duplicados_por_id"],
        all_summary,
    )
    write_csv(
        OUT / "02_nulos.csv",
        ["base", "tabla", "columna", "nulos"],
        all_nulls,
    )
    write_csv(
        OUT / "03_sentinelas.csv",
        ["base", "tabla", "columna", "valor", "cantidad"],
        all_sentinels,
    )
    write_csv(
        OUT / "04_variantes_categoricas.csv",
        ["base", "tabla", "columna", "original", "normalizado", "cantidad"],
        all_cats,
    )

    print("\nAUDITORÍA TERMINADA")
    print("Salida:", OUT)


if __name__ == "__main__":
    main()
