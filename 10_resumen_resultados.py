# -*- coding: utf-8 -*-
"""
10_resumen_resultados.py

Ejecutar DESPUÉS de:
07_fase3_fraude.py
08_fase3_churn.py
09_fase3_energy.py

Lee los JSON generados y muestra, en lenguaje compacto,
las respuestas que luego irán al documento final.
"""

import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT/"salidas_parcial2"/"05_fase3"

FILES={
    "fraude":BASE/"fraude"/"respuesta_preguntas_fraude.json",
    "churn":BASE/"churn"/"respuesta_preguntas_churn.json",
    "energia":BASE/"energia"/"respuesta_preguntas_energy.json",
}


def load(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Falta {path}. Ejecuta primero el script de Fase 3 correspondiente."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    f=load(FILES["fraude"])
    c=load(FILES["churn"])
    e=load(FILES["energia"])

    print("\n" + "="*72)
    print("A. DETECCIÓN DE FRAUDE")
    print("="*72)

    print("\nPR-AUC:")
    for model,value in f["pr_auc"].items():
        print(f"  {model}: {value:.6f}")

    print("\nUmbrales elegidos con VALID:")
    for model,row in f["umbrales"].items():
        print(
            f"  {model}: t={row['threshold']:.3f}, "
            f"Recall={row['recall']:.4f}, "
            f"FPR={row['fpr']:.4f}, "
            f"cumple={row['constraint_met']}"
        )

    print(
        "\nRed Neuronal: mejor época =",
        f["red_neuronal"]["mejor_epoca"],
        "| inicio sobreajuste =",
        f["red_neuronal"]["inicio_sobreajuste"],
    )

    print("\n" + "="*72)
    print("B. ABANDONO DE CLIENTES")
    print("="*72)

    print(
        f"\nPCA-5 explica "
        f"{c['pca5_varianza_explicada']*100:.2f}% de la varianza."
    )

    print("\nMacro F1:")
    for model,value in c["macro_f1"].items():
        print(f"  {model}: {value:.6f}")

    print("\nDegradación por PCA-5:")
    print(
        f"  Regresión Logística: {c['degradacion']['logistica']:.6f}"
    )
    print(
        f"  XGBoost: {c['degradacion']['xgboost']:.6f}"
    )

    print(
        "\nMejor variable de transición:",
        c["variable_mejor_transicion"]["variable"],
        "| AUC promedio:",
        f"{c['variable_mejor_transicion']['auc_promedio']:.4f}",
    )

    fn=c["canal_mayor_fn_clase2"]
    if fn:
        print(
            "Canal con mayor FN Clase 2:",
            fn["canal"],
            f"| FN rate={fn['fn_rate']*100:.2f}%",
            f"| modelo={fn['modelo']}",
        )

    print("\n" + "="*72)
    print("C. ESTABILIDAD DE RED ELÉCTRICA")
    print("="*72)

    print("\nDefinición operativa de clases:")
    for k,v in e["definicion_clases"].items():
        print(f"  {k}: {v}")

    q1=e["pregunta_1_red_neuronal_temp_mayor_30_industrial"]
    print("\nRed Neuronal, T>30°C, zona industrial:")
    print(f"  n subset: {q1['n_subset']}")
    print(f"  Recall Clase 2: {q1['recall_clase2']:.6f}")
    print(f"  Precision Clase 2: {q1['precision_clase2']:.6f}")

    q2=e["pregunta_2_pca_fisico"]
    print(
        "\nPCA físico: componente que más separa Clase 0 y 1 =",
        q2["componente_mayor_separacion"],
    )
    print("Variables dominantes:")
    for r in q2["variables_dominantes"]:
        print(
            f"  {r['variable']}: loading={r['loading']:.6f}"
        )

    q3=e["pregunta_3_infraestructura"]
    print(
        "\nVulnerabilidad por infraestructura "
        f"(modelo={q3['modelo_usado']}):"
    )
    for r in q3["filas"]:
        print(
            f"  {r['infraestructura']}: "
            f"crítica={r['tasa_critica_real']*100:.3f}% | "
            f"error={r['tasa_error_clasificacion']*100:.3f}%"
        )

    print("\n" + "="*72)
    print("Este resumen es la base de las respuestas del PDF final.")
    print("="*72)


if __name__=="__main__":
    main()
