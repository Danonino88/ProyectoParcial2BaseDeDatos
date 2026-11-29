# -*- coding: utf-8 -*-
"""
07_fase3_fraude.py

Fase 3 - Detección de fraude
Modelos:
- Regresión Logística manual (250 iteraciones)
- XGBoost nativo (máximo 1000 árboles, learning_rate=0.05)
- Red Neuronal manual con Backpropagation (mínimo 50 épocas)

Responde:
1) umbral operativo con Recall >=80% y FPR <1.5%
2) comparación PR-AUC y no linealidad
3) época de inicio de sobreajuste

Requiere:
    pip install numpy matplotlib xgboost
"""

import csv
import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from fase3_common import (
    fit_imputer_scaler,
    transform_imputer_scaler,
    train_logistic_binary,
    predict_logistic_binary,
    train_mlp_binary,
    nn_predict_binary,
    binary_pr_curve,
    choose_operating_threshold,
    binary_rates_at_threshold,
    classification_metrics,
    plot_confusion_matrix,
    plot_losses,
    plot_pr_curves,
)

ROOT = Path(__file__).resolve().parent
DB = ROOT / "salidas_parcial2" / "02_etl" / "fintech_fraud_limpia.db"
OUT = ROOT / "salidas_parcial2" / "05_fase3" / "fraude"
OUT.mkdir(parents=True, exist_ok=True)

TRAIN_WHERE = "timestamp < '2025-09-01'"
VALID_WHERE = "timestamp >= '2025-09-01' AND timestamp < '2025-11-01'"
TEST_WHERE  = "timestamp >= '2025-11-01'"

LOGISTIC_MAX_ITER = 250
XGB_N_ESTIMATORS = 1000
XGB_LEARNING_RATE = 0.05

NUMERIC_NAMES = [
    "log_monto",
    "intentos_pin",
    "hora_sin",
    "hora_cos",
    "madrugada",
    "mes_sin",
    "mes_cos",
    "dia_sin",
    "dia_cos",
    "edad",
    "log_ingreso",
    "score_buro",
    "antiguedad_meses",
    "riesgo_historico",
]

CAT_COLUMNS = [
    "moneda",
    "dispositivo",
    "segmento",
    "categoria_mcc",
    "pais",
]


def open_db():
    if not DB.exists():
        raise FileNotFoundError(
            f"Falta {DB}. Ejecuta primero 02_etl_fintech_v2.py"
        )
    c = sqlite3.connect(DB)
    c.execute("PRAGMA query_only=ON")
    c.execute("PRAGMA temp_store=FILE")
    return c


def fit_category_maps(c):
    maps = {}
    for col in CAT_COLUMNS:
        rows = c.execute(
            f"""
            SELECT DISTINCT COALESCE({col},'__missing__')
            FROM dataset_fraude_base
            WHERE {TRAIN_WHERE}
            ORDER BY 1
            """
        ).fetchall()
        vals = [str(r[0]) for r in rows]
        if "__missing__" not in vals:
            vals.append("__missing__")
        maps[col] = vals
    return maps


def feature_names(category_maps):
    names = list(NUMERIC_NAMES)
    for col in CAT_COLUMNS:
        names += [f"{col}={v}" for v in category_maps[col]]
    return names


def load_split(c, where, category_maps, split_name):
    total = c.execute(
        f"SELECT COUNT(*) FROM dataset_fraude_base WHERE {where}"
    ).fetchone()[0]

    names = feature_names(category_maps)
    X = np.empty((total, len(names)), dtype=np.float32)
    y = np.empty(total, dtype=np.int8)

    cat_offsets = {}
    offset = len(NUMERIC_NAMES)
    for col in CAT_COLUMNS:
        vals = category_maps[col]
        cat_offsets[col] = (offset, {v:i for i,v in enumerate(vals)})
        offset += len(vals)

    sql = f"""
    SELECT
      monto,intentos_pin,hora,madrugada,mes,dia_semana,
      edad,ingreso_anual,score_buro,antiguedad_meses,riesgo_historico,
      moneda,dispositivo,segmento,categoria_mcc,pais,is_fraud
    FROM dataset_fraude_base
    WHERE {where}
    ORDER BY tx_id
    """

    cur = c.execute(sql)
    pos = 0

    while True:
        batch = cur.fetchmany(50000)
        if not batch:
            break

        for row in batch:
            (
                monto,pin,hora,madrugada,mes,dia,
                edad,ingreso,score,antig,riesgo,
                moneda,disp,seg,mcc,pais,label
            ) = row

            vals = [
                np.nan if monto is None else math.log1p(max(0.0,float(monto))),
                np.nan if pin is None else float(pin),
                np.nan if hora is None else math.sin(2*math.pi*float(hora)/24.0),
                np.nan if hora is None else math.cos(2*math.pi*float(hora)/24.0),
                np.nan if madrugada is None else float(madrugada),
                np.nan if mes is None else math.sin(2*math.pi*(float(mes)-1)/12.0),
                np.nan if mes is None else math.cos(2*math.pi*(float(mes)-1)/12.0),
                np.nan if dia is None else math.sin(2*math.pi*float(dia)/7.0),
                np.nan if dia is None else math.cos(2*math.pi*float(dia)/7.0),
                np.nan if edad is None else float(edad),
                np.nan if ingreso is None else math.log1p(max(0.0,float(ingreso))),
                np.nan if score is None else float(score),
                np.nan if antig is None else float(antig),
                np.nan if riesgo is None else float(riesgo),
            ]

            X[pos,:len(NUMERIC_NAMES)] = vals
            X[pos,len(NUMERIC_NAMES):] = 0.0

            cats = {
                "moneda": "__missing__" if moneda is None else str(moneda),
                "dispositivo": "__missing__" if disp is None else str(disp),
                "segmento": "__missing__" if seg is None else str(seg),
                "categoria_mcc": "__missing__" if mcc is None else str(mcc),
                "pais": "__missing__" if pais is None else str(pais),
            }

            for col,val in cats.items():
                off,mapping = cat_offsets[col]
                idx = mapping.get(val, mapping.get("__missing__"))
                X[pos,off+idx] = 1.0

            y[pos] = int(label)
            pos += 1

        print(f"{split_name}: {pos:,}/{total:,}")

    return X, y, names


def train_xgboost(Xtr,ytr,Xv,yv,names):
    try:
        import xgboost as xgb
    except Exception as e:
        raise RuntimeError(
            "No fue posible importar xgboost. Instala con: pip install xgboost"
        ) from e

    pos = max(1,int(np.sum(ytr==1)))
    neg = max(1,int(np.sum(ytr==0)))

    dtr = xgb.DMatrix(
        Xtr,
        label=ytr,
        feature_names=names,
        weight=np.where(ytr==1, neg/pos, 1.0),
    )
    dv = xgb.DMatrix(Xv,label=yv,feature_names=names)

    params = {
        "objective":"binary:logistic",
        "eval_metric":["logloss","aucpr"],
        "eta":XGB_LEARNING_RATE,
        "max_depth":6,
        "min_child_weight":5,
        "subsample":0.85,
        "colsample_bytree":0.85,
        "lambda":1.0,
        "alpha":0.0,
        "tree_method":"hist",
        "max_bin":128,
        "seed":42,
        "nthread":-1,
    }

    evals_result = {}

    booster = xgb.train(
        params,
        dtr,
        num_boost_round=XGB_N_ESTIMATORS,
        evals=[(dtr,"train"),(dv,"valid")],
        early_stopping_rounds=50,
        evals_result=evals_result,
        verbose_eval=50,
    )

    booster.save_model(str(OUT/"xgboost_fraude.json"))

    return booster, evals_result


def xgb_predict(booster,X,names):
    import xgboost as xgb
    d=xgb.DMatrix(X,feature_names=names)
    return booster.predict(d)


def plot_threshold(rows, chosen):
    t=np.array([r["threshold"] for r in rows])
    recall=np.array([r["recall"]*100 for r in rows])
    fpr=np.array([r["fpr"]*100 for r in rows])

    plt.figure(figsize=(9,5))
    plt.plot(t,recall,label="Recall fraude (%)")
    plt.plot(t,fpr,label="Falsos positivos (%)")
    plt.axhline(80,linestyle="--",label="Recall mínimo 80%")
    plt.axhline(1.5,linestyle=":",label="FPR máximo 1.5%")
    plt.axvline(chosen["threshold"],linestyle="-.",label=f"Umbral {chosen['threshold']:.3f}")
    plt.xlabel("Umbral de probabilidad")
    plt.ylabel("Porcentaje")
    plt.title("Selección del umbral operativo - validación")
    plt.legend()
    plt.grid(alpha=.25)
    plt.tight_layout()
    plt.savefig(OUT/"F08_umbral_operativo.png",dpi=170,bbox_inches="tight")
    plt.close()


def plot_prauc_bars(values):
    plt.figure(figsize=(8,5))
    bars=plt.bar(list(values.keys()),list(values.values()))
    plt.ylabel("PR-AUC")
    plt.title("Comparación PR-AUC en TEST")
    for b,v in zip(bars,values.values()):
        plt.text(b.get_x()+b.get_width()/2,v,f"{v:.4f}",ha="center",va="bottom")
    plt.tight_layout()
    plt.savefig(OUT/"F10_comparacion_prauc.png",dpi=170,bbox_inches="tight")
    plt.close()


def plot_feature_importance(booster):
    scores=booster.get_score(importance_type="gain")
    rows=sorted(scores.items(),key=lambda x:x[1],reverse=True)[:15]

    with open(OUT/"xgboost_importancia.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow(["variable","gain"])
        w.writerows(rows)

    if rows:
        rows=rows[::-1]
        plt.figure(figsize=(10,7))
        plt.barh([r[0] for r in rows],[r[1] for r in rows])
        plt.xlabel("Gain")
        plt.title("Variables más importantes - XGBoost fraude")
        plt.tight_layout()
        plt.savefig(OUT/"F14_importancia_xgboost.png",dpi=170,bbox_inches="tight")
        plt.close()


def empirical_interactions(c):
    rows = c.execute(f"""
    SELECT
      CASE WHEN monto>=2500 THEN 1 ELSE 0 END monto_alto,
      madrugada,
      CASE WHEN riesgo_historico>=0.15 THEN 1 ELSE 0 END comercio_alto_riesgo,
      COUNT(*) n,
      AVG(is_fraud)*100.0 tasa_fraude
    FROM dataset_fraude_base
    WHERE {TEST_WHERE}
      AND monto IS NOT NULL
      AND riesgo_historico IS NOT NULL
    GROUP BY 1,2,3
    ORDER BY 1,2,3
    """).fetchall()

    with open(OUT/"interacciones_riesgo_test.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow(["monto_alto","madrugada","comercio_alto_riesgo","n","tasa_fraude_pct"])
        w.writerows(rows)

    labels=[]
    rates=[]
    for a,b,d,n,r in rows:
        labels.append(f"M{a}-N{b}-R{d}")
        rates.append(r)

    plt.figure(figsize=(11,5))
    plt.bar(labels,rates)
    plt.ylabel("Fraude (%)")
    plt.xlabel("M=monto alto, N=madrugada, R=comercio alto riesgo")
    plt.title("Interacciones de riesgo en TEST")
    plt.xticks(rotation=35)
    plt.tight_layout()
    plt.savefig(OUT/"F15_interacciones_empiricas.png",dpi=170,bbox_inches="tight")
    plt.close()

    return rows


def main():
    c=open_db()

    maps=fit_category_maps(c)

    print("\nCargando TRAIN...")
    Xtr_raw,ytr,names=load_split(c,TRAIN_WHERE,maps,"TRAIN")
    print("\nCargando VALID...")
    Xv_raw,yv,_=load_split(c,VALID_WHERE,maps,"VALID")
    print("\nCargando TEST...")
    Xt_raw,yt,_=load_split(c,TEST_WHERE,maps,"TEST")

    print("\nImputación y escalado aprendidos SOLO con TRAIN...")
    med,mu,sd=fit_imputer_scaler(Xtr_raw)
    Xtr=transform_imputer_scaler(Xtr_raw,med,mu,sd)
    Xv=transform_imputer_scaler(Xv_raw,med,mu,sd)
    Xt=transform_imputer_scaler(Xt_raw,med,mu,sd)

    del Xtr_raw,Xv_raw,Xt_raw

    np.savez(
        OUT/"preprocesamiento_fraude.npz",
        mediana=med,media=mu,desviacion=sd,
        feature_names=np.array(names,dtype=object),
    )

    # --------------------------------------------------------
    # REGRESIÓN LOGÍSTICA
    # --------------------------------------------------------
    print("\n=== REGRESIÓN LOGÍSTICA ===")
    log_model=train_logistic_binary(
        Xtr,ytr,
        max_iter=LOGISTIC_MAX_ITER,
        lr=0.04,
        batch_size=65536,
        seed=42,
    )
    np.savez(OUT/"logistic_fraude.npz",w=log_model["w"],b=log_model["b"])

    p_log_v=predict_logistic_binary(log_model,Xv)
    p_log_t=predict_logistic_binary(log_model,Xt)

    # --------------------------------------------------------
    # XGBOOST
    # --------------------------------------------------------
    print("\n=== XGBOOST ===")
    booster,xgb_history=train_xgboost(Xtr,ytr,Xv,yv,names)
    p_xgb_v=xgb_predict(booster,Xv,names)
    p_xgb_t=xgb_predict(booster,Xt,names)

    # --------------------------------------------------------
    # RED NEURONAL
    # --------------------------------------------------------
    print("\n=== RED NEURONAL ===")
    nn_model,nn_history=train_mlp_binary(
        Xtr,ytr,Xv,yv,
        hidden1=32,
        hidden2=16,
        lr=0.001,
        batch_size=16384,
        min_epochs=50,
        max_epochs=150,
        patience=12,
        seed=42,
    )
    np.savez(OUT/"red_neuronal_fraude.npz",**nn_model)
    plot_losses(
        nn_history,
        "Red Neuronal - Train loss vs Validation loss",
        OUT/"F11_loss_red_neuronal.png",
    )

    p_nn_v=nn_predict_binary(nn_model,Xv)
    p_nn_t=nn_predict_binary(nn_model,Xt)

    models = {
        "Regresión Logística":(p_log_v,p_log_t),
        "XGBoost":(p_xgb_v,p_xgb_t),
        "Red Neuronal":(p_nn_v,p_nn_t),
    }

    # --------------------------------------------------------
    # PR-AUC
    # --------------------------------------------------------
    curves={}
    prauc={}
    thresholds={}
    metrics_rows=[]

    for name,(pv,pt) in models.items():
        recall,precision,auc=binary_pr_curve(yt,pt)
        curves[name]=(recall,precision,auc)
        prauc[name]=auc

        chosen,rows=choose_operating_threshold(yv,pv,0.80,0.015)
        thresholds[name]=chosen

        test_rates=binary_rates_at_threshold(yt,pt,chosen["threshold"])
        pred=(pt>=chosen["threshold"]).astype(np.int8)
        m=classification_metrics(yt,pred,2)

        metrics_rows.append([
            name,
            auc,
            chosen["threshold"],
            int(chosen["constraint_met"]),
            test_rates["recall"],
            test_rates["precision"],
            test_rates["fpr"],
            m["accuracy"],
            m["macro_f1"],
        ])

        safe=name.lower().replace(" ","_").replace("ó","o").replace("í","i")
        plot_confusion_matrix(
            m["cm"],
            ["Legítima","Fraude"],
            f"Matriz de confusión - {name}",
            OUT/f"F12_matriz_{safe}.png",
        )

        if name=="XGBoost":
            plot_threshold(rows,chosen)

    plot_pr_curves(curves,OUT/"F09_curvas_precision_recall.png")
    plot_prauc_bars(prauc)
    plot_feature_importance(booster)
    interaction_rows=empirical_interactions(c)

    with open(OUT/"metricas_modelos.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow([
            "modelo","pr_auc_test","umbral_validacion",
            "cumple_recall80_fpr1_5_valid",
            "recall_test","precision_test","fpr_test",
            "accuracy_test","macro_f1_test"
        ])
        w.writerows(metrics_rows)

    # Mejor modelo por PR-AUC.
    best=max(prauc,key=prauc.get)

    summary={
        "mejor_modelo_pr_auc":best,
        "pr_auc":prauc,
        "umbrales":thresholds,
        "red_neuronal":{
            "epocas_entrenadas":len(nn_history["train_loss"]),
            "mejor_epoca":nn_history["best_epoch"],
            "inicio_sobreajuste":nn_history["overfit_epoch"],
        },
        "xgboost":{
            "max_arboles_configurados":XGB_N_ESTIMATORS,
            "learning_rate":XGB_LEARNING_RATE,
            "best_iteration":int(getattr(booster,"best_iteration",-1)),
        },
    }

    with open(OUT/"respuesta_preguntas_fraude.json","w",encoding="utf-8") as f:
        json.dump(summary,f,ensure_ascii=False,indent=2)

    c.close()

    print("\n========================================")
    print("RESULTADOS FRAUDE")
    print("========================================")
    for row in metrics_rows:
        print(
            f"{row[0]} | PR-AUC={row[1]:.4f} | "
            f"umbral={row[2]:.3f} | Recall={row[4]:.4f} | "
            f"Precision={row[5]:.4f} | FPR={row[6]:.4f}"
        )

    print("\nRed neuronal:")
    print("  Mejor época:",nn_history["best_epoch"])
    print("  Inicio sobreajuste:",nn_history["overfit_epoch"])
    print("\nSalida:",OUT)


if __name__=="__main__":
    main()
