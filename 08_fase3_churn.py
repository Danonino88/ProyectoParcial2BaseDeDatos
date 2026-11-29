# -*- coding: utf-8 -*-
"""
08_fase3_churn.py

Fase 3 - Abandono de clientes
Modelos:
- Regresión Logística multiclase manual (250 iteraciones)
- XGBoost multiclase nativo (máximo 1000 árboles, learning_rate=0.05)
- Red Neuronal multiclase manual con Backpropagation

Responde:
1) variables que mejor discriminan Riesgo Medio
2) varianza explicada por PCA-5 y degradación de Macro F1
3) falsos negativos de Clase 2 por canal de adquisición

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
    fit_pca,
    transform_pca,
    train_logistic_multiclass,
    predict_logistic_multiclass,
    train_mlp_multiclass,
    nn_predict_multiclass,
    classification_metrics,
    binary_auc_rank,
    plot_confusion_matrix,
    plot_losses,
)

ROOT = Path(__file__).resolve().parent
DB = ROOT / "salidas_parcial2" / "02_etl" / "ecommerce_churn_limpia.db"
SPLIT_DB = ROOT / "salidas_parcial2" / "04_splits" / "splits_churn.db"
OUT = ROOT / "salidas_parcial2" / "05_fase3" / "churn"
OUT.mkdir(parents=True, exist_ok=True)

LOGISTIC_MAX_ITER = 250
XGB_N_ESTIMATORS = 1000
XGB_LEARNING_RATE = 0.05

NUMERIC_NAMES = [
    "edad",
    "suscripcion_prime",
    "log_sesiones_count",
    "duracion_promedio_sesion",
    "paginas_promedio",
    "tasa_rebote",
    "prop_android",
    "prop_ios",
    "prop_windows",
    "prop_macos",
    "log_ordenes_count",
    "log_gasto_total",
    "log_ticket_promedio",
    "dias_envio_promedio",
    "tasa_devoluciones",
    "calificacion_promedio",
    "sin_sesiones",
    "sin_ordenes",
]

BEHAVIOR_START_INDEX = 2

CHANNEL_COL = "canal_adquisicion"


def open_db():
    if not DB.exists():
        raise FileNotFoundError(
            f"Falta {DB}. Ejecuta 03_etl_churn_v2.py"
        )
    if not SPLIT_DB.exists():
        raise FileNotFoundError(
            f"Falta {SPLIT_DB}. Ejecuta 06_preparacion_splits_v2.py"
        )

    c = sqlite3.connect(DB)
    c.execute("ATTACH DATABASE ? AS splitdb", (str(SPLIT_DB),))
    c.execute("PRAGMA temp_store=FILE")
    return c


def fit_channel_values(c):
    rows = c.execute("""
      SELECT DISTINCT COALESCE(d.canal_adquisicion,'__missing__')
      FROM dataset_churn_base d
      JOIN splitdb.churn_split s USING(user_id)
      WHERE s.split='train'
      ORDER BY 1
    """).fetchall()

    vals = [str(r[0]) for r in rows]
    if "__missing__" not in vals:
        vals.append("__missing__")
    return vals


def load_split(c, split_name, channel_values):
    total = c.execute("""
      SELECT COUNT(*)
      FROM dataset_churn_base d
      JOIN splitdb.churn_split s USING(user_id)
      WHERE s.split=?
    """, (split_name,)).fetchone()[0]

    feature_names = list(NUMERIC_NAMES) + [
        f"canal={v}" for v in channel_values
    ]

    X = np.empty((total, len(feature_names)), dtype=np.float32)
    y = np.empty(total, dtype=np.int8)
    channels = np.empty(total, dtype=object)

    channel_map = {v:i for i,v in enumerate(channel_values)}

    sql = """
      SELECT
        d.edad,
        d.suscripcion_prime,
        d.sesiones_count,
        d.duracion_promedio_sesion,
        d.paginas_promedio,
        d.tasa_rebote,
        d.prop_android,
        d.prop_ios,
        d.prop_windows,
        d.prop_macos,
        d.ordenes_count,
        d.gasto_total,
        d.ticket_promedio,
        d.dias_envio_promedio,
        d.tasa_devoluciones,
        d.calificacion_promedio,
        d.sin_sesiones,
        d.sin_ordenes,
        d.canal_adquisicion,
        d.riesgo_abandono
      FROM dataset_churn_base d
      JOIN splitdb.churn_split s USING(user_id)
      WHERE s.split=?
      ORDER BY d.user_id
    """

    cur = c.execute(sql, (split_name,))
    pos = 0

    while True:
        batch = cur.fetchmany(50000)
        if not batch:
            break

        for row in batch:
            vals = list(row[:18])
            channel = "__missing__" if row[18] is None else str(row[18])
            label = int(row[19])

            # Transformaciones de variables sesgadas.
            for idx in (2, 10, 11, 12):
                if vals[idx] is not None:
                    vals[idx] = math.log1p(max(0.0, float(vals[idx])))

            X[pos,:18] = [
                np.nan if v is None else float(v)
                for v in vals
            ]

            X[pos,18:] = 0.0
            ch_idx = channel_map.get(
                channel,
                channel_map.get("__missing__")
            )
            X[pos,18+ch_idx] = 1.0

            y[pos] = label
            channels[pos] = channel
            pos += 1

        print(f"{split_name}: {pos:,}/{total:,}")

    return X, y, channels, feature_names


def train_xgb_multi(Xtr,ytr,Xv,yv,feature_names,tag):
    try:
        import xgboost as xgb
    except Exception as e:
        raise RuntimeError(
            "No se pudo importar xgboost. Instala con: pip install xgboost"
        ) from e

    counts = np.bincount(ytr, minlength=3).astype(float)
    class_w = len(ytr) / (3 * np.maximum(counts,1))
    weights = class_w[ytr]

    dtr=xgb.DMatrix(
        Xtr,label=ytr,weight=weights,feature_names=feature_names
    )
    dv=xgb.DMatrix(Xv,label=yv,feature_names=feature_names)

    params={
        "objective":"multi:softprob",
        "num_class":3,
        "eval_metric":"mlogloss",
        "eta":XGB_LEARNING_RATE,
        "max_depth":6,
        "min_child_weight":5,
        "subsample":0.85,
        "colsample_bytree":0.85,
        "tree_method":"hist",
        "max_bin":128,
        "seed":42,
        "nthread":-1,
    }

    hist={}

    booster=xgb.train(
        params,
        dtr,
        num_boost_round=XGB_N_ESTIMATORS,
        evals=[(dtr,"train"),(dv,"valid")],
        early_stopping_rounds=50,
        evals_result=hist,
        verbose_eval=50,
    )

    booster.save_model(str(OUT/f"xgboost_{tag}.json"))
    return booster,hist


def xgb_predict(booster,X,names):
    import xgboost as xgb
    return booster.predict(xgb.DMatrix(X,feature_names=names))


def evaluate(name, probs, y_true, output_prefix):
    pred=np.argmax(probs,axis=1)
    m=classification_metrics(y_true,pred,3)

    plot_confusion_matrix(
        m["cm"],
        ["Clase 0","Clase 1","Clase 2"],
        f"Matriz de confusión - {name}",
        OUT/f"{output_prefix}.png",
    )

    return pred,m


def plot_macro_f1(rows):
    labels=[r[0] for r in rows]
    values=[r[1] for r in rows]

    plt.figure(figsize=(10,5))
    bars=plt.bar(labels,values)
    plt.ylabel("Macro F1")
    plt.title("Impacto de PCA-5 sobre Macro F1")
    plt.ylim(0,1)

    for b,v in zip(bars,values):
        plt.text(
            b.get_x()+b.get_width()/2,
            v,
            f"{v:.4f}",
            ha="center",
            va="bottom",
        )

    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(OUT/"C10_macro_f1_completo_vs_pca5.png",dpi=170,bbox_inches="tight")
    plt.close()


def plot_pca_variance(ratio):
    cumulative=np.cumsum(ratio)

    plt.figure(figsize=(9,5))
    x=np.arange(1,len(ratio)+1)
    plt.plot(x,cumulative*100,marker="o")
    plt.axvline(5,linestyle="--",label="5 componentes")
    plt.axhline(cumulative[4]*100,linestyle=":",label=f"PCA-5 = {cumulative[4]*100:.2f}%")
    plt.xlabel("Número de componentes")
    plt.ylabel("Varianza acumulada (%)")
    plt.title("Varianza explicada acumulada - PCA Churn")
    plt.legend()
    plt.grid(alpha=.25)
    plt.tight_layout()
    plt.savefig(OUT/"C09_varianza_explicada_pca.png",dpi=170,bbox_inches="tight")
    plt.close()


def plot_pca_scatter(Z,y,pred=None):
    plt.figure(figsize=(8,6))

    target=y if pred is None else pred
    title=(
        "PCA 2D - clases reales en TEST"
        if pred is None
        else "PCA 2D - clases predichas por mejor modelo"
    )
    filename=(
        "C11_pca_test_clase_real.png"
        if pred is None
        else "C12_pca_test_clase_predicha.png"
    )

    for cls in (0,1,2):
        m=target==cls
        plt.scatter(
            Z[m,0],Z[m,1],
            s=12,alpha=.3,label=f"Clase {cls}"
        )

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT/filename,dpi=170,bbox_inches="tight")
    plt.close()


def variable_discrimination(Xraw,y):
    # Índices de las cuatro variables pedidas.
    defs=[
        ("tasa_rebote",5,1),
        ("duracion_promedio_sesion",3,-1),
        ("dias_envio_promedio",13,1),
        ("tasa_devoluciones",14,1),
    ]

    rows=[]

    for name,idx,direction in defs:
        score=Xraw[:,idx].astype(float) * direction

        # Clase 0 vs Clase 1: ¿detecta transición temprana?
        m01=np.isin(y,[0,1])
        y01=(y[m01]==1).astype(np.int8)
        auc01=binary_auc_rank(y01,score[m01])

        # Clase 1 vs Clase 2: ¿distingue el siguiente escalamiento?
        m12=np.isin(y,[1,2])
        y12=(y[m12]==2).astype(np.int8)
        auc12=binary_auc_rank(y12,score[m12])

        avg=float(np.nanmean([auc01,auc12]))

        rows.append((name,auc01,auc12,avg))

    rows.sort(key=lambda r:r[3],reverse=True)

    with open(OUT/"discriminacion_variables_riesgo_medio.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow([
            "variable",
            "auc_clase0_vs1",
            "auc_clase1_vs2",
            "auc_promedio_transicion",
        ])
        w.writerows(rows)

    plt.figure(figsize=(9,5))
    bars=plt.bar([r[0] for r in rows],[r[3] for r in rows])
    plt.ylabel("AUC promedio de transición")
    plt.title("Variables que mejor separan la transición de riesgo")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(OUT/"C13_discriminacion_variables.png",dpi=170,bbox_inches="tight")
    plt.close()

    return rows


def false_negatives_by_channel(y_true,pred,channels,model_name):
    rows=[]

    for channel in sorted(set(channels.tolist())):
        mask=(channels==channel) & (y_true==2)
        total=int(mask.sum())

        if total==0:
            continue

        fn=int(np.sum(mask & (pred!=2)))
        rate=fn/total

        rows.append((model_name,channel,total,fn,rate))

    return rows


def plot_fn_channels(rows,best_model):
    rr=[r for r in rows if r[0]==best_model]
    rr.sort(key=lambda x:x[4],reverse=True)

    plt.figure(figsize=(9,5))
    bars=plt.bar([r[1] for r in rr],[r[4]*100 for r in rr])
    plt.ylabel("Falsos negativos Clase 2 (%)")
    plt.title(f"Falsos negativos por canal - {best_model}")
    plt.xticks(rotation=20)

    for b,r in zip(bars,rr):
        plt.text(
            b.get_x()+b.get_width()/2,
            r[4]*100,
            f"{r[4]*100:.2f}%",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plt.savefig(OUT/"C14_falsos_negativos_por_canal.png",dpi=170,bbox_inches="tight")
    plt.close()


def plot_xgb_importance(booster):
    scores=booster.get_score(importance_type="gain")
    rows=sorted(scores.items(),key=lambda x:x[1],reverse=True)[:15]

    with open(OUT/"xgboost_importancia_churn.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow(["variable","gain"])
        w.writerows(rows)

    if rows:
        rows=rows[::-1]
        plt.figure(figsize=(10,7))
        plt.barh([r[0] for r in rows],[r[1] for r in rows])
        plt.xlabel("Gain")
        plt.title("Variables más importantes - XGBoost Churn")
        plt.tight_layout()
        plt.savefig(OUT/"C15_importancia_xgboost.png",dpi=170,bbox_inches="tight")
        plt.close()


def main():
    c=open_db()
    channels_fit=fit_channel_values(c)

    print("\nCargando TRAIN...")
    Xtr_raw,ytr,chtr,names=load_split(c,"train",channels_fit)
    print("\nCargando VALID...")
    Xv_raw,yv,chv,_=load_split(c,"valid",channels_fit)
    print("\nCargando TEST...")
    Xt_raw,yt,cht,_=load_split(c,"test",channels_fit)

    # Guardamos copia de TEST crudo para análisis de las 4 variables.
    Xt_for_analysis=Xt_raw.copy()

    med,mu,sd=fit_imputer_scaler(Xtr_raw)
    Xtr=transform_imputer_scaler(Xtr_raw,med,mu,sd)
    Xv=transform_imputer_scaler(Xv_raw,med,mu,sd)
    Xt=transform_imputer_scaler(Xt_raw,med,mu,sd)

    del Xtr_raw,Xv_raw,Xt_raw

    np.savez(
        OUT/"preprocesamiento_churn.npz",
        mediana=med,media=mu,desviacion=sd,
        feature_names=np.array(names,dtype=object),
    )

    # ========================================================
    # MODELOS COMPLETOS
    # ========================================================
    print("\n=== LOGÍSTICA COMPLETA ===")
    log_full=train_logistic_multiclass(
        Xtr,ytr,
        n_classes=3,
        max_iter=LOGISTIC_MAX_ITER,
        lr=0.04,
        batch_size=65536,
        seed=42,
    )

    p_log=predict_logistic_multiclass(log_full,Xt)
    pred_log,m_log=evaluate(
        "Regresión Logística",
        p_log,yt,
        "C16_matriz_logistica",
    )

    print("\n=== XGBOOST COMPLETO ===")
    xgb_full,xgb_hist=train_xgb_multi(
        Xtr,ytr,Xv,yv,names,"churn_completo"
    )
    p_xgb=xgb_predict(xgb_full,Xt,names)
    pred_xgb,m_xgb=evaluate(
        "XGBoost",
        p_xgb,yt,
        "C17_matriz_xgboost",
    )

    print("\n=== RED NEURONAL ===")
    nn,nn_hist=train_mlp_multiclass(
        Xtr,ytr,Xv,yv,
        n_classes=3,
        hidden1=48,
        hidden2=24,
        lr=0.001,
        batch_size=16384,
        min_epochs=50,
        max_epochs=150,
        patience=12,
        seed=42,
    )

    np.savez(OUT/"red_neuronal_churn.npz",**nn)

    plot_losses(
        nn_hist,
        "Red Neuronal Churn - Train vs Validation loss",
        OUT/"C18_loss_red_neuronal.png",
    )

    p_nn=nn_predict_multiclass(nn,Xt)
    pred_nn,m_nn=evaluate(
        "Red Neuronal",
        p_nn,yt,
        "C19_matriz_red_neuronal",
    )

    # ========================================================
    # PCA SOLO CON VARIABLES DE COMPORTAMIENTO
    # ========================================================
    behavior_idx=np.arange(BEHAVIOR_START_INDEX,len(NUMERIC_NAMES))

    Btr=Xtr[:,behavior_idx]
    Bv=Xv[:,behavior_idx]
    Bt=Xt[:,behavior_idx]

    components,vals,ratio=fit_pca(Btr)

    Ztr=transform_pca(Btr,components,5).astype(np.float32)
    Zv=transform_pca(Bv,components,5).astype(np.float32)
    Zt=transform_pca(Bt,components,5).astype(np.float32)

    plot_pca_variance(ratio)

    pca5_var=float(np.sum(ratio[:5]))

    print("\n=== LOGÍSTICA PCA-5 ===")
    log_pca=train_logistic_multiclass(
        Ztr,ytr,
        n_classes=3,
        max_iter=LOGISTIC_MAX_ITER,
        lr=0.04,
        batch_size=65536,
        seed=42,
    )
    pp_log=predict_logistic_multiclass(log_pca,Zt)
    pred_log_pca=np.argmax(pp_log,axis=1)
    m_log_pca=classification_metrics(yt,pred_log_pca,3)

    print("\n=== XGBOOST PCA-5 ===")
    pca_names=[f"PC{i}" for i in range(1,6)]
    xgb_pca,_=train_xgb_multi(
        Ztr,ytr,Zv,yv,pca_names,"churn_pca5"
    )
    pp_xgb=xgb_predict(xgb_pca,Zt,pca_names)
    pred_xgb_pca=np.argmax(pp_xgb,axis=1)
    m_xgb_pca=classification_metrics(yt,pred_xgb_pca,3)

    f1_rows=[
        ("Logística completa",m_log["macro_f1"]),
        ("Logística PCA-5",m_log_pca["macro_f1"]),
        ("XGBoost completo",m_xgb["macro_f1"]),
        ("XGBoost PCA-5",m_xgb_pca["macro_f1"]),
    ]
    plot_macro_f1(f1_rows)

    # PCA 2D en TEST para continuidad con prácticas anteriores.
    Zt2=transform_pca(Bt,components,2)
    full_models={
        "Regresión Logística":(pred_log,m_log),
        "XGBoost":(pred_xgb,m_xgb),
        "Red Neuronal":(pred_nn,m_nn),
    }
    best_model=max(full_models,key=lambda k:full_models[k][1]["macro_f1"])
    best_pred=full_models[best_model][0]

    plot_pca_scatter(Zt2,yt)
    plot_pca_scatter(Zt2,yt,best_pred)

    # ========================================================
    # PREGUNTA 1: VARIABLES DE TRANSICIÓN
    # ========================================================
    discrim=variable_discrimination(Xt_for_analysis,yt)

    # ========================================================
    # PREGUNTA 3: FALSOS NEGATIVOS POR CANAL
    # ========================================================
    all_fn=[]
    for name,(pred,met) in full_models.items():
        all_fn += false_negatives_by_channel(
            yt,pred,cht,name
        )

    with open(OUT/"falsos_negativos_por_canal.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow([
            "modelo","canal","clase2_real",
            "falsos_negativos","fn_rate"
        ])
        w.writerows(all_fn)

    plot_fn_channels(all_fn,best_model)

    best_fn=[r for r in all_fn if r[0]==best_model]
    worst_channel=max(best_fn,key=lambda r:r[4]) if best_fn else None

    plot_xgb_importance(xgb_full)

    # ========================================================
    # RESUMEN
    # ========================================================
    metrics_rows=[
        ["Regresión Logística",m_log["accuracy"],m_log["macro_f1"]],
        ["XGBoost",m_xgb["accuracy"],m_xgb["macro_f1"]],
        ["Red Neuronal",m_nn["accuracy"],m_nn["macro_f1"]],
        ["Logística PCA-5",m_log_pca["accuracy"],m_log_pca["macro_f1"]],
        ["XGBoost PCA-5",m_xgb_pca["accuracy"],m_xgb_pca["macro_f1"]],
    ]

    with open(OUT/"metricas_churn.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow(["modelo","accuracy_test","macro_f1_test"])
        w.writerows(metrics_rows)

    summary={
        "pca5_varianza_explicada":pca5_var,
        "macro_f1":{
            row[0]:row[2] for row in metrics_rows
        },
        "degradacion":{
            "logistica":m_log["macro_f1"]-m_log_pca["macro_f1"],
            "xgboost":m_xgb["macro_f1"]-m_xgb_pca["macro_f1"],
        },
        "mejor_modelo_completo":best_model,
        "variable_mejor_transicion":{
            "variable":discrim[0][0],
            "auc_0_vs_1":discrim[0][1],
            "auc_1_vs_2":discrim[0][2],
            "auc_promedio":discrim[0][3],
        },
        "canal_mayor_fn_clase2":None if worst_channel is None else {
            "canal":worst_channel[1],
            "fn_rate":worst_channel[4],
            "modelo":best_model,
        },
        "red_neuronal":{
            "epocas_entrenadas":len(nn_hist["train_loss"]),
            "mejor_epoca":nn_hist["best_epoch"],
            "inicio_sobreajuste":nn_hist["overfit_epoch"],
        },
        "xgboost":{
            "max_arboles":XGB_N_ESTIMATORS,
            "learning_rate":XGB_LEARNING_RATE,
            "best_iteration":int(getattr(xgb_full,"best_iteration",-1)),
        },
    }

    with open(OUT/"respuesta_preguntas_churn.json","w",encoding="utf-8") as f:
        json.dump(summary,f,ensure_ascii=False,indent=2)

    print("\n========================================")
    print("RESULTADOS CHURN")
    print("========================================")
    print(f"PCA-5 explica {pca5_var*100:.2f}% de la varianza.")
    print("Mejor variable de transición:",discrim[0][0])
    print("Mejor modelo completo:",best_model)
    if worst_channel:
        print(
            "Canal con mayor FN Clase 2:",
            worst_channel[1],
            f"({worst_channel[4]*100:.2f}%)",
        )
    print("Salida:",OUT)

    c.close()


if __name__=="__main__":
    main()
