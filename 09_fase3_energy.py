# -*- coding: utf-8 -*-
"""
09_fase3_energy.py

Fase 3 - Estabilidad de red eléctrica

IMPORTANTE:
La base NO contiene Clase 0/1/2 explícita.
Por eso se construye una etiqueta operativa usando SOLO TRAIN:

Clase 0 (Nominal)  : consumo_kwh <= percentil 50 de TRAIN
Clase 1 (Elevada)  : p50 < consumo_kwh <= percentil 90 de TRAIN
Clase 2 (Crítica)  : consumo_kwh > percentil 90 de TRAIN

Después, consumo_kwh NO se utiliza como predictor.

Si posteriormente el profesor entrega umbrales oficiales,
solo debe sustituirse esta regla.

Modelos:
- Regresión Logística multiclase manual (250 iteraciones)
- XGBoost nativo (máximo 1000 árboles, learning_rate=0.05)
- Red Neuronal manual con Backpropagation

Responde:
1) Recall y Precision de Clase 2 con T >30°C en zonas industriales
2) Loadings PCA de voltaje, corriente, factor de potencia y temperatura
3) Vulnerabilidad de infraestructura <2005 vs moderna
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
    plot_confusion_matrix,
    plot_losses,
)

ROOT = Path(__file__).resolve().parent
DB = ROOT / "salidas_parcial2" / "02_etl" / "smart_grid_energy_limpia.db"
OUT = ROOT / "salidas_parcial2" / "05_fase3" / "energia"
OUT.mkdir(parents=True, exist_ok=True)

LOGISTIC_MAX_ITER = 250
XGB_N_ESTIMATORS = 1000
XGB_LEARNING_RATE = 0.05

NUMERIC_NAMES = [
    "voltaje_v",
    "corriente_a",
    "factor_potencia",
    "temperatura_c",
    "humedad_pct",
    "velocidad_viento",
    "capacidad_mw",
    "anio_instalacion",
    "infraestructura_antigua",
    "hora_sin",
    "hora_cos",
]

ZONE_COL = "zona"


def open_db():
    if not DB.exists():
        raise FileNotFoundError(
            f"Falta {DB}. Ejecuta 04_etl_energy_v2.py"
        )
    c=sqlite3.connect(DB)
    c.execute("PRAGMA query_only=ON")
    c.execute("PRAGMA temp_store=FILE")
    return c


def split_bounds(c):
    mn,mx=c.execute(
        "SELECT MIN(hora_idx),MAX(hora_idx) FROM dataset_energy_base"
    ).fetchone()
    total=mx-mn+1
    train_end=mn+int(total*.70)-1
    valid_end=mn+int(total*.85)-1
    return mn,train_end,valid_end,mx


def where_for_split(split,bounds):
    mn,train_end,valid_end,mx=bounds

    if split=="train":
        return f"hora_idx <= {train_end}"
    if split=="valid":
        return f"hora_idx > {train_end} AND hora_idx <= {valid_end}"
    if split=="test":
        return f"hora_idx > {valid_end}"

    raise ValueError(split)


def fit_consumption_thresholds(c,bounds):
    where=where_for_split("train",bounds)

    total=c.execute(f"""
      SELECT COUNT(*)
      FROM dataset_energy_base
      WHERE {where}
        AND consumo_kwh IS NOT NULL
    """).fetchone()[0]

    values=np.empty(total,dtype=np.float32)

    cur=c.execute(f"""
      SELECT consumo_kwh
      FROM dataset_energy_base
      WHERE {where}
        AND consumo_kwh IS NOT NULL
      ORDER BY lectura_id
    """)

    pos=0
    while True:
        batch=cur.fetchmany(100000)
        if not batch:
            break
        n=len(batch)
        values[pos:pos+n]=[float(r[0]) for r in batch]
        pos+=n

    q50=float(np.quantile(values,.50))
    q90=float(np.quantile(values,.90))

    del values
    return q50,q90


def fit_zone_values(c,bounds):
    where=where_for_split("train",bounds)
    rows=c.execute(f"""
      SELECT DISTINCT COALESCE(zona,'__missing__')
      FROM dataset_energy_base
      WHERE {where}
      ORDER BY 1
    """).fetchall()

    vals=[str(r[0]) for r in rows]
    if "__missing__" not in vals:
        vals.append("__missing__")
    return vals


def assign_class(consumption,q50,q90):
    if consumption <= q50:
        return 0
    if consumption <= q90:
        return 1
    return 2


def load_split(c,split,bounds,zones,q50,q90):
    where=where_for_split(split,bounds)

    total=c.execute(f"""
      SELECT COUNT(*)
      FROM dataset_energy_base
      WHERE {where}
        AND consumo_kwh IS NOT NULL
    """).fetchone()[0]

    names=list(NUMERIC_NAMES)+[
        f"zona={z}" for z in zones
    ]

    X=np.empty((total,len(names)),dtype=np.float32)
    y=np.empty(total,dtype=np.int8)

    raw_temp=np.empty(total,dtype=np.float32)
    raw_zone=np.empty(total,dtype=object)
    old=np.empty(total,dtype=np.int8)

    zone_map={z:i for i,z in enumerate(zones)}

    cur=c.execute(f"""
      SELECT
        voltaje_v,
        corriente_a,
        factor_potencia,
        temperatura_c,
        humedad_pct,
        velocidad_viento,
        capacidad_mw,
        anio_instalacion,
        infraestructura_antigua,
        hora_idx,
        zona,
        consumo_kwh
      FROM dataset_energy_base
      WHERE {where}
        AND consumo_kwh IS NOT NULL
      ORDER BY lectura_id
    """)

    pos=0

    while True:
        batch=cur.fetchmany(50000)
        if not batch:
            break

        for row in batch:
            (
              voltage,current,pf,temp,humidity,wind,
              capacity,year,is_old,hour_idx,zone,cons
            )=row

            hour=float(hour_idx)%24.0

            vals=[
                np.nan if voltage is None else float(voltage),
                np.nan if current is None else float(current),
                np.nan if pf is None else float(pf),
                np.nan if temp is None else float(temp),
                np.nan if humidity is None else float(humidity),
                np.nan if wind is None else float(wind),
                np.nan if capacity is None else float(capacity),
                np.nan if year is None else float(year),
                np.nan if is_old is None else float(is_old),
                math.sin(2*math.pi*hour/24.0),
                math.cos(2*math.pi*hour/24.0),
            ]

            X[pos,:len(NUMERIC_NAMES)]=vals
            X[pos,len(NUMERIC_NAMES):]=0.0

            z="__missing__" if zone is None else str(zone)
            zi=zone_map.get(z,zone_map.get("__missing__"))
            X[pos,len(NUMERIC_NAMES)+zi]=1.0

            y[pos]=assign_class(float(cons),q50,q90)
            raw_temp[pos]=np.nan if temp is None else float(temp)
            raw_zone[pos]=z
            old[pos]=0 if is_old is None else int(is_old)

            pos+=1

        print(f"{split}: {pos:,}/{total:,}")

    return X,y,raw_temp,raw_zone,old,names


def train_xgb_multi(Xtr,ytr,Xv,yv,names):
    try:
        import xgboost as xgb
    except Exception as e:
        raise RuntimeError(
            "No se pudo importar xgboost. Instala con: pip install xgboost"
        ) from e

    counts=np.bincount(ytr,minlength=3).astype(float)
    cw=len(ytr)/(3*np.maximum(counts,1))

    dtr=xgb.DMatrix(
        Xtr,
        label=ytr,
        weight=cw[ytr],
        feature_names=names,
    )
    dv=xgb.DMatrix(
        Xv,
        label=yv,
        feature_names=names,
    )

    params={
        "objective":"multi:softprob",
        "num_class":3,
        "eval_metric":"mlogloss",
        "eta":XGB_LEARNING_RATE,
        "max_depth":6,
        "min_child_weight":5,
        "subsample":.85,
        "colsample_bytree":.85,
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

    booster.save_model(str(OUT/"xgboost_energy.json"))
    return booster,hist


def xgb_predict(booster,X,names):
    import xgboost as xgb
    return booster.predict(
        xgb.DMatrix(X,feature_names=names)
    )


def evaluate(name,probs,y_true,filename):
    pred=np.argmax(probs,axis=1)
    m=classification_metrics(y_true,pred,3)

    plot_confusion_matrix(
        m["cm"],
        ["Nominal","Elevada","Crítica"],
        f"Matriz de confusión - {name}",
        OUT/filename,
    )
    return pred,m


def class_distribution(y):
    counts=np.bincount(y,minlength=3)

    plt.figure(figsize=(8,5))
    bars=plt.bar(
        ["Clase 0\nNominal","Clase 1\nElevada","Clase 2\nCrítica"],
        counts,
    )
    plt.ylabel("Lecturas TRAIN")
    plt.title("Distribución de clases operativas - TRAIN")

    for b,v in zip(bars,counts):
        plt.text(
            b.get_x()+b.get_width()/2,
            v,
            f"{v:,}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plt.savefig(OUT/"E07_distribucion_clases_operativas.png",dpi=170,bbox_inches="tight")
    plt.close()


def pca_physical(Xtr,Xt,yt):
    # Las primeras cuatro columnas son exactamente:
    # voltaje, corriente, factor_potencia, temperatura.
    Ptr=Xtr[:,:4]
    Pt=Xt[:,:4]

    components,vals,ratio=fit_pca(Ptr)

    Zt=transform_pca(Pt,components,2)

    # Loadings clásicos = eigenvector * sqrt(eigenvalue)
    loadings=components[:,:2]*np.sqrt(vals[:2])[None,:]

    var_names=[
        "voltaje_v",
        "corriente_a",
        "factor_potencia",
        "temperatura_c",
    ]

    with open(OUT/"pca_loadings_fisicos.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow(["variable","PC1_loading","PC2_loading"])
        for name,row in zip(var_names,loadings):
            w.writerow([name,row[0],row[1]])

    # Qué componente separa más clase 0 y 1.
    means={}
    for cls in (0,1,2):
        means[cls]=[
            float(np.mean(Zt[yt==cls,j]))
            for j in range(2)
        ]

    separation=[
        abs(means[1][j]-means[0][j])
        for j in range(2)
    ]
    best_pc=int(np.argmax(separation))
    ordered=sorted(
        zip(var_names,loadings[:,best_pc]),
        key=lambda x:abs(x[1]),
        reverse=True,
    )

    # Gráfica de loadings.
    x=np.arange(len(var_names))
    width=.36

    plt.figure(figsize=(9,5))
    plt.bar(x-width/2,loadings[:,0],width=width,label="PC1")
    plt.bar(x+width/2,loadings[:,1],width=width,label="PC2")
    plt.axhline(0,linewidth=.8)
    plt.xticks(x,var_names,rotation=15)
    plt.ylabel("Loading")
    plt.title("Cargas PCA de variables físicas")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT/"E12_pca_loadings_fisicos.png",dpi=170,bbox_inches="tight")
    plt.close()

    # Scatter de clases reales.
    plt.figure(figsize=(8,6))
    for cls,name in [(0,"Nominal"),(1,"Elevada"),(2,"Crítica")]:
        m=yt==cls
        plt.scatter(
            Zt[m,0],Zt[m,1],
            s=10,alpha=.25,label=name
        )
    plt.xlabel(f"PC1 ({ratio[0]*100:.1f}% var.)")
    plt.ylabel(f"PC2 ({ratio[1]*100:.1f}% var.)")
    plt.title("PCA físico - clases reales en TEST")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT/"E13_pca_fisico_clases.png",dpi=170,bbox_inches="tight")
    plt.close()

    return {
        "varianza_pc1":float(ratio[0]),
        "varianza_pc2":float(ratio[1]),
        "componente_mayor_separacion":best_pc+1,
        "separacion_clase0_1":float(separation[best_pc]),
        "variables_dominantes":[
            {"variable":a,"loading":float(b)}
            for a,b in ordered
        ],
    }


def critical_hot_industrial_metrics(y,pred,temp,zones):
    industrial=np.array([
        ("industrial" in str(z).lower())
        or ("manufactura" in str(z).lower())
        for z in zones
    ])

    mask=industrial & np.isfinite(temp) & (temp>30)

    yt=y[mask]
    yp=pred[mask]

    tp=int(np.sum((yt==2)&(yp==2)))
    fn=int(np.sum((yt==2)&(yp!=2)))
    fp=int(np.sum((yt!=2)&(yp==2)))

    recall=tp/(tp+fn+1e-9)
    precision=tp/(tp+fp+1e-9)

    return {
        "n_subset":int(mask.sum()),
        "critical_real":int(np.sum(yt==2)),
        "tp":tp,
        "fn":fn,
        "fp":fp,
        "recall_clase2":float(recall),
        "precision_clase2":float(precision),
    }


def infrastructure_analysis(y,pred,old):
    rows=[]

    for value,name in [(1,"Antigua <2005"),(0,"Moderna >=2005")]:
        m=old==value
        n=int(np.sum(m))

        critical=float(np.mean(y[m]==2)) if n else float("nan")
        error=float(np.mean(pred[m]!=y[m])) if n else float("nan")

        rows.append((name,n,critical,error))

    with open(OUT/"infraestructura_vulnerabilidad.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow([
            "infraestructura","n",
            "tasa_critica_real","tasa_error_modelo"
        ])
        w.writerows(rows)

    plt.figure(figsize=(8,5))
    x=np.arange(2)
    width=.36

    plt.bar(
        x-width/2,
        [r[2]*100 for r in rows],
        width=width,
        label="Eventos críticos (%)",
    )
    plt.bar(
        x+width/2,
        [r[3]*100 for r in rows],
        width=width,
        label="Error clasificación (%)",
    )

    plt.xticks(x,[r[0] for r in rows])
    plt.ylabel("Porcentaje")
    plt.title("Vulnerabilidad por infraestructura")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT/"E14_vulnerabilidad_infraestructura.png",dpi=170,bbox_inches="tight")
    plt.close()

    return rows


def xgb_importance(booster):
    scores=booster.get_score(importance_type="gain")
    rows=sorted(scores.items(),key=lambda x:x[1],reverse=True)[:15]

    with open(OUT/"xgboost_importancia_energy.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow(["variable","gain"])
        w.writerows(rows)

    if rows:
        rr=rows[::-1]
        plt.figure(figsize=(10,7))
        plt.barh([r[0] for r in rr],[r[1] for r in rr])
        plt.xlabel("Gain")
        plt.title("Variables más importantes - XGBoost Energía")
        plt.tight_layout()
        plt.savefig(OUT/"E15_importancia_xgboost.png",dpi=170,bbox_inches="tight")
        plt.close()


def main():
    c=open_db()
    bounds=split_bounds(c)

    print("Límites temporales:",bounds)

    q50,q90=fit_consumption_thresholds(c,bounds)

    print(
        f"Umbrales aprendidos SOLO con TRAIN: "
        f"q50={q50:.4f}, q90={q90:.4f}"
    )

    zones=fit_zone_values(c,bounds)

    print("\nCargando TRAIN...")
    Xtr_raw,ytr,temp_tr,zone_tr,old_tr,names=load_split(
        c,"train",bounds,zones,q50,q90
    )
    print("\nCargando VALID...")
    Xv_raw,yv,temp_v,zone_v,old_v,_=load_split(
        c,"valid",bounds,zones,q50,q90
    )
    print("\nCargando TEST...")
    Xt_raw,yt,temp_t,zone_t,old_t,_=load_split(
        c,"test",bounds,zones,q50,q90
    )

    class_distribution(ytr)

    med,mu,sd=fit_imputer_scaler(Xtr_raw)
    Xtr=transform_imputer_scaler(Xtr_raw,med,mu,sd)
    Xv=transform_imputer_scaler(Xv_raw,med,mu,sd)
    Xt=transform_imputer_scaler(Xt_raw,med,mu,sd)

    del Xtr_raw,Xv_raw,Xt_raw

    np.savez(
        OUT/"preprocesamiento_energy.npz",
        mediana=med,
        media=mu,
        desviacion=sd,
        feature_names=np.array(names,dtype=object),
        q50=q50,
        q90=q90,
    )

    # ========================================================
    # REGRESIÓN LOGÍSTICA
    # ========================================================
    print("\n=== REGRESIÓN LOGÍSTICA ===")
    log=train_logistic_multiclass(
        Xtr,ytr,
        n_classes=3,
        max_iter=LOGISTIC_MAX_ITER,
        lr=.04,
        batch_size=65536,
        seed=42,
    )

    p_log=predict_logistic_multiclass(log,Xt)
    pred_log=np.argmax(p_log,axis=1)
    m_log=classification_metrics(yt,pred_log,3)

    plot_confusion_matrix(
        m_log["cm"],
        ["Nominal","Elevada","Crítica"],
        "Matriz de confusión - Regresión Logística",
        OUT/"E08_matriz_logistica.png",
    )

    # ========================================================
    # XGBOOST
    # ========================================================
    print("\n=== XGBOOST ===")
    booster,xgb_hist=train_xgb_multi(
        Xtr,ytr,Xv,yv,names
    )
    p_xgb=xgb_predict(booster,Xt,names)
    pred_xgb=np.argmax(p_xgb,axis=1)
    m_xgb=classification_metrics(yt,pred_xgb,3)

    plot_confusion_matrix(
        m_xgb["cm"],
        ["Nominal","Elevada","Crítica"],
        "Matriz de confusión - XGBoost",
        OUT/"E09_matriz_xgboost.png",
    )

    # ========================================================
    # RED NEURONAL
    # ========================================================
    print("\n=== RED NEURONAL ===")
    nn,nn_hist=train_mlp_multiclass(
        Xtr,ytr,Xv,yv,
        n_classes=3,
        hidden1=48,
        hidden2=24,
        lr=.001,
        batch_size=16384,
        min_epochs=50,
        max_epochs=150,
        patience=12,
        seed=42,
    )

    np.savez(OUT/"red_neuronal_energy.npz",**nn)

    plot_losses(
        nn_hist,
        "Red Neuronal Energía - Train vs Validation loss",
        OUT/"E10_loss_red_neuronal.png",
    )

    p_nn=nn_predict_multiclass(nn,Xt)
    pred_nn=np.argmax(p_nn,axis=1)
    m_nn=classification_metrics(yt,pred_nn,3)

    plot_confusion_matrix(
        m_nn["cm"],
        ["Nominal","Elevada","Crítica"],
        "Matriz de confusión - Red Neuronal",
        OUT/"E11_matriz_red_neuronal.png",
    )

    # ========================================================
    # PREGUNTA 1
    # ========================================================
    critical_subset=critical_hot_industrial_metrics(
        yt,pred_nn,temp_t,zone_t
    )

    # ========================================================
    # PREGUNTA 2
    # ========================================================
    pca_result=pca_physical(Xtr,Xt,yt)

    # ========================================================
    # PREGUNTA 3
    # ========================================================
    models={
        "Regresión Logística":(pred_log,m_log),
        "XGBoost":(pred_xgb,m_xgb),
        "Red Neuronal":(pred_nn,m_nn),
    }

    best_model=max(
        models,
        key=lambda k:models[k][1]["macro_f1"]
    )
    best_pred=models[best_model][0]

    infra_rows=infrastructure_analysis(
        yt,best_pred,old_t
    )

    xgb_importance(booster)

    metrics_rows=[
        ["Regresión Logística",m_log["accuracy"],m_log["macro_f1"],m_log["recall_per_class"][2],m_log["precision_per_class"][2]],
        ["XGBoost",m_xgb["accuracy"],m_xgb["macro_f1"],m_xgb["recall_per_class"][2],m_xgb["precision_per_class"][2]],
        ["Red Neuronal",m_nn["accuracy"],m_nn["macro_f1"],m_nn["recall_per_class"][2],m_nn["precision_per_class"][2]],
    ]

    with open(OUT/"metricas_energy.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow([
            "modelo","accuracy_test","macro_f1_test",
            "recall_clase2_test","precision_clase2_test"
        ])
        w.writerows(metrics_rows)

    summary={
        "definicion_clases":{
            "origen":"consumo_kwh",
            "calculado_solo_train":True,
            "clase0":f"consumo <= {q50:.6f}",
            "clase1":f"{q50:.6f} < consumo <= {q90:.6f}",
            "clase2":f"consumo > {q90:.6f}",
            "consumo_excluido_de_predictores":True,
        },
        "pregunta_1_red_neuronal_temp_mayor_30_industrial":critical_subset,
        "pregunta_2_pca_fisico":pca_result,
        "pregunta_3_infraestructura":{
            "modelo_usado":best_model,
            "filas": [
                {
                    "infraestructura":r[0],
                    "n":r[1],
                    "tasa_critica_real":r[2],
                    "tasa_error_clasificacion":r[3],
                }
                for r in infra_rows
            ],
        },
        "metricas":{
            row[0]:{
                "accuracy":row[1],
                "macro_f1":row[2],
                "recall_clase2":row[3],
                "precision_clase2":row[4],
            }
            for row in metrics_rows
        },
        "red_neuronal":{
            "epocas_entrenadas":len(nn_hist["train_loss"]),
            "mejor_epoca":nn_hist["best_epoch"],
            "inicio_sobreajuste":nn_hist["overfit_epoch"],
        },
        "xgboost":{
            "max_arboles":XGB_N_ESTIMATORS,
            "learning_rate":XGB_LEARNING_RATE,
            "best_iteration":int(getattr(booster,"best_iteration",-1)),
        },
    }

    with open(OUT/"respuesta_preguntas_energy.json","w",encoding="utf-8") as f:
        json.dump(summary,f,ensure_ascii=False,indent=2)

    print("\n========================================")
    print("RESULTADOS ENERGÍA")
    print("========================================")
    print("Clase 0 hasta:",q50)
    print("Clase 1 hasta:",q90)
    print("Clase 2 arriba de:",q90)
    print("\nRN en T>30°C + zona industrial:")
    print(critical_subset)
    print("\nComponente PCA de mayor separación:",pca_result["componente_mayor_separacion"])
    print("Variables dominantes:",pca_result["variables_dominantes"])
    print("\nMejor modelo global:",best_model)
    print("Salida:",OUT)

    c.close()


if __name__=="__main__":
    main()
