"""
model.py
--------
Pipeline completo de Machine Learning para predição de readmissão hospitalar em 30 dias.

Etapas:
  1. Carregamento e validação dos dados
  2. Feature engineering
  3. Pré-processamento (encoding + scaling)
  4. Baseline: Regressão Logística
  5. Modelo principal: Random Forest
  6. Avaliação completa (AUC, classification report, matriz de confusão)
  7. Importância das features
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
import sys 
sys.stdout.reconfigure(encoding='utf-8')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay
)

warnings.filterwarnings('ignore')

# ─── PATHS ────────────────────────────────────────────────────────────────────

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, '..', 'data', 'pacientes.csv')
OUT_DIR    = os.path.join(BASE_DIR, '..', 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)

# ─── 1. CARREGAMENTO ──────────────────────────────────────────────────────────

def carregar_dados(path=DATA_PATH):
    df = pd.read_csv(path)
    print(f"✓ Dados carregados: {df.shape[0]} registros, {df.shape[1]} colunas")
    print(f"  Taxa de readmissão: {df['readmitido_30d'].mean():.1%}\n")
    return df

# ─── 2. FEATURE ENGINEERING ───────────────────────────────────────────────────

CLINICAS_ALTO_RISCO = {'Oncologia', 'Cardiologia', 'Neurologia', 'Pneumologia'}

def feature_engineering(df):
    df = df.copy()

    # Índice de complexidade clínica (inspirado no LACE Index)
    df['indice_complexidade'] = (
        df['num_comorbidades'] * 2 +
        df['num_visitas_anteriores'] +
        df['dias_internacao'] * 0.5
    )

    # Flag: clínica de alto risco
    df['clinica_alto_risco'] = df['clinica'].isin(CLINICAS_ALTO_RISCO).astype(int)

    # Flag: idoso (>=65)
    df['idoso'] = (df['idade'] >= 65).astype(int)

    # Flag: paciente frequente
    df['paciente_frequente'] = (df['num_visitas_anteriores'] >= 4).astype(int)

    # Flag: internação longa
    df['internacao_longa'] = (df['dias_internacao'] >= 7).astype(int)

    print("✓ Feature engineering concluído.")
    print(f"  Novas features: indice_complexidade, clinica_alto_risco, idoso, paciente_frequente, internacao_longa\n")
    return df

# ─── 3. PRÉ-PROCESSAMENTO ─────────────────────────────────────────────────────

FEATURES_CATEGORICAS = ['sexo', 'clinica', 'tipo', 'convenio']
FEATURES_NUMERICAS   = [
    'idade', 'valor_r$', 'dias_internacao',
    'num_visitas_anteriores', 'num_comorbidades',
    'indice_complexidade', 'clinica_alto_risco',
    'idoso', 'paciente_frequente', 'internacao_longa'
]
TARGET = 'readmitido_30d'

def preprocessar(df):
    df = df.copy()

    # Label encoding nas categóricas
    les = {}
    for col in FEATURES_CATEGORICAS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        les[col] = le

    X = df[FEATURES_NUMERICAS + FEATURES_CATEGORICAS]
    y = df[TARGET]

    print(f"✓ Pré-processamento concluído.")
    print(f"  Features totais: {X.shape[1]}")
    print(f"  Distribuição do target — Não readmitido: {(y==0).sum()} | Readmitido: {(y==1).sum()}\n")
    return X, y, les

# ─── 4. MODELOS ───────────────────────────────────────────────────────────────

def treinar_e_avaliar(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    resultados = {}

    # ── Baseline: Regressão Logística ─────────────────────────────────────────
    print("=" * 55)
    print("BASELINE — Regressão Logística")
    print("=" * 55)

    pipe_lr = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=1000, random_state=42))
    ])
    pipe_lr.fit(X_train, y_train)

    auc_lr_cv = cross_val_score(pipe_lr, X_train, y_train, cv=cv, scoring='roc_auc').mean()
    y_prob_lr  = pipe_lr.predict_proba(X_test)[:, 1]
    auc_lr     = roc_auc_score(y_test, y_prob_lr)

    print(f"  AUC Cross-Val (treino): {auc_lr_cv:.4f}")
    print(f"  AUC Teste:              {auc_lr:.4f}")
    print(classification_report(y_test, pipe_lr.predict(X_test),
                                 target_names=['Não Readmitido', 'Readmitido']))

    resultados['Logistic Regression'] = {'pipe': pipe_lr, 'auc': auc_lr, 'y_prob': y_prob_lr}

    # ── Random Forest ──────────────────────────────────────────────────────────
    print("=" * 55)
    print("MODELO PRINCIPAL — Random Forest")
    print("=" * 55)

    pipe_rf = Pipeline([
        ('scaler', StandardScaler()),
        ('model', RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            class_weight='balanced',   # lida com desbalanceamento
            random_state=42,
            n_jobs=-1
        ))
    ])
    pipe_rf.fit(X_train, y_train)

    auc_rf_cv = cross_val_score(pipe_rf, X_train, y_train, cv=cv, scoring='roc_auc').mean()
    y_prob_rf  = pipe_rf.predict_proba(X_test)[:, 1]
    auc_rf     = roc_auc_score(y_test, y_prob_rf)

    print(f"  AUC Cross-Val (treino): {auc_rf_cv:.4f}")
    print(f"  AUC Teste:              {auc_rf:.4f}")
    print(classification_report(y_test, pipe_rf.predict(X_test),
                                 target_names=['Não Readmitido', 'Readmitido']))

    resultados['Random Forest'] = {'pipe': pipe_rf, 'auc': auc_rf, 'y_prob': y_prob_rf}

    return resultados, X_train, X_test, y_train, y_test

# ─── 5. VISUALIZAÇÕES ─────────────────────────────────────────────────────────

def gerar_graficos(resultados, X_test, y_test, X):
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle('Predição de Readmissão Hospitalar em 30 Dias', fontsize=16, fontweight='bold', y=1.01)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    cores = {'Logistic Regression': '#3B82F6', 'Random Forest': '#10B981'}

    # ── Plot 1: Curvas ROC ─────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    for nome, res in resultados.items():
        fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
        ax1.plot(fpr, tpr, label=f"{nome} (AUC={res['auc']:.3f})", color=cores[nome], lw=2)
    ax1.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    ax1.set_xlabel('Falso Positivo'); ax1.set_ylabel('Verdadeiro Positivo')
    ax1.set_title('Curvas ROC'); ax1.legend(fontsize=9); ax1.grid(alpha=0.3)

    # ── Plot 2: Matriz de Confusão — Random Forest ─────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    rf_pipe = resultados['Random Forest']['pipe']
    cm = confusion_matrix(y_test, rf_pipe.predict(X_test))
    disp = ConfusionMatrixDisplay(cm, display_labels=['Não Readmitido', 'Readmitido'])
    disp.plot(ax=ax2, colorbar=False, cmap='Blues')
    ax2.set_title('Matriz de Confusão\n(Random Forest)')

    # ── Plot 3: Importância das Features ──────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    rf_model = rf_pipe.named_steps['model']
    feat_imp = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=True).tail(10)
    feat_imp.plot(kind='barh', ax=ax3, color='#10B981', edgecolor='white')
    ax3.set_title('Top 10 Features\n(Random Forest)'); ax3.set_xlabel('Importância')
    ax3.grid(axis='x', alpha=0.3)

    # ── Plot 4: Distribuição de probabilidades ────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    y_prob_rf = resultados['Random Forest']['y_prob']
    ax4.hist(y_prob_rf[y_test == 0], bins=30, alpha=0.6, color='#3B82F6', label='Não Readmitido', density=True)
    ax4.hist(y_prob_rf[y_test == 1], bins=30, alpha=0.6, color='#EF4444', label='Readmitido', density=True)
    ax4.set_xlabel('Probabilidade Predita'); ax4.set_ylabel('Densidade')
    ax4.set_title('Distribuição de Probabilidades'); ax4.legend(fontsize=9); ax4.grid(alpha=0.3)

    # ── Plot 5: AUC Cross-Val comparação ──────────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    nomes = list(resultados.keys())
    aucs  = [res['auc'] for res in resultados.values()]
    bars  = ax5.bar(nomes, aucs, color=[cores[n] for n in nomes], width=0.4, edgecolor='white')
    ax5.set_ylim(0.5, 1.0); ax5.set_ylabel('AUC')
    ax5.set_title('Comparativo AUC — Teste'); ax5.grid(axis='y', alpha=0.3)
    for bar, auc in zip(bars, aucs):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f'{auc:.3f}', ha='center', va='bottom', fontweight='bold')

    # ── Plot 6: Taxa de readmissão por clínica ────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    # Reconstruímos a taxa real do dataset original
    # (usamos os índices do X_test para buscar a clínica via label encoder)
    ax6.text(0.5, 0.5,
             'Visualize nos\nJupyter Notebooks\npara análise\nexploratória completa',
             ha='center', va='center', fontsize=11, color='#6B7280',
             transform=ax6.transAxes)
    ax6.set_title('Análise Exploratória'); ax6.axis('off')

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, 'resultados_modelo.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Gráficos salvos em: {out_path}")
    plt.show()

# ─── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 55)
    print("  PREDIÇÃO DE READMISSÃO HOSPITALAR — Pipeline ML")
    print("=" * 55 + "\n")

    # Gerar dados se não existirem
    if not os.path.exists(DATA_PATH):
        print("⚠ Dados não encontrados. Gerando dataset...\n")
        from generator import gerar_dados
        df_gen = gerar_dados()
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        df_gen.to_csv(DATA_PATH, index=False)

    df = carregar_dados()
    df = feature_engineering(df)
    X, y, _ = preprocessar(df)
    resultados, X_train, X_test, y_train, y_test = treinar_e_avaliar(X, y)
    gerar_graficos(resultados, X_test, y_test, X)

    print("\n[OK] Pipeline concluído com sucesso.")
    print(f"  Melhor AUC: Random Forest → {resultados['Random Forest']['auc']:.4f}")

if __name__ == '__main__':
    main()
