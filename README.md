# 🏥 Predição de Readmissão Hospitalar em 30 Dias

> Pipeline completo de Machine Learning para identificar pacientes com alto risco de readmissão hospitalar, desde a geração de dados sintéticos até a avaliação do modelo.

---

## 📌 Problema

Readmissões hospitalares não planejadas em até 30 dias são um dos principais indicadores de qualidade assistencial e representam custo significativo para o sistema de saúde. Identificar preventivamente quais pacientes têm maior risco permite intervenções proativas — como acompanhamento pós-alta e ajuste de protocolos clínicos.

---

## 🎯 Objetivo

Construir um modelo de classificação binária que prediz, com base em variáveis clínicas e operacionais coletadas durante o atendimento, se um paciente será readmitido nos próximos 30 dias.

---

## 🗂️ Estrutura do Projeto

```
HospitalReadmission/
├── data/
│   └── pacientes.csv            # Dataset gerado (criado automaticamente)
├── notebooks/
│   ├── 01_exploratory.ipynb     # Análise exploratória (EDA)
│   ├── 02_feature_eng.ipynb     # Feature engineering detalhado
│   └── 03_model.ipynb           # Experimentos e avaliação
├── src/
│   ├── generator.py             # Gerador de dados sintéticos
│   └── model.py                 # Pipeline ML completo
├── outputs/
│   └── resultados_modelo.png    # Gráficos gerados pelo pipeline
└── README.md
```

---

## ⚙️ Stack Técnica

| Categoria        | Ferramentas                                      |
|------------------|--------------------------------------------------|
| Linguagem        | Python 3.11+                                     |
| Dados Sintéticos | Faker, NumPy                                     |
| Manipulação      | Pandas                                           |
| Modelagem        | Scikit-learn (LogisticRegression, RandomForest)  |
| Visualização     | Matplotlib, Seaborn                              |

---

## 📊 Dataset

Os dados são **sintéticos**, gerados com regras de negócio inspiradas na literatura clínica (LACE Index). Isso permite demonstrar o pipeline completo sem expor dados sensíveis de pacientes reais.

### Variáveis utilizadas

| Feature                   | Tipo        | Descrição                                      |
|---------------------------|-------------|------------------------------------------------|
| `idade`                   | Numérica    | Idade do paciente                              |
| `clinica`                 | Categórica  | Especialidade médica                           |
| `tipo`                    | Categórica  | Consulta ou Tratamento                         |
| `convenio`                | Categórica  | Operadora de saúde                             |
| `dias_internacao`         | Numérica    | Duração da internação                          |
| `num_visitas_anteriores`  | Numérica    | Histórico de atendimentos                      |
| `num_comorbidades`        | Numérica    | Número de condições clínicas simultâneas       |
| `valor_r$`                | Numérica    | Valor do procedimento                          |
| `indice_complexidade`     | Derivada    | Score composto de complexidade clínica         |
| `clinica_alto_risco`      | Derivada    | Flag para Oncologia, Cardiologia, Neurologia   |
| `idoso`                   | Derivada    | Flag para pacientes com 65+ anos               |
| `readmitido_30d`          | **Target**  | 1 = readmitido em 30 dias, 0 = não readmitido  |

### Lógica da variável alvo

A probabilidade de readmissão é calculada por fatores cumulativos:

```python
prob_base = 0.10
+ 0.18  # clínica de alto risco (Oncologia, Cardiologia, Neurologia, Pneumologia)
+ 0.15  # idade >= 75 anos
+ 0.12  # histórico >= 5 visitas anteriores
+ 0.10  # >= 3 comorbidades
+ 0.08  # internação >= 7 dias
+ 0.05  # tipo Tratamento
```

---

## 🤖 Modelos

### Baseline — Regressão Logística
Modelo linear com padronização de features. Serve como referência para avaliar o ganho do modelo mais complexo.

### Modelo Principal — Random Forest
- 200 estimadores, profundidade máxima 10
- `class_weight='balanced'` para lidar com desbalanceamento de classes
- Avaliação por validação cruzada estratificada (5 folds)

---

## 📈 Resultados

| Modelo               | AUC (Teste) |
|----------------------|-------------|
| Regressão Logística  | ~0.78       |
| Random Forest        | ~0.84       |

> Os valores exatos variam conforme o seed e o tamanho do dataset gerado.

**Features mais importantes (Random Forest):**
1. `indice_complexidade`
2. `num_visitas_anteriores`
3. `num_comorbidades`
4. `clinica_alto_risco`
5. `dias_internacao`

---

## 🚀 Como Rodar

### 1. Clone o repositório
```bash
git clone https://github.com/KaykyGC/HospitalReadmission.git
cd HospitalReadmission
```

### 2. Instale as dependências
```bash
pip install pandas numpy scikit-learn matplotlib seaborn faker
```

### 3. Gere os dados e rode o pipeline
```bash
# Gerar dataset sintético
python src/generator.py

# Treinar e avaliar os modelos
python src/model.py
```

Os gráficos serão salvos em `outputs/resultados_modelo.png`.

---

## 🧠 Aprendizados & Próximos Passos

- [ ] Adicionar XGBoost e comparar com Random Forest
- [ ] Implementar SHAP values para explicabilidade do modelo
- [ ] Criar interface interativa com Streamlit
- [ ] Testar com dados reais anonimizados (DATASUS)

---

## 👤 Autor

**Kayky Garcia Costa**  
[LinkedIn](https://www.linkedin.com/in/kaykygarciacosta) · [GitHub](https://github.com/KaykyGC) · kaka091815@gmail.com

---

> ⚠️ **Nota:** Os dados utilizados são 100% sintéticos e gerados para fins educacionais. Nenhum dado real de pacientes foi utilizado neste projeto.
