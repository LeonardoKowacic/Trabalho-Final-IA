"""
Treino do modelo do agente (Trabalho Final de IA, UNOESC 2026/2).
Dataset: IBM HR Analytics Employee Attrition (Kaggle), o mesmo da Avaliação 2.

Rodar na pasta do projeto:   python treinar.py
Gera:
  dados/dataset_legivel.csv        dados limpos, com nomes e categorias em português (para pessoas e para o RAG)
  modelo/modelo.joblib             Pipeline (pré-processamento + MLP): aceita os dados LEGÍVEIS
  modelo/metricas.json             métricas no conjunto de teste
  modelo/amostra_conferencia.json  5 entradas + previsão no treino (confere a ponte para_o_modelo)

Mesmas decisões da Avaliação 2: 12 colunas removidas (constantes, ID, taxas sem relação com o alvo,
redundantes), sem linhas faltantes ou duplicadas, outliers mantidos, split 80/20 estratificado,
random_state=42, GridSearchCV com StratifiedKFold(5) e roc_auc.
Novidade: o modelo usa só 8 atributos, escolhidos por seleção progressiva (forward selection) com
validação cruzada só no treino (veja selecao_atributos.py). Assim o agente pede só 8 dados ao usuário.
"""
from pathlib import Path
import json, os, warnings

import joblib, pandas as pd, sklearn
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, confusion_matrix)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
os.chdir(Path(__file__).resolve().parent)
RANDOM_STATE = 42

# ------------------------------------------------------------------ 1. dataset legível
ORIGINAL = "dados_originais/WA_Fn-UseC_-HR-Employee-Attrition.csv"
REMOVIDAS = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber", "MonthlyRate", "HourlyRate",
             "DailyRate", "PerformanceRating", "PercentSalaryHike", "Education", "JobLevel", "Department"]
NOMES = {
    "Age": "idade", "BusinessTravel": "viagens", "DistanceFromHome": "distancia_casa",
    "EducationField": "area_formacao", "EnvironmentSatisfaction": "satisfacao_ambiente",
    "Gender": "genero", "JobInvolvement": "envolvimento", "JobRole": "cargo",
    "JobSatisfaction": "satisfacao_trabalho", "MaritalStatus": "estado_civil",
    "MonthlyIncome": "salario_mensal", "NumCompaniesWorked": "empresas_anteriores",
    "OverTime": "hora_extra", "RelationshipSatisfaction": "satisfacao_relacionamento",
    "StockOptionLevel": "nivel_acoes", "TotalWorkingYears": "anos_carreira",
    "TrainingTimesLastYear": "treinamentos_ultimo_ano", "WorkLifeBalance": "equilibrio_vida_trabalho",
    "YearsAtCompany": "anos_empresa", "YearsInCurrentRole": "anos_cargo_atual",
    "YearsSinceLastPromotion": "anos_desde_promocao", "YearsWithCurrManager": "anos_com_gestor",
    "Attrition": "saiu",
}
VALORES = {
    "viagens": {"Non-Travel": "Não viaja", "Travel_Rarely": "Raramente", "Travel_Frequently": "Frequentemente"},
    "genero": {"Female": "Feminino", "Male": "Masculino"},
    "estado_civil": {"Single": "Solteiro", "Married": "Casado", "Divorced": "Divorciado"},
    "hora_extra": {"Yes": "sim", "No": "nao"},
    "saiu": {"Yes": "sim", "No": "nao"},
    "area_formacao": {"Life Sciences": "Ciências Biológicas", "Medical": "Medicina", "Marketing": "Marketing",
                      "Technical Degree": "Curso Técnico", "Human Resources": "Recursos Humanos", "Other": "Outra"},
    "cargo": {"Sales Executive": "Executivo de Vendas", "Research Scientist": "Cientista Pesquisador",
              "Laboratory Technician": "Técnico de Laboratório", "Manufacturing Director": "Diretor de Produção",
              "Healthcare Representative": "Representante de Saúde", "Manager": "Gerente",
              "Sales Representative": "Representante de Vendas", "Research Director": "Diretor de Pesquisa",
              "Human Resources": "Recursos Humanos"},
}
df = pd.read_csv(ORIGINAL).drop(columns=REMOVIDAS).dropna().drop_duplicates().rename(columns=NOMES)
for col, mapa in VALORES.items():
    assert set(df[col].unique()) <= set(mapa), f"categoria sem tradução em {col}"
    df[col] = df[col].map(mapa)
Path("dados").mkdir(exist_ok=True)
df.to_csv("dados/dataset_legivel.csv", index=False)

# ------------------------------------------------------------------ 2. modelo com 8 atributos
ALVO = "saiu"
NUMERICAS = ["anos_carreira", "nivel_acoes", "envolvimento", "satisfacao_ambiente", "satisfacao_trabalho"]
CATEGORICAS = ["cargo", "hora_extra", "viagens"]
X, y = df[NUMERICAS + CATEGORICAS], df[ALVO]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

prep = ColumnTransformer([("num", StandardScaler(), NUMERICAS),
                          ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS)])
pipe = Pipeline([("prep", prep), ("clf", MLPClassifier(max_iter=2000, random_state=RANDOM_STATE))])
grade = {"clf__hidden_layer_sizes": [(8,), (16,), (32,), (16, 8)],
         "clf__activation": ["relu", "tanh"],
         "clf__alpha": [0.01, 0.1, 1, 10]}
grid = GridSearchCV(pipe, grade, cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
                    scoring="roc_auc", n_jobs=-1).fit(X_tr, y_tr)
melhor = grid.best_estimator_

# ------------------------------------------------------------------ 3. avaliação no teste
prev = melhor.predict(X_te)
prob = melhor.predict_proba(X_te)[:, list(melhor.classes_).index("sim")]
vn, fp, fn, vp = confusion_matrix(y_te, prev, labels=["nao", "sim"]).ravel()
metricas = {
    "modelo": f"MLPClassifier {grid.best_params_}",
    "atributos": NUMERICAS + CATEGORICAS,
    "acuracia_teste": round(float(accuracy_score(y_te, prev)), 3),
    "f1_teste": round(float(f1_score(y_te, prev, pos_label="sim")), 3),
    "precisao_teste": round(float(precision_score(y_te, prev, pos_label="sim")), 3),
    "recall_teste": round(float(recall_score(y_te, prev, pos_label="sim")), 3),
    "especificidade_teste": round(float(vn / (vn + fp)), 3),
    "auc_teste": round(float(roc_auc_score((y_te == "sim").astype(int), prob)), 3),
    "auc_validacao_cruzada": round(float(grid.best_score_), 3),
    "matriz_confusao_teste": {"vn": int(vn), "fp": int(fp), "fn": int(fn), "vp": int(vp)},
    "n_treino": int(len(X_tr)), "n_teste": int(len(X_te)),
    "sklearn_version": sklearn.__version__,
}
Path("modelo").mkdir(exist_ok=True)
joblib.dump(melhor, "modelo/modelo.joblib")
json.dump(metricas, open("modelo/metricas.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# amostra para conferir a ponte legível -> modelo (ferramentas.conferir_transformacao)
amostra = [{"entrada": {k: (v.item() if hasattr(v, "item") else v) for k, v in linha.items()},
            "previsao_no_treino": str(p)}
           for (_, linha), p in zip(X_te.head(5).iterrows(), melhor.predict(X_te.head(5)))]
json.dump(amostra, open("modelo/amostra_conferencia.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(metricas, ensure_ascii=False, indent=2))
