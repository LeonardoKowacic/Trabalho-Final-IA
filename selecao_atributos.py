"""
Escolha dos 8 atributos do modelo (a tarefa permite retreinar com até 8).
Seleção progressiva (forward selection): começa vazio e, a cada rodada, adiciona o atributo
que mais aumenta o AUC médio da validação cruzada (StratifiedKFold 5) SÓ NO TREINO.
O conjunto de teste não participa da escolha, para não contaminar a avaliação.
Rodar depois de treinar.py (usa dados/dataset_legivel.csv):   python selecao_atributos.py
"""
import warnings
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
df = pd.read_csv("dados/dataset_legivel.csv")
y = (df["saiu"] == "sim").astype(int)
X = df.drop(columns="saiu")
X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)


def auc_cv(colunas):
    cat = [c for c in colunas if not is_numeric_dtype(X[c])]
    num = [c for c in colunas if c not in cat]
    prep = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    pipe = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=2000))])
    return cross_val_score(pipe, X_tr[colunas], y_tr, cv=cv, scoring="roc_auc").mean()


escolhidos, restantes = [], list(X.columns)
for rodada in range(1, 9):
    notas = {c: auc_cv(escolhidos + [c]) for c in restantes}
    melhor = max(notas, key=notas.get)
    escolhidos.append(melhor)
    restantes.remove(melhor)
    print(f"{rodada}. {melhor:28s} AUC CV = {notas[melhor]:.4f}")
print(f"Todos os {X.shape[1]} atributos:          AUC CV = {auc_cv(list(X.columns)):.4f}")
