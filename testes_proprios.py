"""
Testes automatizados do grupo (além do kit). Não gastam cota do Gemini.

    python testes_proprios.py

1. Ponte legível -> modelo reproduz as previsões do treino.
2. Página e versão Streamlit existem e não falam mais de aluguel.
3. Regras do domínio: valores impossíveis viram erro; fora da faixa vira alerta.
4. Casos semelhantes mudam quando muda uma categoria (hora extra).
5. Verificação de números: pega número inventado e aceita número do contexto.
6. Qualidade do RAG: para cada pergunta de teste, o trecho esperado aparece entre os 3 primeiros.
"""
import os
from pathlib import Path

os.environ.setdefault("GEMINI_API_KEY", "teste-offline")       # o Gemini não é chamado aqui

import ferramentas as F                                        # noqa: E402
from agente import verificar                                   # noqa: E402
from recuperacao import RECUPERADOR                            # noqa: E402

BASE = Path(__file__).parent
falhas = []


def checar(nome, condicao, detalhe=""):
    print(("OK   " if condicao else "FALHA"), nome, ("" if condicao else f"-> {detalhe}"))
    if not condicao:
        falhas.append(nome)


# 1. ponte
conf = F.conferir_transformacao()
checar("ponte para_o_modelo() reproduz o treino", conf["ok"], conf["detalhes"])

# 2. página
for arq in ["static/index.html", "versao_streamlit/streamlit_app.py"]:
    texto = (BASE / arq).read_text(encoding="utf-8")
    checar(f"{arq} não está vazio", len(texto) > 1000, f"{len(texto)} caracteres")
    checar(f"{arq} não fala de aluguel", "alugu" not in texto.lower())

# 3. regras do domínio
CASO = {"cargo": "Representante de Vendas", "hora_extra": "sim", "viagens": "Frequentemente", "anos_carreira": "3",
        "nivel_acoes": "0", "envolvimento": "2", "satisfacao_ambiente": "1", "satisfacao_trabalho": "2"}
_, erros, alertas = F.preparar(CASO)
checar("caso válido passa sem erros", not erros and not alertas, erros + alertas)
_, erros, _ = F.preparar({**CASO, "satisfacao_trabalho": "9"})
checar("satisfação 9 (escala 1 a 4) vira erro", bool(erros))
_, erros, _ = F.preparar({**CASO, "anos_carreira": "150"})
checar("150 anos de carreira vira erro", bool(erros))
_, erros, alertas = F.preparar({**CASO, "anos_carreira": "45"})
checar("45 anos de carreira (faixa 0 a 40) vira alerta", not erros and bool(alertas), (erros, alertas))
_, erros, _ = F.preparar({**CASO, "cargo": "astronauta"})
checar("cargo inexistente vira erro", bool(erros))
entrada, _, _ = F.preparar({**CASO, "cargo": "representante de vendas", "hora_extra": "SIM"})
checar("caixa e acento são corrigidos", entrada["cargo"] == "Representante de Vendas" and entrada["hora_extra"] == "sim")

# 4. casos semelhantes sensíveis às categorias
e1, _, _ = F.preparar(CASO)
e2, _, _ = F.preparar({**CASO, "hora_extra": "nao"})
c1 = [c["hora_extra"] for c in F.casos_semelhantes(e1)["casos"]]
c2 = [c["hora_extra"] for c in F.casos_semelhantes(e2)["casos"]]
checar("casos semelhantes mudam com a hora extra", c1 != c2, (c1, c2))
checar("casos semelhantes priorizam a mesma hora extra", c2.count("nao") > c2.count("sim"), c2)

# 5. verificação
p = F.prever(e1)
prob = p["probabilidades"]["sim"]
checar("verificação aceita a probabilidade do contexto",
       verificar(f"A chance de saída é {prob * 100:.1f}%".replace(".", ","), {"previsao_do_modelo": p}, []) == [])
checar("verificação pega número inventado",
       verificar("A chance de saída é 73,9%", {"previsao_do_modelo": p}, []) != [])

# 6. qualidade do RAG: pergunta -> palavra que precisa estar em um dos 3 primeiros trechos
PERGUNTAS_RAG = {
    "hora extra influencia a saída?": "hora extra é o fator mais forte",
    "o modelo é confiável?": "o modelo é confiável",
    "por que vocês usaram só 8 atributos?": "por que 8 atributos",
    "quais colunas foram removidas e por quê?": "removidas",
    "os solteiros saem mais?": "solteiros",
    "jovens saem mais da empresa?": "mais jovens",
    "qual a precisão e o recall do modelo?": "recall",
    "quais são as limitações do modelo?": "limitações",
    "o que é o dataset IBM HR?": "ibm hr analytics",
    "o que significa nível de ações?": "nivel_acoes",
    "como peço uma previsão?": "como pedir uma previsão",
    "por que escolheram a rede neural MLP?": "mlp foi escolhida",
}
acertos = 0
for pergunta, esperado in PERGUNTAS_RAG.items():
    trechos = [t["trecho"].lower() for t in RECUPERADOR.buscar(pergunta, k=3)]
    ok = any(esperado in t for t in trechos)
    acertos += ok
    if not ok:
        print("      RAG não achou:", pergunta, "->", [t[:60] for t in trechos])
taxa = acertos / len(PERGUNTAS_RAG)
print(f"      RAG: {acertos} de {len(PERGUNTAS_RAG)} perguntas com o trecho certo no top 3 ({taxa:.0%})")
checar("RAG acerta pelo menos 80% das perguntas de teste", taxa >= 0.8)
checar("RAG não devolve nada para assunto fora do dataset", RECUPERADOR.buscar("receita de bolo de chocolate") == [])

print("\nResultado:", "TUDO OK" if not falhas else f"{len(falhas)} falha(s): {falhas}")
raise SystemExit(1 if falhas else 0)
