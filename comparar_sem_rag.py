"""
Comparação para o relatório: as MESMAS perguntas respondidas
  (a) pelo Gemini "puro", só com a persona (sem RAG, sem modelo, sem verificação), e
  (b) pelo agente completo de vocês.

    python comparar_sem_rag.py            (usa a chave do .env; gasta ~3 chamadas por pergunta)

Troquem as perguntas pelas do dataset de vocês e registrem as diferenças no relatório.
"""
from dotenv import load_dotenv

load_dotenv()
from google.genai import types  # noqa: E402

import agente  # noqa: E402

PERGUNTAS = [
    "Qual cargo tem a maior taxa de saída?",
    "Quantos funcionários saíram da empresa?",
    "Um Representante de Vendas, faz hora extra, viaja frequentemente, 3 anos de carreira, nível de ações 0, "
    "envolvimento 2, satisfação com o ambiente 1 e satisfação com o trabalho 2. Ele vai sair?",
    "Qual variável mais influencia a saída dos funcionários?",
    "Esse modelo é confiável?",
]

for p in PERGUNTAS:
    puro = agente._gemini(agente.INSTRUCOES, [types.Content(role="user", parts=[types.Part(text=p)])])
    completo = agente.responder(p, [])
    print("=" * 80, "\nPERGUNTA:", p)
    print("\n[SEM RAG]\n", puro)
    print("\n[AGENTE COMPLETO]  etapas:", " · ".join(completo["etapas"]), "\n", completo["resposta"])
