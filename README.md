# Assistente de RH: agente com RAG + modelo de ML

Trabalho Final de Inteligência Artificial e Sistemas Inteligentes (UNOESC, 2026/2).
Autor: Leonardo Kowacic.

App publicado: https://trabalho-final-ia-dcwq.onrender.com

Um agente conversacional que responde perguntas sobre a **rotatividade de funcionários** e prevê se um funcionário tende a **sair da empresa**. Ele usa o mesmo dataset da Avaliação 2 (IBM HR Analytics Employee Attrition, Kaggle, 1470 funcionários) e uma rede neural MLP treinada pelo grupo. O Gemini (`gemini-3.5-flash-lite`, plano gratuito) só interpreta a pergunta e redige a resposta. Buscar nos dados, rodar o modelo e conferir os números é código nosso, em Python.

## Como o agente funciona

```
mensagem
  ├─1─ INTERPRETAR (Gemini → JSON)  intenção (dados | previsão | explicação | fora do escopo), atributos, consulta, busca
  ├─2─ RECUPERAR   (código)         RAG TF-IDF em conhecimento/ + estatísticas exatas do CSV com pandas
  ├─3─ PREVER      (código)         falta dado? pergunta · valida · para_o_modelo() · modelo.joblib · casos semelhantes
  ├─4─ GERAR       (Gemini)         responde usando SÓ o contexto das etapas 2 e 3
  └─5─ VERIFICAR   (código)         todo número da resposta está no contexto? se não, refaz 1 vez ou avisa
```

A página mostra 🔧 com as etapas de cada resposta. O Gemini nunca vê o CSV nem o modelo, e não usamos function calling nem a API de agentes.

## Modelo

- `MLPClassifier` (32 neurônios, tanh, alpha 1) dentro de um `Pipeline` com `StandardScaler` e `OneHotEncoder`, escolhido por `GridSearchCV` (StratifiedKFold 5, AUC). Split 80/20 estratificado, `random_state=42`.
- **8 atributos:** cargo, hora_extra, viagens, anos_carreira, nivel_acoes, envolvimento, satisfacao_ambiente e satisfacao_trabalho.
  - A tarefa permite retreinar com até 8. Com os 22 da Avaliação 2, o usuário teria que digitar 22 dados por previsão.
  - Os 8 foram escolhidos por **seleção progressiva** (`selecao_atributos.py`): a cada rodada entra o atributo que mais aumenta o AUC da validação cruzada, **só no treino**.
  - O AUC da validação cruzada caiu de 0,845 (22 atributos) para 0,819 (8 atributos).
- **Teste (294 funcionários, 47 saíram):** AUC 0,784 · acurácia 0,871 · precisão 0,714 · recall 0,319 · especificidade 0,976 · F1 0,441. Detalhes em `modelo/metricas.json`.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `treinar.py` | gera `dados/dataset_legivel.csv` a partir do CSV original do Kaggle e treina o modelo (`modelo/`) |
| `selecao_atributos.py` | seleção progressiva dos 8 atributos |
| `agente.py` | o pipeline de 5 etapas |
| `ferramentas.py` | dados e modelo: validar, prever, casos semelhantes, estatísticas, fatos do CSV |
| `recuperacao.py` | RAG: busca TF-IDF |
| `conhecimento/` | base de conhecimento: dataset e colunas, preparação, análise exploratória, modelo, como usar |
| `prompts/` | instruções da interpretação e da resposta (persona "Assistente de RH") |
| `app.py`, `static/index.html` | servidor Flask e página de chat (Render) |
| `versao_streamlit/` | mesma interface em Streamlit (alternativa) |
| `conferir.py` | gabarito: estatísticas e previsões direto do CSV e do modelo |
| `testar_sem_api.py`, `testes_proprios.py` | testes sem gastar cota do Gemini |
| `comparar_sem_rag.py` | mesmas perguntas com e sem RAG |

## Como rodar

Requer Python 3.13 (as versões de scikit-learn e numpy do `requirements.txt` são as do treino).

```bash
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python treinar.py                  # opcional: refaz dataset legível, modelo e métricas
python testes_proprios.py          # testes do grupo
python conferir.py                 # gabarito
copy .env.example .env             # e coloque a sua GEMINI_API_KEY no .env
python app.py                      # http://localhost:5000
```

A chave do Gemini fica só no `.env` (fora do Git) ou nas variáveis de ambiente do Render. Nunca vai para o código ou para a página.

Render: build `pip install -r requirements.txt`, start `gunicorn app:app --workers 1 --threads 4 --timeout 120`, variáveis `GEMINI_API_KEY` e `PYTHON_VERSION=3.13.5`.

## O que mudamos em relação ao kit

1. **Modelo com seleção de atributos justificada.** Retreinamos a MLP da Avaliação 2 com 8 atributos escolhidos por seleção progressiva com validação cruzada só no treino (`selecao_atributos.py`), e comparamos com o modelo de 22 atributos.
2. **Dados legíveis em português.** O `treinar.py` gera o dataset legível a partir do CSV original do Kaggle, com as mesmas remoções de colunas da Avaliação 2, nomes de colunas e categorias traduzidos ("Representante de Vendas", "Frequentemente", sim/nao). O chat fica natural para quem fala português.
3. **Consultas sobre todas as 22 colunas.** O kit só consultava as colunas do modelo. Aqui o agente responde sobre salário, idade, estado civil, área de formação etc., mesmo que não estejam no modelo.
4. **Casos semelhantes que consideram as categorias.** O kit filtrava só pela 1ª categoria e media distância nas numéricas. Por isso, mudar a hora extra não mudava os casos. Agora cada categoria diferente soma uma penalidade de 1,5 desvio-padrão (`PESO_CATEGORIA`).
5. **Regras do domínio.** Valores impossíveis viram erro (anos de carreira fora de 0 a 60, ações fora de 0 a 3, escalas fora de 1 a 4). Valores possíveis, mas fora da faixa do dataset, viram alerta.
6. **Base de conhecimento própria e medida.** São 5 arquivos com trechos curtos e autoexplicativos, com as taxas de saída por grupo calculadas do CSV. O dicionário de colunas traz o nome técnico e o nome em português, para a busca achar "nível de ações" e `nivel_acoes`. Um conjunto de 12 perguntas de teste mede se o RAG traz o trecho certo no top 3 (hoje 12 de 12).
7. **Mais tolerância ao limite do Gemini.** No plano gratuito, perguntas em sequência rápida podem dar erro 429 (limite por minuto), e isso aconteceu na nossa bateria. O agente agora espera e tenta de novo até 3 vezes (4 s, 8 s, 12 s), em vez de devolver erro.
8. **Página.** Botões de perguntas de exemplo, e um aviso de "acordando o servidor" quando o Render está dormindo.
9. **Testes automatizados próprios** (`testes_proprios.py`). Eles cobrem a ponte do modelo, a página, as regras do domínio, os casos semelhantes, a verificação de números e a qualidade do RAG, sem gastar cota do Gemini.

## Limitações

- Os dados são fictícios (IBM) e pequenos (1470 funcionários, 16,1% saíram), então as métricas do teste oscilam bastante.
- O recall de 0,319 indica que o modelo deixa passar boa parte de quem sai. Ele é útil para ordenar risco, não para decidir sobre pessoas.
- Os casos semelhantes vêm do mesmo dataset do treino, então a comparação é indicativa.

## Declaração de uso de IA

Usamos o Claude (Anthropic), pelo app Claude, como assistente de programação. Ele leu o kit e ajudou a escrever:
- `treinar.py`, `selecao_atributos.py` e `testes_proprios.py`;
- a adaptação de `ferramentas.py`, `agente.py` (tentativas no erro 429), `static/index.html` e `prompts/responder.md`;
- os textos de `conhecimento/`, a partir das análises da Avaliação 2.

Todas as decisões (dataset, seleção de 8 atributos, manter outliers, modelo) foram revisadas e aprovadas pelo autor, e os números foram conferidos com `conferir.py`.
