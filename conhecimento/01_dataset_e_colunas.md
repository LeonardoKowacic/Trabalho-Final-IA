# Sobre o dataset
O dataset é o IBM HR Analytics Employee Attrition & Performance, publicado no Kaggle. São dados fictícios criados por cientistas de dados da IBM para estudar a rotatividade de funcionários.

O dataset tem 1470 funcionários e nenhum valor faltante ou linha duplicada. A coluna-alvo se chama saiu e indica se o funcionário deixou a empresa (sim ou nao).

As classes são desbalanceadas: 237 funcionários saíram (16,1%) e 1233 ficaram (83,9%). Por isso a acurácia sozinha engana: um modelo que sempre dissesse "não sai" já acertaria 83,9%.

O dataset original tem 35 colunas. Ficaram 22 atributos depois da seleção de atributos do trabalho anterior, e o modelo do agente usa 8 deles.

# Dicionário das colunas
- idade: idade do funcionário em anos (18 a 60).
- viagens: frequência de viagens a trabalho (Não viaja, Raramente, Frequentemente).
- distancia_casa (distância de casa): distância de casa até o trabalho, em unidades do dataset original (1 a 29).
- area_formacao (área de formação): área de formação (Ciências Biológicas, Medicina, Marketing, Curso Técnico, Recursos Humanos, Outra).
- satisfacao_ambiente (satisfação com o ambiente): satisfação com o ambiente de trabalho, escala de 1 (baixa) a 4 (muito alta).
- genero: Feminino ou Masculino.
- envolvimento (envolvimento com o trabalho): envolvimento com o trabalho, escala de 1 (baixo) a 4 (muito alto).
- cargo: cargo do funcionário (Executivo de Vendas, Cientista Pesquisador, Técnico de Laboratório, Diretor de Produção, Representante de Saúde, Gerente, Representante de Vendas, Diretor de Pesquisa, Recursos Humanos).
- satisfacao_trabalho (satisfação com o trabalho): satisfação com o próprio trabalho, escala de 1 (baixa) a 4 (muito alta).
- estado_civil (estado civil): Solteiro, Casado ou Divorciado.
- salario_mensal (salário mensal): salário mensal em dólares (moeda do dataset original).
- empresas_anteriores (empresas anteriores): número de empresas em que o funcionário já trabalhou.
- hora_extra (hora extra): se o funcionário faz hora extra (sim ou nao).
- satisfacao_relacionamento (satisfação com os relacionamentos): satisfação com os relacionamentos no trabalho, escala de 1 a 4.
- nivel_acoes (nível de ações): nível de opção de compra de ações da empresa, de 0 (nenhuma) a 3 (máximo).
- anos_carreira (anos de carreira): total de anos de carreira profissional, somando todas as empresas.
- treinamentos_ultimo_ano (treinamentos no último ano): quantidade de treinamentos feitos no último ano.
- equilibrio_vida_trabalho (equilíbrio entre vida e trabalho): equilíbrio entre vida pessoal e trabalho, escala de 1 (ruim) a 4 (ótimo).
- anos_empresa (anos de empresa): anos de trabalho na empresa atual.
- anos_cargo_atual (anos no cargo atual): anos no cargo atual.
- anos_desde_promocao (anos desde a última promoção): anos desde a última promoção.
- anos_com_gestor (anos com o gestor): anos trabalhando com o gestor atual.
