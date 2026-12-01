# Modelos comparados no trabalho anterior
Foram treinados três modelos com 22 atributos, ajustados com GridSearchCV (validação cruzada estratificada de 5 dobras, métrica AUC) e avaliados num conjunto de teste de 20% (294 funcionários, 47 que saíram).

Resultados no teste com 22 atributos: MLP teve AUC 0,839 e F1 0,568; Regressão Logística teve AUC 0,819 e F1 0,453; KNN teve AUC 0,802, mas recall de só 0,064, porque quase nunca previa a saída.

A rede neural MLP foi escolhida por ter o melhor AUC e o melhor F1 no teste.

# Modelo usado pelo agente
O agente usa uma rede neural MLPClassifier com 32 neurônios na camada oculta, ativação tanh e alpha 1, dentro de um Pipeline com StandardScaler e OneHotEncoder.

O modelo usa 8 atributos: cargo, hora_extra, viagens, anos_carreira, nivel_acoes, envolvimento, satisfacao_ambiente e satisfacao_trabalho.

Por que 8 atributos: a tarefa permite até 8, e com 22 o usuário teria que informar 22 dados em cada previsão. Os 8 foram escolhidos por seleção progressiva (forward selection): a cada rodada entra o atributo que mais aumenta o AUC na validação cruzada, usando só os dados de treino.

Ordem em que os atributos entraram na seleção: cargo, hora_extra, nivel_acoes, envolvimento, satisfacao_ambiente, viagens, satisfacao_trabalho e anos_carreira.

Custo da redução: o AUC na validação cruzada caiu de 0,845 (22 atributos) para 0,819 (8 atributos), uma perda pequena em troca de um chat muito mais prático.

# Desempenho do modelo do agente no teste
- AUC: 0,784. É a capacidade de ordenar quem tem mais chance de sair; 0,5 seria um chute e 1 seria perfeito.
- Acurácia: 0,871, ou seja, acerta 87,1% dos funcionários do teste.
- Precisão: 0,714. Quando o modelo diz que a pessoa vai sair, ele acerta 71,4% das vezes.
- Recall: 0,319. Dos 47 funcionários que saíram no teste, o modelo identificou 15.
- Especificidade: 0,976. Dos 247 que ficaram, o modelo acertou 241.
- F1: 0,441, o equilíbrio entre precisão e recall.

# O modelo é confiável?
O modelo é bom para apontar quem tem risco maior, com alta especificidade e boa precisão, mas deixa passar boa parte de quem sai (recall de 0,319). Ele é conservador: só diz "sai" quando tem bastante segurança.

A probabilidade de saída é mais informativa do que a classe sim ou não. Uma pessoa com 38% de chance de sair é prevista como "não sai", mas tem mais que o dobro do risco médio do dataset (16,1%).

# Limitações
- Os dados são fictícios, criados pela IBM, e não representam uma empresa real.
- O dataset é pequeno (1470 funcionários) e desbalanceado, então as métricas do teste variam bastante dependendo da divisão.
- A previsão é uma estimativa estatística de risco, não uma decisão sobre uma pessoa. Não deve ser usada sozinha para decisões de RH.
- Os casos semelhantes usados para validar a previsão vêm do mesmo dataset do treino, então a comparação é indicativa, não uma prova independente.
