# Como pedir uma previsão
Para prever se um funcionário vai sair, o agente precisa de 8 dados: cargo, se faz hora extra, frequência de viagens, anos de carreira, nível de ações (0 a 3), envolvimento (1 a 4), satisfação com o ambiente (1 a 4) e satisfação com o trabalho (1 a 4).

Exemplo de pedido completo: "Um Representante de Vendas, faz hora extra, viaja frequentemente, 3 anos de carreira, nível de ações 0, envolvimento 2, satisfação com o ambiente 1 e satisfação com o trabalho 2. Ele vai sair?"

Se faltar algum dado, o agente pergunta. Valores impossíveis (por exemplo, satisfação 7 numa escala de 1 a 4) são recusados, e valores fora da faixa do dataset geram um alerta.

# Perguntas sobre os dados
O agente responde perguntas sobre todas as 22 colunas do dataset, por exemplo: quantos funcionários saíram, qual o salário médio por cargo, qual o estado civil com maior saída ou qual a idade média de quem saiu.
