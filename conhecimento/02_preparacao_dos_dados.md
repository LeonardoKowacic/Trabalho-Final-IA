# Preparação dos dados (trabalho anterior)
Colunas removidas por serem constantes ou identificador: EmployeeCount (sempre 1), StandardHours (sempre 80), Over18 (sempre Y) e EmployeeNumber (apenas um número de cadastro).

Colunas removidas por não terem relação com a saída do funcionário: MonthlyRate, HourlyRate e DailyRate, que são taxas sem significado claro e com correlação próxima de zero com o alvo.

PerformanceRating e PercentSalaryHike foram removidas porque quase não variam e não ajudam a separar quem sai de quem fica.

JobLevel foi removida por ser redundante com o salário mensal (correlação de 0,95). Department foi removida porque o cargo já contém o departamento. Education foi removida por não melhorar o modelo.

Com esses 22 atributos, a validação cruzada da Regressão Logística subiu de AUC 0,835 para 0,840, e a do KNN subiu de 0,72 para 0,76.

Outliers: foram mantidos. Os valores altos de salário e de anos de empresa são reais (diretores e funcionários antigos), não erros de digitação.

Funcionários com 0 empresas anteriores (197 casos): todos têm exatamente 1 ano a mais de carreira do que de empresa. Os dados foram mantidos sem alteração, porque corrigir não mudou o AUC.

Codificação: as categorias passam por OneHotEncoder e as variáveis numéricas por StandardScaler, tudo dentro de um Pipeline do scikit-learn. Assim o modelo salvo recebe os dados legíveis e faz a transformação sozinho.
