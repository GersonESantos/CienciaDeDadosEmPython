## Ciência da Computação (Questão 45): Aprendizagem Supervisionada e Classificação (SVM)

Um agente financeiro utiliza um algoritmo de aprendizagem [de máquina para, a partir de um conjunto] de dados previamente rotulado, no qual cada cliente está associado às classes "cliente de alto risco" ou "cliente de baixo risco", induzir um modelo capaz de aprender padrões associados a essas classes. Quando, por exemplo, uma pessoa física ou jurídica solicita um financiamento ou um cartão de crédito, o modelo de classificação é utilizado para que o agente financeiro possa tomar uma decisão a respeito do risco de crédito para esse novo cliente.

Com base nessa situação, assinale a opção que indica o algoritmo (ou a técnica) de aprendizagem supervisionada que foi utilizado pelo agente financeiro para induzir um modelo capaz de classificar novos clientes.
- **A)** *K-means*, pois o agrupamento dos dados permitirá ao agente financeiro construir os *clusters* necessários, a partir das duas classes mencionadas.
- **B)** *A priori*, pois a análise de associação permitirá ao agente financeiro extrair as regras necessárias com base em um mínimo suporte e uma mínima confiança.
- **C)** [[SVM]] (*Support Vector Machine*), pois permitirá ao agente financeiro a geração de um modelo (fronteira de decisão) que separa as instâncias nas duas classes citadas.
- **D)** PCA (*Principal Component Analysis*), pois a transformação realizada pelo algoritmo, por si só, induz o modelo supervisionado responsável por classificar os clientes.
::
**Resposta Correta:** **C** — SVM (*Support Vector Machine*), pois permitirá ao agente financeiro a geração de um modelo (fronteira de decisão) que separa as instâncias nas duas classes citadas.

---

### Explicação da Questão (ENADE)

O enunciado descreve dois elementos-chave que definem o tipo de problema de Aprendizado de Máquina:

1. **Dados previamente rotulados:** cada cliente histórico já possui uma etiqueta conhecida (`"cliente de alto risco"` ou `"cliente de baixo risco"`). Isso caracteriza **aprendizagem supervisionada**.
2. **Prever uma categoria para novos clientes:** ao receber um novo pedido de financiamento ou cartão de crédito, o modelo deve atribuir uma das duas classes. Isso caracteriza uma tarefa de **classificação binária**.

#### Análise das alternativas

- **A) Incorreta — *K-means*:** é um algoritmo de **aprendizagem não supervisionada** voltado para **agrupamento (*clustering*)**. Ele descobre grupos por similaridade sem utilizar rótulos prévios.
- **B) Incorreta — *A priori*:** é uma técnica **não supervisionada** de **mineração de regras de associação** (ex.: análise de cesta de compras, usando métricas como suporte e confiança), e não um classificador supervisionado.
- **C) Correta — SVM (*Support Vector Machine*):** é um algoritmo clássico de **aprendizagem supervisionada** para classificação (e regressão). Ele aprende uma **fronteira de decisão** (hiperplano de margem máxima) que separa as instâncias das duas classes com base nos vetores de suporte, permitindo classificar novos clientes.
- **D) Incorreta — PCA (*Principal Component Analysis*):** é uma técnica **não supervisionada** de **redução de dimensionalidade**. Ela transforma as variáveis originais em componentes principais para preservar variância, mas não induz, por si só, um modelo classificador.

---

### Explicação do Código (`svm.py`)

O arquivo [`svm.py`](svm.py) implementa em Python, usando a biblioteca `scikit-learn`, um exemplo prático do cenário descrito na questão do ENADE:

```python
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
```

1. **Importação das ferramentas:**
   - `make_classification`: cria um conjunto de dados sintético para classificação binária (usado aqui para simular os dados dos clientes).
   - `train_test_split`: divide os dados entre treino e teste.
   - `SVC` (*Support Vector Classifier*): implementação do algoritmo SVM para classificação.
   - `StandardScaler`: padroniza as variáveis numéricas (média 0 e desvio-padrão 1).
   - `make_pipeline`: encadeia o pré-processamento e o modelo em um único fluxo seguro.

2. **Criação dos dados rotulados (`X` e `y`):**
   ```python
   X, y = make_classification(n_samples=200, n_features=4, random_state=42)
   ```
   - `X` representa as características (atributos) de 200 clientes fictícios (ex.: renda, idade, histórico, valor solicitado — aqui 4 atributos numéricos).
   - `y` representa os rótulos binários (`0` ou `1`, análogos a `"baixo risco"` e `"alto risco"`).
   - `random_state=42` fixa a semente aleatória para que os resultados sejam reprodutíveis.

3. **Divisão em treino e teste:**
   ```python
   X_treino, X_teste, y_treino, y_teste = train_test_split(
       X, y, test_size=0.2, random_state=42
   )
   ```
   - Separa 80% dos dados para **treinamento** (`X_treino`, `y_treino`) e 20% (`test_size=0.2`) para **teste** (`X_teste`, `y_teste`), simulando novos clientes que o modelo ainda não viu.

4. **Montagem do Pipeline (`StandardScaler` + `SVC`):**
   ```python
   modelo_svm = make_pipeline(
       StandardScaler(),
       SVC(kernel='rbf', C=1.0, gamma='scale')
   )
   ```
   - **`StandardScaler()`**: a SVM é sensível à escala das variáveis (porque calcula distâncias/margens entre pontos). Usar o `StandardScaler` dentro do `Pipeline` garante que a escala seja aprendida apenas nos dados de treino e aplicada de forma consistente nos dados de teste, evitando vazamento de dados (*data leakage*).
   - **`SVC(kernel='rbf', C=1.0, gamma='scale')`**:
     - `kernel='rbf'` (*Radial Basis Function*): permite à SVM encontrar fronteiras de decisão **não lineares**, projetando os dados em um espaço de maior dimensão.
     - `C=1.0`: parâmetro de regularização que controla o equilíbrio entre manter uma margem larga e penalizar erros de classificação no treino.
     - `gamma='scale'`: define o alcance da influência de cada exemplo de treino na curva da fronteira de decisão, calculado automaticamente conforme a variância dos dados.

5. **Treinamento do modelo (indução da fronteira de decisão):**
   ```python
   modelo_svm.fit(X_treino, y_treino)
   ```
   - Etapa correspondente à parte do enunciado em que o agente financeiro *induz um modelo a partir do conjunto de dados previamente rotulado*.

6. **Predição e avaliação em novos clientes:**
   ```python
   previsoes = modelo_svm.predict(X_teste)
   print("Previsões:", previsoes)
   print(f"Acurácia: {modelo_svm.score(X_teste, y_teste):.2%}")
   ```
   - `predict(X_teste)` classifica cada "novo cliente" em uma das duas classes (`0` ou `1`).
   - `score(X_teste, y_teste)` calcula a **acurácia** (percentual de acertos do modelo comparando as previsões com os rótulos reais de teste).

---

### Como executar

```powershell
pip install scikit-learn
python svm.py
```
