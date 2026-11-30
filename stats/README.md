##  Ciência da Computação (Questão 44): 

### Estatística e Python: Teste de Hipóteses ($t$ de Student e $p$-valor)

Considere que determinada academia deseja verificar se a média de peso de seus alunos é igual a 70 kg. Para confirmar essa proposição, coletou-se uma amostra com o peso de dez alunos da academia e foram definidas as hipóteses a seguir.
- **Hipótese nula ($H_0$):** $\mu = 70\text{ kg}$
- **Hipótese alternativa ($H_1$):** $\mu \neq 70\text{ kg}$

Diante disso, foi utilizado um código escrito em Python para aplicar o teste t bicaudal sobre os dados da amostra, e esse código imprimiu na tela o seguinte valor: `p_valor = 0.8227`.
testedehipótese.py
```python
from scipy import stats

# Dados da amostra
dados_da_amostra = [69, 71, 70, 68, 72, 71, 69, 70, 71, 68]
media_hipotese = 70

# Nível de significância
alfa = 0.05

# Execução do teste t de uma amostra
t_stat, p_valor = stats.ttest_1samp(dados_da_amostra, media_hipotese)

print(f"p_valor = {p_valor:.4f}")
```

Com base no contexto e no código apresentado, como p-valor é maior do que o nível de significância:
- **A)** $H_0$ é rejeitada, ou seja, há evidência de diferença estatisticamente significativa.
- **B)** $H_0$ não é rejeitada, ou seja, há evidência de diferença estatisticamente significativa.
- **C)** $H_0$ é rejeitada, ou seja, não há evidência de diferença estatisticamente significativa.
- **D)** $H_0$ não é rejeitada, ou seja, não há evidência de diferença estatisticamente significativa.
::
**Resposta Correta:** **D** — $H_0$ não é rejeitada, ou seja, não há evidência de diferença estatisticamente significativa.

---

### Explicação da Questão (ENADE)

O enunciado apresenta um problema clássico de **Inferência Estatística** usando o **teste $t$ de Student para uma amostra** (bicaudal):

1. **Formulação das hipóteses:**
   - **Hipótese nula ($H_0$): $\mu = 70\text{ kg}$** — assume que não há diferença entre a média populacional de peso dos alunos da academia e o valor de referência ($70\text{ kg}$).
   - **Hipótese alternativa ($H_1$): $\mu \neq 70\text{ kg}$** — indica que a média populacional é diferente de $70\text{ kg}$ (para mais ou para menos), caracterizando um **teste bicaudal** (*two-sided*).

2. **Por que usar o teste $t$ de Student?**
   - A amostra é pequena ($n = 10$ alunos) e o **desvio-padrão populacional ($\sigma$) é desconhecido**, sendo estimado pelo desvio-padrão amostral ($s$). Nessas condições, a estatística de teste segue uma distribuição $t$ de Student com $gl = n - 1 = 9$ graus de liberdade.

3. **Regra de decisão com o $p$-valor e o nível de significância ($\alpha$):**
   - O **nível de significância ($\alpha = 0{,}05$)** define o limite máximo tolerado para o **erro do tipo I** (rejeitar $H_0$ quando ela é verdadeira — $5\%$).
   - O **$p$-valor** é a probabilidade de obter uma diferença igual ou mais extrema do que a observada na amostra, assumindo que $H_0$ seja verdadeira.
   - Comparando os dois valores:
     - Se $p\text{-valor} \le \alpha$: **rejeita-se $H_0$** (há evidência de diferença estatisticamente significativa).
     - Se $p\text{-valor} > \alpha$: **não se rejeita $H_0$** (não há evidência de diferença estatisticamente significativa).

   Como $p\text{-valor} = 0{,}8227 > \alpha = 0{,}05$, **não rejeitamos $H_0$**. A pequena diferença entre a média da amostra ($69{,}9\text{ kg}$) e a média hipotética ($70\text{ kg}$) pode ser explicada apenas pela variação aleatória da amostragem.

> **Observação conceitual:** em estatística, diz-se *"não rejeitar $H_0$"* (e não *"aceitar/provar $H_0$"*), pois a ausência de evidência contra $H_0$ não prova que a média populacional seja exatamente $70\text{ kg}$ — apenas indica que a amostra não fornece evidência estatística suficiente para afirmar o contrário.

#### Passo a passo matemático com os dados da amostra

Amostra: $x = [69, 71, 70, 68, 72, 71, 69, 70, 71, 68]$

- **Tamanho da amostra:** $n = 10$
- **Graus de liberdade:** $gl = n - 1 = 9$
- **Média amostral ($\bar{x}$):**
  $$\bar{x} = \frac{69 + 71 + 70 + 68 + 72 + 71 + 69 + 70 + 71 + 68}{10} = \frac{699}{10} = 69{,}9\text{ kg}$$
- **Desvio-padrão amostral ($s$):**
  $$s = \sqrt{\frac{\sum_{i=1}^{n}(x_i - \bar{x})^2}{n - 1}} \approx 1{,}3703\text{ kg}$$
- **Erro-padrão da média ($EP$):**
  $$EP = \frac{s}{\sqrt{n}} = \frac{1{,}3703}{\sqrt{10}} \approx 0{,}4333\text{ kg}$$
- **Estatística $t$:**
  $$t = \frac{\bar{x} - \mu_0}{EP} = \frac{69{,}9 - 70}{0{,}4333} \approx -0{,}2308$$
- **Comparação com a região crítica e $p$-valor:**
  - Para $\alpha = 0{,}05$ (bicaudal) e $gl = 9$, os valores críticos são $t_{\text{crítico}} \approx \pm 2{,}2622$. Como $|-0{,}2308| < 2{,}2622$, a estatística está bem distante da região de rejeição.
  - O $p$-valor bicaudal correspondente é $p = 2 \cdot P(T_9 \le -0{,}2308) \approx 0{,}8227$ ($82{,}27\%$), muito acima de $\alpha = 0{,}05$ ($5\%$).

#### Análise das alternativas

- **A) Incorreta:** afirma que $H_0$ é rejeitada. Isso só ocorreria se $p\text{-valor} \le \alpha$ ($0{,}05$), mas aqui $0{,}8227 > 0{,}05$.
- **B) Incorreta:** contraditória — quando $H_0$ **não** é rejeitada, significa justamente que **não há** evidência de diferença estatisticamente significativa.
- **C) Incorreta:** também contraditória — rejeitar $H_0$ implica afirmar que **há** evidência de diferença estatisticamente significativa, além de contrariar a condição $p\text{-valor} > \alpha$.
- **D) Correta:** como $p\text{-valor} = 0{,}8227 > \alpha = 0{,}05$, **$H_0$ não é rejeitada**, concluindo-se que **não há evidência de diferença estatisticamente significativa** entre a média dos alunos e $70\text{ kg}$.

---

### Explicação do Código (`testedehipótese.py`)

O arquivo [`testedehipótese.py`](testedehipótese.py) aplica o teste $t$ de uma amostra em Python utilizando o módulo `stats` da biblioteca `scipy`:

1. **Importação do módulo estatístico:**
   ```python
   from scipy import stats
   ```
   - `scipy.stats` reúne distribuições de probabilidade e testes estatísticos prontos, incluindo o teste $t$ de Student.

2. **Definição da amostra, da hipótese nula e de $\alpha$:**
   ```python
   dados_da_amostra = [69, 71, 70, 68, 72, 71, 69, 70, 71, 68]
   media_hipotese = 70
   alfa = 0.05
   ```
   - `dados_da_amostra`: lista com os $10$ pesos observados.
   - `media_hipotese`: valor $\mu_0 = 70$ testado sob $H_0$.
   - `alfa`: nível de significância ($\alpha = 0{,}05$) usado como referência para interpretar o resultado.

3. **Execução do teste $t$ bicaudal para uma amostra:**
   ```python
   t_stat, p_valor = stats.ttest_1samp(dados_da_amostra, media_hipotese)
   ```
   - `stats.ttest_1samp(a, popmean)` executa o teste $t$ de uma amostra comparando a média de `a` com `popmean`.
   - Por padrão, o parâmetro `alternative='two-sided'` já configura o **teste bicaudal** ($H_1: \mu \neq \mu_0$).
   - A função retorna uma tupla com a estatística calculada (`t_stat` $\approx -0{,}2308$) e o valor-p (`p_valor` $\approx 0{,}8227$).

4. **Exibição do resultado:**
   ```python
   print(f"p_valor = {p_valor:.4f}")
   ```
   - Formata o $p$-valor com quatro casas decimais, imprimindo `p_valor = 0.8227`.

---

### Como executar

```powershell
pip install scipy
python testedehipótese.py
```

Saída esperada:

```text
p_valor = 0.8227
```

---

### Referências (ABNT)

- BUSSAB, Wilton de Oliveira; MORETTIN, Pedro Alberto. **Estatística Básica**. 9. ed. São Paulo: Saraiva, 2017.
  - *Referência brasileira clássica sobre inferência estatística, distribuição $t$ de Student, testes de hipóteses e interpretação do $p$-valor.*

- MONTGOMERY, Douglas C.; RUNGER, George C. **Estatística Aplicada e Probabilidade para Engenheiros**. 6. ed. Rio de Janeiro: LTC, 2016.
  - *Aborda testes de hipóteses para uma amostra, erro tipo I/II, regiões críticas e cálculo de valor-$p$.*

- STUDENT [GOSSET, William Sealy]. The Probable Error of a Mean. **Biometrika**, v. 6, n. 1, p. 1–25, 1908. DOI: https://doi.org/10.1093/biomet/6.1.1.
  - *Artigo histórico que introduziu a distribuição $t$ para inferência sobre médias em amostras pequenas.*

- TRIOLA, Mario F. **Introdução à Estatística**. 12. ed. Rio de Janeiro: LTC, 2017.
  - *Apresenta de forma didática a formulação de $H_0$/$H_1$, testes bicaudais e a regra de decisão pelo $p$-valor.*

- VIRTANEN, Pauli et al. SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. **Nature Methods**, v. 17, p. 261–272, 2020. DOI: https://doi.org/10.1038/s41592-019-0686-2.
  - *Artigo oficial da biblioteca SciPy, que fornece o módulo `scipy.stats` e a função `ttest_1samp` utilizada no código.*
