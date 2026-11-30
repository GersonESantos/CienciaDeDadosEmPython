from scipy import stats

# Dados da amostra
dados_da_amostra = [69, 71, 70, 68, 72, 71, 69, 70, 71, 68]
media_hipotese = 70

# Nível de significância
alfa = 0.05

# Execução do teste t de uma amostra
t_stat, p_valor = stats.ttest_1samp(dados_da_amostra, media_hipotese)

print(f"p_valor = {p_valor:.4f}")