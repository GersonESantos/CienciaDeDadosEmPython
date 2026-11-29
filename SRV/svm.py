from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Gera dados de exemplo (substitua pelos seus dados reais)
X, y = make_classification(n_samples=200, n_features=4, random_state=42)

# Divide os dados em conjuntos de treino e teste
X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Cria um pipeline que padroniza os dados e treina a SVM com kernel RBF
modelo_svm = make_pipeline(
    StandardScaler(),
    SVC(kernel='rbf', C=1.0, gamma='scale')
)

# Treinamento com dados rotulados (X_treino, y_treino)
modelo_svm.fit(X_treino, y_treino)

# Predição para novos clientes
previsoes = modelo_svm.predict(X_teste)
print("Previsões:", previsoes)
print(f"Acurácia: {modelo_svm.score(X_teste, y_teste):.2%}")
