from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Cria um pipeline que padroniza os dados e treina a SVM com kernel RBF
modelo_svm = make_pipeline(
    StandardScaler(),
    SVC(kernel='rbf', C=1.0, gamma='scale')
)

# Treinamento com dados rotulados (X_treino, y_treino)
modelo_svm.fit(X_treino, y_treino)

# Predição para novos clientes
previsoes = modelo_svm.predict(X_teste)