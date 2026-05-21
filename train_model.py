from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
import pickle

# Cargar dataset
data = load_breast_cancer()

X = data.data
y = data.target

# Crear modelo
model = LogisticRegression(max_iter=10000)

# Entrenar modelo
model.fit(X, y)

# Guardar modelo
with open("breast_cancer.pkl", "wb") as f:
    pickle.dump(model, f)
    print("Modelo guardado correctamente")