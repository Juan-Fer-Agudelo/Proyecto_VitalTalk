from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pickle
import pandas as pd

# Cargar dataset
df = pd.read_csv("heart.csv")

# Separar características y objetivo
X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

# Definir columnas categóricas y numéricas
categorical_features = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
numerical_features = ['Age', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'Oldpeak']

# Crear preprocesador
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# Crear pipeline con preprocesador y modelo Random Forest
# Usaremos parámetros que suelen dar buenos resultados
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

# Dividir en entrenamiento y prueba para evaluar
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Entrenar modelo con el set de entrenamiento
rf_pipeline.fit(X_train, y_train)

# Evaluar
accuracy = rf_pipeline.score(X_test, y_test)
print("\n" + "="*30)
print(f"PRECISION_INICIAL: {accuracy:.4f}")
print("="*30 + "\n")

# Si no alcanzamos el 88%, podemos intentar un pequeño ajuste o búsqueda
if accuracy < 0.88:
    print("Ajustando hiperparámetros para mejorar la precisión...")
    param_grid = {
        'classifier__n_estimators': [100, 200, 300],
        'classifier__max_depth': [None, 10, 20],
        'classifier__min_samples_split': [2, 5, 10],
        'classifier__min_samples_leaf': [1, 2, 4]
    }
    grid_search = GridSearchCV(rf_pipeline, param_grid, cv=5, n_jobs=-1, scoring='accuracy')
    grid_search.fit(X_train, y_train)
    rf_pipeline = grid_search.best_estimator_
    accuracy = rf_pipeline.score(X_test, y_test)
    print("\n" + "="*30)
    print(f"PRECISION_FINAL: {accuracy:.4f}")
    print("="*30 + "\n")

# Re-entrenar con todos los datos para el modelo final si se cumple el objetivo
if accuracy >= 0.88:
    print("Objetivo de precisión cumplido (>88%). Guardando modelo final...")
    rf_pipeline.fit(X, y)
    with open("heart_disease_model.pkl", "wb") as f:
        pickle.dump(rf_pipeline, f)
    with open("accuracy_result.txt", "w") as f:
        f.write(f"SUCCESS: {accuracy:.4f}")
    print("Modelo de Random Forest guardado correctamente.")
else:
    print("Advertencia: No se alcanzó el 88% de precisión en el set de prueba.")
    with open("accuracy_result.txt", "w") as f:
        f.write(f"FAILURE: {accuracy:.4f}")
    # Aun así lo guardamos como el mejor esfuerzo
    rf_pipeline.fit(X, y)
    with open("heart_disease_model.pkl", "wb") as f:
        pickle.dump(rf_pipeline, f)
