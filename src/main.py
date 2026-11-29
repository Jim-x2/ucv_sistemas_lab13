
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.data_loader import load_dataset
from src.model import build_model
from src.evaluate import evaluate


# 1. Cargar el dataset
df = load_dataset("data/customer_churn.csv")

print("Dataset cargado correctamente")
print("Dimensiones iniciales:", df.shape)

# 2. Limpiar datos
df = df.dropna()

# 3. Codificar variables categóricas
encoder = LabelEncoder()

for column in df.select_dtypes(include="object").columns:
    df[column] = encoder.fit_transform(df[column])

# 4. Separar variables predictoras y objetivo
X = df.drop("Churn", axis=1)
y = df["Churn"]

# 5. Dividir datos de entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("\nDatos divididos correctamente")
print("Entrenamiento:", X_train.shape)
print("Prueba:", X_test.shape)

# 6. Crear y entrenar el modelo MLP
model = build_model()

print("\nEntrenando modelo MLP...")
model.fit(X_train, y_train)

# 7. Evaluar el modelo
accuracy = evaluate(model, X_test, y_test)

print("\n========== RESULTADOS ==========")
print(f"Accuracy: {accuracy:.4f}")
print("Porcentaje de exactitud:", round(accuracy * 100, 2), "%")
