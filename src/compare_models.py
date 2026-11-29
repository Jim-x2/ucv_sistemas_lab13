
import time
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# 1. CARGAR Y PREPARAR EL DATASET
# ==========================================

df = pd.read_csv("data/customer_churn.csv")

print("Dataset cargado correctamente")
print("Dimensiones iniciales:", df.shape)

# Eliminar identificador del cliente
df = df.drop(columns=["customerID"])

# Convertir TotalCharges a formato numérico
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Eliminar registros incompletos
df = df.dropna()

# Separar variables predictoras y objetivo
X = df.drop("Churn", axis=1)
y = df["Churn"].map({"No": 0, "Yes": 1})

# Codificar variables categóricas
X = pd.get_dummies(X, drop_first=True, dtype=int)

print("Dimensiones después de la limpieza:", X.shape)


# ==========================================
# 2. DIVIDIR LOS DATOS
# ==========================================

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


# ==========================================
# 3. NORMALIZAR LOS DATOS
# ==========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# ==========================================
# 4. DEFINIR LAS ARQUITECTURAS
# ==========================================

architectures = [
    (8,),
    (16, 8),
    (32, 16, 8)
]

results = []


# ==========================================
# 5. ENTRENAR Y EVALUAR LOS MODELOS
# ==========================================

for architecture in architectures:

    print("\n" + "=" * 45)
    print("ENTRENANDO ARQUITECTURA:", architecture)
    print("=" * 45)

    model = MLPClassifier(
        hidden_layer_sizes=architecture,
        activation="relu",
        max_iter=500,
        random_state=42
    )

    # Medir tiempo de entrenamiento
    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    # Realizar predicciones
    predictions = model.predict(X_test)

    # Calcular métricas
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    # Matriz de confusión
    matrix = confusion_matrix(y_test, predictions)

    # Mostrar resultados individuales
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"Tiempo:    {training_time:.4f} segundos")

    print("\nMatriz de confusión:")
    print(matrix)

    print("\nReporte de clasificación:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["No abandona", "Abandona"],
            zero_division=0
        )
    )

    # Guardar resultados
    results.append({
        "Arquitectura": str(architecture),
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1-score": round(f1, 4),
        "Tiempo (segundos)": round(training_time, 4),
        "Neuronas ocultas": sum(architecture)
    })


# ==========================================
# 6. COMPARACIÓN FINAL
# ==========================================

results_df = pd.DataFrame(results)

print("\n")
print("=" * 75)
print("COMPARACIÓN FINAL DE ARQUITECTURAS MLP")
print("=" * 75)

print(results_df.to_string(index=False))

# Identificar el modelo con mayor Accuracy
best_model = results_df.loc[
    results_df["Accuracy"].idxmax()
]

print("\nMEJOR ARQUITECTURA SEGÚN ACCURACY:")
print("Arquitectura:", best_model["Arquitectura"])
print("Accuracy:", best_model["Accuracy"])
print("Tiempo:", best_model["Tiempo (segundos)"], "segundos")

# Exportar resultados a CSV
results_df.to_csv(
    "data/resultados_comparacion_mlp.csv",
    index=False
)

print("\nResultados guardados en:")
print("data/resultados_comparacion_mlp.csv")
