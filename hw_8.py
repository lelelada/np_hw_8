import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.metrics import accuracy_score

# --- Крок 1: Завантаження даних ---
print("1. Завантаження даних Iris.")
iris = load_iris()
X = iris.data
y = iris.target
num_classes = len(np.unique(y))
print(f"Кількість ознак: {X.shape[1]}, Кількість класів: {num_classes}")
print("-" * 50)

# --- Крок 2: Розподіл даних ---
# Використовуємо random_state для відтворюваності результатів
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print(f"Розмір навчальної вибірки: {X_train.shape}")
print(f"Розмір тестової вибірки: {X_test.shape}")
print("-" * 50)

# --- Реалізація QDA вручну ---

# Словники для зберігання параметрів
means = {}          # Середні значення ознак для кожного класу (вектор mu_k)
covariances = {}    # Матриці коваріації для кожного класу (Sigma_k)
inv_covariances = {} # Обернені матриці коваріації
priors = {}         # Апріорні ймовірності (P(Y=k))

# --- Крок 3, 4, 5, 6: Обчислення параметрів класів ---
for k in range(num_classes):
    # 3. Вибірка ознак для k-го класу
    X_k = X_train[y_train == k]

    # 4. Обчислення середнього значення (вектор)
    means[k] = np.mean(X_k, axis=0)

    # 4. Обчислення коваріаційної матриці Sigma_k
    # np.cov вимагає, щоб ознаки були стовпцями, тому транспонуємо X_k
    covariances[k] = np.cov(X_k, rowvar=False)

    # 5. Обчислення оберненої матриці коваріації
    # Додаємо невелике значення (регуляризація) до діагоналі, щоб уникнути сингулярності
    epsilon = 1e-6
    inv_covariances[k] = np.linalg.inv(covariances[k] + epsilon * np.identity(X.shape[1]))

    # 6. Обчислення апріорної ймовірності P(Y=k)
    priors[k] = len(X_k) / len(X_train)

    print(f"Клас {k}: Апріорна ймовірність: {priors[k]:.3f}")

print("-" * 50)

# --- Крок 7: Функція дискримінантної функції QDA ---

def discriminant_function_qda(x, k, means, inv_covariances, priors, covariances):
    """
    Обчислює дискримінантну функцію QDA для одного вектора x.

    g_k(x) = ln(P(Y=k)) - 0.5 * ln(|Sigma_k|) - 0.5 * (x - mu_k)^T * Sigma_k^{-1} * (x - mu_k)
    """
    mu_k = means[k]
    Sigma_inv_k = inv_covariances[k]
    Sigma_k = covariances[k]
    P_k = priors[k]

    # 1. Логарифм апріорної ймовірності
    term1 = np.log(P_k)

    # 2. Логарифм детермінанта коваріаційної матриці
    # np.linalg.slogdet повертає (знак, логарифм детермінанта)
    _, log_det_Sigma_k = np.linalg.slogdet(Sigma_k)
    term2 = -0.5 * log_det_Sigma_k

    # 3. Квадратична форма (Махаланобіса)
    diff = x - mu_k
    # (x - mu_k)^T * Sigma_k^{-1} * (x - mu_k)
    term3 = -0.5 * diff.T @ Sigma_inv_k @ diff

    g_k = term1 + term2 + term3
    return g_k

# --- Крок 8: Функція прогнозування для всієї матриці ---

def predict_qda(X_test, means, inv_covariances, priors, covariances, num_classes):
    """
    Обчислює дискримінантні функції та ймовірності для всієї тестової вибірки.
    """
    N_test = X_test.shape[0]
    # Матриця, що зберігає g_k(x) для кожного з N_test зразків і num_classes класів
    discriminant_scores = np.zeros((N_test, num_classes))

    for k in range(num_classes):
        for i in range(N_test):
            # Обчислюємо дискримінантну функцію для кожного зразка і класу
            discriminant_scores[i, k] = discriminant_function_qda(
                X_test[i], k, means, inv_covariances, priors, covariances
            )

    # Прогнозований клас - це клас з максимальним значенням дискримінантної функції
    y_pred = np.argmax(discriminant_scores, axis=1)

    # Обчислення ймовірностей приналежності (softmax від g_k(x))
    # Використовуємо стандартну функцію np.exp(x) / np.sum(np.exp(x))
    # Але для чисельної стійкості використовуємо логарифм-суми-експонент (LogSumExp) або np.exp() зсунутий на max(g_k)
    
    # Нормалізація для чисельної стійкості (віднімаємо максимальний бал у рядку)
    max_scores = np.max(discriminant_scores, axis=1, keepdims=True)
    exp_scores = np.exp(discriminant_scores - max_scores)
    
    # Ймовірності: exp(g_k) / sum(exp(g_j))
    probabilities = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    return y_pred, probabilities

# Виконання прогнозування власною функцією
y_pred_manual, proba_manual = predict_qda(
    X_test, means, inv_covariances, priors, covariances, num_classes
)

# --- Порівняння результатів ---

# 9. Прогнозування за допомогою sklearn QDA
print("9. Прогнозування за допомогою sklearn QuadraticDiscriminantAnalysis()")
qda_model = QuadraticDiscriminantAnalysis()
qda_model.fit(X_train, y_train)
y_pred_sklearn = qda_model.predict(X_test)

# Обчислення точності
accuracy_manual = accuracy_score(y_test, y_pred_manual)
accuracy_sklearn = accuracy_score(y_test, y_pred_sklearn)

print(f"Точність (Власна реалізація QDA): {accuracy_manual:.4f}")
print(f"Точність (sklearn QDA): {accuracy_sklearn:.4f}")
print("-" * 50)

# 10. Висновок про ступінь схожості
comparison = (y_pred_manual == y_pred_sklearn)
match_percentage = np.mean(comparison) * 100

print("10. Висновок")
print(f"Кількість збігів прогнозів: {np.sum(comparison)} з {len(y_test)}")
print(f"Відсоток збігу прогнозів: {match_percentage:.2f}%")

if match_percentage > 95:
    print("-> Високий ступінь схожості. Обидві моделі дали практично ідентичні результати.")
else:
    print("-> Існує невелика різниця. Це може бути спричинено різними методами регуляризації або округленням при обчисленні детермінантів та обернених матриць.")

# Додаткова перевірка: порівняння параметрів
# print("\nПорівняння середніх значень (sklearn vs manual):")
# for k in range(num_classes):
#     print(f"Клас {k} Mean Diff: {np.max(np.abs(qda_model.means_[k] - means[k])):.6e}")