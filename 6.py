import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, log_loss
from sklearn.preprocessing import StandardScaler

# Задание 1: Загрузка и фильтрация данных
print("Задание 1")
df = pd.read_csv('Wine_Quality_Data.csv')
print(df.info())
print(df.head())
df_filtered = df[(df['total_sulfur_dioxide'] <= 300) & (df['volatile_acidity'] <= 1.4)]
print(f"\nКоличество записей после фильтрации: {len(df_filtered)}")

# Задание 1.2: Построение модели
print("\nЗадание 1.2")
# Целевой класс: красное вино 
X = df_filtered[['total_sulfur_dioxide', 'volatile_acidity']].values
y = (df_filtered['color'] == 'red').values.astype(int)

# Обучение логистической регрессии
model = LogisticRegression(random_state=42)
model.fit(X, y)

# Получение вероятностей
probabilities = model.predict_proba(X)[:, 1]
print(f"Вероятности отнесения к красному вину (первые 10):")
print(probabilities[:10])
print(f"\nРазмер вектора вероятностей: {len(probabilities)}")

# Задание 2: Функция для матрицы ошибок
print("\nЗадание 2")

def conf_matrix(y_true, y_pred):
    """
    Построение матрицы ошибок бинарной классификации
    Возвращает матрицу [[TN, FP], [FN, TP]]
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    
    return np.array([[TN, FP], [FN, TP]])

thresholds = [0.25, 0.5, 0.75]

for thresh in thresholds:
    y_pred = (probabilities >= thresh).astype(int)
    cm = conf_matrix(y, y_pred)
    print(f"\nМатрица ошибок для порога {thresh} (собственная функция):")
    print(cm)
    
    cm_sklearn = confusion_matrix(y, y_pred)
    print(f"Матрица ошибок для порога {thresh} (sklearn):")
    print(cm_sklearn)

# Задание 3: Графики метрик
print("\nЗадание 3")

def calculate_metrics(cm):
    TN, FP, FN, TP = cm[0,0], cm[0,1], cm[1,0], cm[1,1]
    
    accuracy = (TP + TN) / (TP + TN + FP + FN)
    sensitivity = TP / (TP + FN) if (TP + FN) > 0 else 0  
    specificity = TN / (TN + FP) if (TN + FP) > 0 else 0 
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    
    return accuracy, sensitivity, specificity, precision # доля правильных ответов, чувствительность,...,точность

# Расчет метрик для разных порогов
threshold_range = np.arange(0.05, 1.0, 0.05)
accuracies = []
sensitivities = []
specificities = []
precisions = []

for thresh in threshold_range:
    y_pred = (probabilities >= thresh).astype(int)
    cm = conf_matrix(y, y_pred)
    acc, sens, spec, prec = calculate_metrics(cm)
    accuracies.append(acc)
    sensitivities.append(sens)
    specificities.append(spec)
    precisions.append(prec)

# Построение графиков
plt.figure(figsize=(12, 8))
plt.plot(threshold_range, accuracies, 'b-', label='Accuracy', linewidth=2)
plt.plot(threshold_range, sensitivities, 'r-', label='Sensitivity (Recall)', linewidth=2)
plt.plot(threshold_range, specificities, 'g-', label='Specificity', linewidth=2)
plt.plot(threshold_range, precisions, 'm-', label='Precision', linewidth=2)
plt.xlabel('Probability Threshold', fontsize=12)
plt.ylabel('Metric Value', fontsize=12)
plt.title('Classification Metrics vs Probability Threshold', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Задание 4: ROC-кривая(график, который показывает, насколько хорошо
#модель классификации различает два класса (красное vs белое вино) при всех возможных порогах)
print("\nЗадание 4")

# используя найденные значения специфичности и чувствительности
fpr = 1 - np.array(specificities)  # FPR false positive rate = 1 - specificity белые по ошибке красные
tpr = np.array(sensitivities)       # TPR true positive rate = sensitivity красные

# Сортируем 
sort_idx = np.argsort(fpr)
fpr_sorted = fpr[sort_idx]
tpr_sorted = tpr[sort_idx]

# Добавляем точки (0,0) и (1,1)
fpr_full = np.concatenate([[0], fpr_sorted, [1]])
tpr_full = np.concatenate([[0], tpr_sorted, [1]])

# используя библиотечную функцию
fpr_sklearn, tpr_sklearn, _ = roc_curve(y, probabilities)

# Построение ROC-кривых
plt.figure(figsize=(10, 8))
plt.plot(fpr_full, tpr_full, 'b-', linewidth=2, label='ROC curve (manual)')
plt.plot(fpr_sklearn, tpr_sklearn, 'r--', linewidth=2, label='ROC curve (sklearn)')
plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12)
plt.title('ROC Curve', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Задание 5: ROC-AUC площадь под кривой
#показывает качество модели
print("\nЗадание 5")

roc_auc = roc_auc_score(y, probabilities)
print(f"ROC-AUC значение: {roc_auc}")

print("Отличное качество классификации (AUC > 0.9)")

print(f"Модель отлично разделяет красные и белые вина, используя только два признака.")

# Задание 6: Модель с лучшими признаками
print("\nЗадание 6")

best_features = ['residual_sugar', 'total_sulfur_dioxide', 'density', 'alcohol']

X_best = df_filtered[best_features].values
y = (df_filtered['color'] == 'red').values.astype(int)

# Стандартизация
scaler = StandardScaler()
X_best_scaled = scaler.fit_transform(X_best)

# Обучение логистической регрессии
model_best = LogisticRegression(random_state=42, max_iter=1000)
model_best.fit(X_best_scaled, y)

# Получение вероятностей и метрик
probabilities_best = model_best.predict_proba(X_best_scaled)[:, 1]
roc_auc_best = roc_auc_score(y, probabilities_best)
log_loss_best = log_loss(y, probabilities_best)

print(f"Лучшие признаки: {best_features}")
print(f"ROC-AUC: {roc_auc_best:.6f}")
print(f"Log Loss: {log_loss_best:.6f}")
