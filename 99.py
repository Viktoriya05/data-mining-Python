import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.inspection import DecisionBoundaryDisplay
from matplotlib.colors import ListedColormap
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score


print ("\n 1")
data = pd.read_csv('Wine_Quality_Data.csv')

red_wine = data[data['color'] == 'red']
print(f"Количество записей красного вина: {len(red_wine)}")

train = red_wine.sample(frac=0.5, random_state=42)
test = red_wine.drop(train.index)

print ("\n 2")
train_count = len(train[train['quality'] > 5])
test_count = len(test[test['quality'] > 5])
print(f"Обучающая выборка с quality > 5: {train_count}")
print(f"Тестовая выборка с quality > 5: {test_count}")

# Создание массивов признаков и меток
print ("\n 3")
train_x = train[['volatile_acidity', 'alcohol']].values
test_x = test[['volatile_acidity', 'alcohol']].values

train_y = (train['quality'] > 5).values
test_y = (test['quality'] > 5).values

# Вывод первых трех элементов
print("Первые три элемента train_x:")
print(train_x[:3])
print("Первые три элемента test_x:")
print(test_x[:3])
print("Первые три элемента train_y:")
print(train_y[:3])
print("Первые три элемента test_y:")
print(test_y[:3])

fig, subplots = plt.subplots(3, 2, figsize=(15, 20))
subplots = subplots.flatten()

# 4 Цикл по различным значениям k
print ("\n 4")
k_values = [1, 5, 10, 20, 30, 50]
accuracies = []

for i, k_neighbors in enumerate(k_values):
    # Создание и обучение модели
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k_neighbors)
    )
    model.fit(train_x, train_y)
    
    # Предсказание и оценка точности
    predictions = model.predict(test_x)
    accuracy = accuracy_score(test_y, predictions)
    accuracies.append(accuracy)
    print(f"k = {k_neighbors} accuracy = {accuracy}")
    
    # Построение графика области классификации
    ax = subplots[i]
    DecisionBoundaryDisplay.from_estimator(
        model, test_x,
        response_method="predict",
        grid_resolution=200,
        cmap=ListedColormap(['cyan', 'cornflowerblue']),
        ax=ax
    )
    
    # Отображение точек тестовой выборки
    ax.scatter(test_x[:, 0], test_x[:, 1], c=test_y, 
               s=2, cmap=ListedColormap(['red', 'green']))
    ax.set_title(f'k = {k_neighbors} (Accuracy: {accuracy:.3f})')
    ax.set_xlabel('Volatile Acidity')
    ax.set_ylabel('Alcohol')

plt.tight_layout()
plt.show()

print("\n 6 ОПТИМИЗАЦИЯ С ДОПОЛНИТЕЛЬНЫМИ ПРИЗНАКАМИ")

# 1. Модель с тремя признаками
additional_features = ['volatile_acidity', 'alcohol', 'sulphates']
print(f"\nМодель с признаками: {additional_features}")

train_x_3f = train[additional_features].values
test_x_3f = test[additional_features].values

best_k = k_values[np.argmax(accuracies)]  # Используем лучшее k из предыдущего эксперимента

model_3f = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=best_k)
)
model_3f.fit(train_x_3f, train_y)
predictions_3f = model_3f.predict(test_x_3f)
accuracy_3f = accuracy_score(test_y, predictions_3f)
print(f"Точность с 3 признаками (k={best_k}): {accuracy_3f:.4f}")

# 2. Модель с четырьмя признаками
additional_features_4 = ['volatile_acidity', 'alcohol', 'sulphates', 'citric_acid']
print(f"\n Модель с признаками: {additional_features_4}")

train_x_4f = train[additional_features_4].values
test_x_4f = test[additional_features_4].values

model_4f = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=best_k)
)
model_4f.fit(train_x_4f, train_y)
predictions_4f = model_4f.predict(test_x_4f)
accuracy_4f = accuracy_score(test_y, predictions_4f)
print(f"Точность с 4 признаками (k={best_k}): {accuracy_4f:.4f}")

# 3. Поиск лучшей комбинации признаков с использованием GridSearchCV
print("\n Поиск лучшей комбинации признаков:")

# Все доступные признаки (исключая качество и цвет)
all_features = ['fixed_acidity', 'volatile_acidity', 'citric_acid', 'residual_sugar',
                'chlorides', 'free_sulfur_dioxide', 'total_sulfur_dioxide', 'density',
                'pH', 'sulphates', 'alcohol']

# Поиск лучшего k для полного набора признаков
train_x_full = train[all_features].values
test_x_full = test[all_features].values

# Используем GridSearch для поиска оптимального k
param_grid = {'kneighborsclassifier__n_neighbors': [1, 5, 10, 20, 30, 50]}
model_full = make_pipeline(StandardScaler(), KNeighborsClassifier())
grid_search = GridSearchCV(model_full, param_grid, cv=5, scoring='accuracy')
grid_search.fit(train_x_full, train_y)

print(f"Лучшие параметры: {grid_search.best_params_}")
print(f"Лучшая точность на кросс-валидации: {grid_search.best_score_:.4f}")

# Оценка на тестовой выборке
best_model_full = grid_search.best_estimator_
predictions_full = best_model_full.predict(test_x_full)
accuracy_full = accuracy_score(test_y, predictions_full)
print(f"Точность на тестовой выборке с полным набором признаков: {accuracy_full:.4f}")

# Сравнение результатов
print("СРАВНЕНИЕ РЕЗУЛЬТАТОВ")
print(f"Исходная модель (2 признака): {max(accuracies):.4f}")
print(f"Модель с 3 признаками: {accuracy_3f:.4f}")
print(f"Модель с 4 признаками: {accuracy_4f:.4f}")
print(f"Модель со всеми признаками: {accuracy_full:.4f}")

# Анализ улучшения
improvement_3f = accuracy_3f - max(accuracies)
improvement_4f = accuracy_4f - max(accuracies)
improvement_full = accuracy_full - max(accuracies)

print(f"\nУлучшение с 3 признаками: {improvement_3f:+.4f}")
print(f"Улучшение с 4 признаками: {improvement_4f:+.4f}")
print(f"Улучшение со всеми признаками: {improvement_full:+.4f}")

if improvement_full > 0:
    print("\nИспользование большего количества признаков улучшает качество модели!")
    print(f"Лучший результат достигнут с {len(all_features)} признаками и k={grid_search.best_params_['kneighborsclassifier__n_neighbors']}")
else:
    print("\nИспользование дополнительных признаков не привело к значительному улучшению.")
    print("Возможно, исходные 2 признака являются наиболее информативными.")
