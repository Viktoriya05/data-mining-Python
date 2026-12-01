import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# ЗАДАНИЕ 1
print("ЗАДАНИЕ 1: Загрузка данных и преобразование color")
wine = pd.read_csv('Wine_Quality_Data.csv')
print("\nПервые 5 строк исходных данных:")
print(wine.head())

label_encoder = LabelEncoder()
wine['color'] = label_encoder.fit_transform(wine['color'])

print(f"\nСумма значений в столбце 'color': {wine['color'].sum()}")

# ЗАДАНИЕ 2 
print("ЗАДАНИЕ 2: Выделение признаков и целевой переменной")
# Целевая переменная - качество вина
y = wine['quality']
# Признаки - все остальные столбцы
x = wine.drop('quality', axis=1)

print("\nСписок столбцов признаков:")
print(x.columns.tolist())
print()

# ЗАДАНИЕ 3 
print("ЗАДАНИЕ 3: Разделение на обучающую и тестовую выборки")

x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=42, test_size=0.5)

print(f"\nКоличество записей в обучающей выборке: {len(x_train)}")
print(f"Количество записей в тестовой выборке: {len(x_test)}")

# ЗАДАНИЕ 4 
print("ЗАДАНИЕ 4: Построение модели и расчет accuracy")

model = DecisionTreeClassifier(random_state=42)
model.fit(x_train, y_train)

y_train_pred_builtin = model.predict(x_train)
y_test_pred_builtin = model.predict(x_test)

train_acc_builtin = accuracy_score(y_train, y_train_pred_builtin)
test_acc_builtin = accuracy_score(y_test, y_test_pred_builtin)

print(f"\nAccuracy на обучающей выборке (встроенный метод): {train_acc_builtin}")
print(f"Accuracy на тестовой выборке (встроенный метод): {test_acc_builtin:.4f}")

# ЗАДАНИЕ 5: Визуализация дерева 
print("ЗАДАНИЕ 5: Визуализация двоичного решающего дерева")

plt.figure(figsize=(16, 10))

plot_tree(
    model, 
    feature_names=x.columns,
    class_names=[str(i) for i in sorted(y.unique())],
    filled=True,
    rounded=True,
    fontsize=10,
    precision=3,
    max_depth=3 
)

plt.title("Двоичное решающее дерево (глубина 3)", 
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('decision_tree_depth3.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

# Вывод информации о структуре дерева
print("Информация о структуре дерева из объекта tree_:")
print(f"  - Количество узлов: {model.tree_.node_count}")
print(f"  - Количество листьев: {(model.tree_.children_left == model.tree_.children_right).sum()}")
print(f"  - Максимальная глубина: {model.tree_.max_depth}")
print(f"  - Количество признаков: {model.tree_.n_features}")

# Информация о корневом узле
print("\nКорневой узел:")
print(f"  - Признак: {x.columns[model.tree_.feature[0]]}")
print(f"  - Порог: {model.tree_.threshold[0]:.3f}")
print(f"  - Gini impurity: {model.tree_.impurity[0]:.6f}")
print(f"  - Количество образцов: {model.tree_.n_node_samples[0]}")
print(f"  - Распределение по классам: {model.tree_.value[0][0].astype(int)}")

# ЗАДАНИЕ 6: Реализация собственного метода predict
print("ЗАДАНИЕ 6: Реализация собственного метода predict")

def my_predict(model, X):
    X_array = X.values if isinstance(X, pd.DataFrame) else np.array(X)
    tree = model.tree_
    preds = []
    
    for row in X_array:
        node = 0
        while tree.children_left[node] != tree.children_right[node]:
            node = tree.children_left[node] if row[tree.feature[node]] <= tree.threshold[node] else tree.children_right[node]
        preds.append(model.classes_[np.argmax(tree.value[node][0])])
    
    return np.array(preds)
print("\nПроверка на обучающей выборке:")
y_train_pred_my = my_predict(model, x_train)
train_acc_my = accuracy_score(y_train, y_train_pred_my)

print(f"  - Своя реализация: {train_acc_my:.4f}")
print(f"  - Встроенный метод: {train_acc_builtin:.4f}")
print(f"  - Совпадают? {np.array_equal(y_train_pred_builtin, y_train_pred_my)}")

print("\nПроверка на тестовой выборке:")
y_test_pred_my = my_predict(model, x_test)
test_acc_my = accuracy_score(y_test, y_test_pred_my)

print(f"  - Своя реализация: {test_acc_my:.4f}")
print(f"  - Встроенный метод: {test_acc_builtin:.4f}")
print(f"  - Совпадают? {np.array_equal(y_test_pred_builtin, y_test_pred_my)}")
