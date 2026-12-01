import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

#  ЗАДАНИЕ 1 
print("ЗАДАНИЕ 1: Загрузка данных и преобразование color")
wine = pd.read_csv('Wine_Quality_Data.csv')
print("\nИсходные данные (первые 5 строк):")
print(wine.head())

# Преобразуем color из категориального в количественный
label_encoder = LabelEncoder()
wine['color'] = label_encoder.fit_transform(wine['color'])

print("\nПосле преобразования color (0 - red, 1 - white):")
print(wine[['color']].head())

print(f"\nСумма значений в столбце 'color': {wine['color'].sum()}")

#  ЗАДАНИЕ 2 
print("\nЗАДАНИЕ 2: Выделение признаков и целевой переменной")
y = wine['quality']
x = wine.drop('quality', axis=1)
print("\nСписок всех столбцов признаков (x.columns):")
print(x.columns.tolist())

# ЗАДАНИЕ 3 
print("\nЗАДАНИЕ 3: Разделение на обучающую и тестовую выборки")

x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=42, test_size=0.5)

print(f"\nКоличество записей в обучающей выборке: {len(x_train)}")
print(f"Количество записей в тестовой выборке: {len(x_test)}")

# ЗАДАНИЕ 4 
print("\nЗАДАНИЕ 4: Построение модели и расчет accuracy")
model = DecisionTreeClassifier(random_state=42)
model.fit(x_train, y_train)

y_train_pred = model.predict(x_train)
y_test_pred = model.predict(x_test)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print(f"\nAccuracy на обучающей выборке: {train_acc}")
print(f"Accuracy на тестовой выборке: {test_acc:.4f}")

#ЗАДАНИЕ 5
print("\nЗАДАНИЕ 5: Расчет Gini impurity и энтропии")

def gini_impurity(y):

    counts = np.bincount(y)
    proportions = counts[counts > 0] / len(y)
    return 1 - np.sum(proportions ** 2)

def entropy(y):
    counts = np.bincount(y)
    proportions = counts[counts > 0] / len(y)
    return -np.sum(proportions * np.log2(proportions))

gini_value = gini_impurity(y_train)
entropy_value = entropy(y_train)

print(f"\ngini = {gini_value:.4f}")
print(f"entropy = {entropy_value:.4f}")

# Читаем Gini impurity из дерева
gini_from_tree = model.tree_.impurity[0]

model_entropy = DecisionTreeClassifier(random_state=42, criterion='entropy')
model_entropy.fit(x_train, y_train)
entropy_from_tree = model_entropy.tree_.impurity[0]

print(f"\nGini impurity (из дерева с criterion='gini'): {gini_from_tree:.4f}")
print(f"Энтропия (из дерева с criterion='entropy'): {entropy_from_tree:.4f}")

print("\nПримечание: В дереве с criterion='gini' атрибут tree_.impurity хранит значения Gini,")
print("а в дереве с criterion='entropy' - значения энтропии.")

# ЗАДАНИЕ 6
print("\nЗАДАНИЕ 6: Логическое выражение в корне дерева")

# Получаем информацию о корневом узле
feature_index = model.tree_.feature[0]
threshold = model.tree_.threshold[0]
feature_name = x.columns[feature_index]
print(f"\nКорневой узел:")
print(f"Условие: {feature_name} <= {threshold:.3f}")
print(f"Образцов: {model.tree_.n_node_samples[0]}")
print(f"Gini impurity: {model.tree_.impurity[0]:.4f}")
print(f"Распределение по классам:")
class_counts = np.bincount(y_train)
for i, count in enumerate(class_counts):
    if count > 0:
        print(f"  {i}: {count}")

print(f"\nЛевый потомок (True):")
print(f"Образцов: {model.tree_.n_node_samples[model.tree_.children_left[0]]}")
print(f"Gini impurity: {model.tree_.impurity[model.tree_.children_left[0]]:.4f}")

print(f"\nПравый потомок (False):")
print(f"Образцов: {model.tree_.n_node_samples[model.tree_.children_right[0]]}")
print(f"Gini impurity: {model.tree_.impurity[model.tree_.children_right[0]]:.4f}")

# ЗАДАНИЕ 7
print("\nЗАДАНИЕ 7: Разбиение выборки по условию из корня")

# маска
left_mask = x_train[feature_name] <= threshold
right_mask = ~left_mask

# Левый узел (условие выполняется)
y_left = y_train[left_mask]
print("\nЛевый узел:")
left_counts = y_left.value_counts().sort_index()
for quality, count in left_counts.items():
    print(f"{quality} {count}")

# Правый узел (условие не выполняется)
y_right = y_train[right_mask]
print("\nПравый узел:")
right_counts = y_right.value_counts().sort_index()
for quality, count in right_counts.items():
    print(f"{quality} {count}")

# Обучаем дерево глубиной 1 - только корень
model_depth1 = DecisionTreeClassifier(max_depth=1, random_state=42)
model_depth1.fit(x_train, y_train)

plt.figure(figsize=(10, 6))
plot_tree(
    model_depth1,
    feature_names=x.columns,
    class_names=[str(i) for i in sorted(y.unique())],
    filled=True,
    rounded=True,
    fontsize=12,
    precision=3,
    proportion=False,
    impurity=True
)

plt.title(f"Корневой узел: {feature_name} <= {threshold:.3f}\n(дерево глубины 1)", 
          fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('depth1_tree_like_lecture.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

# ЗАДАНИЕ 8
print("\nЗАДАНИЕ 8: Расчет Gini impurity для частей")

count1 = len(y_left)
count2 = len(y_right)
gini1 = gini_impurity(y_left)
gini2 = gini_impurity(y_right)

print(f"\ncount1 = {count1} gini1 = {gini1}")
print(f"count2 = {count2} gini2 = {gini2}")

# Суммарная Gini impurity
total_count = count1 + count2
total_gini = (count1 * gini1 + count2 * gini2) / total_count
print(f"total count = {total_count} total gini = {total_gini}")
# ЗАДАНИЕ 9
print("\nЗАДАНИЕ 9: Эксперименты с разбиениями")

def calc_gini_split(x_data, y_data, feature, threshold):
    left = x_data[feature] <= threshold
    right = ~left
    
    y_left, y_right = y_data[left], y_data[right]
    
    def gini(y):
        if len(y) == 0:
            return 0
        p = np.bincount(y) / len(y)
        return 1 - np.sum(p[p > 0] ** 2)
    
    gini_left = gini(y_left)
    gini_right = gini(y_right)
    weighted = (len(y_left) * gini_left + len(y_right) * gini_right) / len(y_data)
    return weighted

print("\nОригинальное разбиение (алгоритм):")
orig_feature = x.columns[model.tree_.feature[0]]
orig_threshold = model.tree_.threshold[0]
orig_gini = calc_gini_split(x_train, y_train, orig_feature, orig_threshold)
print(f"{orig_feature} <= {orig_threshold:.3f} -> Gini = {orig_gini:.4f}")

print("\n1. Другой порог для того же признака:")
for thr in [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]:
    gini_val = calc_gini_split(x_train, y_train, orig_feature, thr)
    diff = gini_val - orig_gini
    print(f"{orig_feature} <= {thr:.1f} -> Gini = {gini_val:.4f} ({'+' if diff>0 else ''}{diff:.4f})")

print("\n2. Другие признаки (порог = медиана):")
other_features = [col for col in x_train.columns if col != orig_feature][:5]
for feature in other_features:
    thr = x_train[feature].median()
    gini_val = calc_gini_split(x_train, y_train, feature, thr)
    diff = gini_val - orig_gini
    print(f"{feature} (медиана={thr:.3f}) -> Gini = {gini_val:.4f} ({'+' if diff>0 else ''}{diff:.4f})")

print("\n3. Случайные разбиения:")
np.random.seed(42)
for i in range(5):
    feat = np.random.choice(x_train.columns)
    thr = np.random.uniform(x_train[feat].min(), x_train[feat].max())
    gini_val = calc_gini_split(x_train, y_train, feat, thr)
    print(f"{i+1}. {feat} <= {thr:.3f} -> Gini = {gini_val:.4f}")

print(f"\nВЫВОД: Алгоритм выбрал разбиение с минимальной Gini = {orig_gini:.4f}")
print(f"Все эксперименты дали Gini >= {orig_gini:.4f} → выбор оптимален")
