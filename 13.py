import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 1. ЗАГРУЗКА ДАННЫХ
print("\n1")
wine = pd.read_csv('Wine_Quality_Data.csv')
le = LabelEncoder()
wine['color'] = le.fit_transform(wine['color'])
print(f"\nСумма значений в столбце color: {wine['color'].sum()}")
# 2. РАЗДЕЛЕНИЕ НА X И y
print("\n2")
y = wine['quality']
x = wine.drop('quality', axis=1)
print(f"\nСтолбцы в x: {list(x.columns)}")
# 3. РАЗБИЕНИЕ НА ОБУЧАЮЩУЮ И ТЕСТОВУЮ ВЫБОРКИ
print("\n3")
x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=42, test_size=0.5)

print(f"\nРазмер обучающей выборки: {len(x_train)}")
print(f"Размер тестовой выборки: {len(x_test)}")

# 4-7. ОБУЧЕНИЕ МОДЕЛИ С РАЗНЫМИ n_estimators
print("\n4-7")
n_estimators_list = [1, 5, 20, 50, 100, 200]
results = []

plt.figure(figsize=(15, 10))

for i, n_est in enumerate(n_estimators_list, 1):
    rf = RandomForestClassifier(n_estimators=n_est, random_state=42)
    rf.fit(x_train, y_train)
    
    y_train_pred = rf.predict(x_train)
    y_test_pred = rf.predict(x_test)
    
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    
    diff = y_test - y_test_pred
    
    deviation_gt_1 = np.sum(np.abs(diff) > 1)
    
    unique_diffs, counts = np.unique(diff, return_counts=True)
    
    print(f"\nn_estimators = {n_est}")
    print(f"train accuracy = {train_acc}")
    print(f"test accuracy = {test_acc}")
    print(f"deviation>1 : {deviation_gt_1}")
    
    results.append({
        'n_estimators': n_est,
        'train_acc': train_acc,
        'test_acc': test_acc,
        'deviation_gt_1': deviation_gt_1,
        'unique_diffs': unique_diffs,
        'counts': counts
    })
    
    plt.subplot(2, 3, i)
    plt.bar(unique_diffs, counts, color='steelblue', edgecolor='black')
    plt.title(f'n_estimators = {n_est}')
    plt.xlabel('Разность (y_test - y_pred)')
    plt.ylabel('Количество')
    plt.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.show()

# 8. ЭКСПЕРИМЕНТ: ОТКЛЮЧЕНИЕ BOOTSTRAP
print("\n 8. ЭКСПЕРИМЕНТ: bootstrap=False")

for n_est in [50, 100]:
    rf_no_boot = RandomForestClassifier(
        n_estimators=n_est, 
        random_state=42, 
        bootstrap=False
    )
    rf_no_boot.fit(x_train, y_train)
    
    y_train_pred_nb = rf_no_boot.predict(x_train)
    y_test_pred_nb = rf_no_boot.predict(x_test)
    
    train_acc_nb = accuracy_score(y_train, y_train_pred_nb)
    test_acc_nb = accuracy_score(y_test, y_test_pred_nb)
    
    print(f"\nn_estimators = {n_est}, bootstrap=False")
    print(f"train accuracy = {train_acc_nb}")
    print(f"test accuracy = {test_acc_nb}")

# 9. ЭКСПЕРИМЕНТ: ИЗМЕНЕНИЕ max_features
print("\n 9. ЭКСПЕРИМЕНТ: изменение max_features")

max_features_values = ['sqrt', 'log2', None, 3, 5, 8]

for mf in max_features_values:
    rf_mf = RandomForestClassifier(
        n_estimators=100, 
        random_state=42, 
        max_features=mf
    )
    rf_mf.fit(x_train, y_train)
    
    y_test_pred_mf = rf_mf.predict(x_test)
    test_acc_mf = accuracy_score(y_test, y_test_pred_mf)
    
    print(f"max_features={mf}: test accuracy = {test_acc_mf}")

# 10. ВЫВОДЫ
print("ВЫВОДЫ")
print("""
1. BOOTSTRAP:
   - Bootstrap (бутстрэп) — это метод случайной выборки с возвращением.
   - В случайном лесу каждое дерево обучается на случайной подвыборке 
     данных (bootstrap sample), взятых из исходного набора.
   - Роль bootstrap: создает разнообразие между деревьями, что снижает 
     корреляцию между ними и уменьшает дисперсию итоговой модели.
   - При bootstrap=False каждое дерево обучается на ВСЕХ данных, что 
     увеличивает корреляцию между деревьями и может привести к переобучению.

2. MAX_FEATURES:
   - max_features определяет количество признаков, рассматриваемых при 
     поиске лучшего разбиения в каждом узле дерева.
   - Роль: контролирует случайность и разнообразие деревьев.
   - 'sqrt' — квадратный корень из числа признаков (по умолчанию для классификации)
   - 'log2' — логарифм по основанию 2
   - None — все признаки (как в обычном дереве решений)
   - Чем меньше max_features, тем больше разнообразие деревьев, но каждое 
     дерево слабее. Чем больше — деревья сильнее, но коррелируют сильнее.
""")
