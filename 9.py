import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

print("1. ЗАГРУЗКА И ФИЛЬТРАЦИЯ ДАННЫХ")
df = pd.read_csv('Wine_Quality_Data.csv')
white_wines = df[df['color'] == 'white'].copy()
white_wines = white_wines.reset_index(drop=True)
print(f"Количество записей для белых вин: {len(white_wines)}")
print()

feature_columns = [col for col in white_wines.columns if col not in ['color', 'quality']]
X = white_wines[feature_columns].values
y = (white_wines['quality'] > 5).astype(int)

print(f"Количество признаков: {X.shape[1]}")
print(f"Распределение целевой переменной:")
print(f"  quality <= 5: {np.sum(y == 0)} записей")
print(f"  quality > 5: {np.sum(y == 1)} записей")
print(f"  Доля positive класса: {np.mean(y):.2%}")
print()

print("2-4. ЦИКЛ ОБУЧЕНИЯ ДЛЯ 10 РАЗЛИЧНЫХ RANDOM_STATE")
params_list = []
train_auc_scores = []
test_auc_scores = []

for rnd_state in range(10):
    print(f"\n rnd_state = {rnd_state}")
    
    # Разбиение на обучающую и тестовую выборки
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=rnd_state, stratify=y
    )
    
    train_quality_gt5 = np.sum(y_train)
    test_quality_gt5 = np.sum(y_test)
    
    print(f"Количество для обучающей выборки: {train_quality_gt5}")
    print(f"Количество для тестовой выборки: {test_quality_gt5}")
    
    # Стандартизация 
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    poly = PolynomialFeatures(degree=1, include_bias=True)
    X_train_poly = poly.fit_transform(X_train_scaled)
    X_test_poly = poly.transform(X_test_scaled)
    
    # Создание модели логистической регрессии без регуляризации
    model = LogisticRegression(
        fit_intercept=False, 
        penalty=None,
        max_iter=1000,
        solver='lbfgs'
    )
    model.fit(X_train_poly, y_train)
    
    # Сохранение параметров модели
    params_list.append(model.coef_[0])
    
    # Предсказание вероятностей
    y_train_pred_proba = model.predict_proba(X_train_poly)[:, 1]
    y_test_pred_proba = model.predict_proba(X_test_poly)[:, 1]
    
    # Расчет ROC-AUC
    train_auc = roc_auc_score(y_train, y_train_pred_proba)
    test_auc = roc_auc_score(y_test, y_test_pred_proba)
    train_auc_scores.append(train_auc)
    test_auc_scores.append(test_auc)
    
    print(f"roc-auc score на обучающей выборке: {train_auc:.5f}")
    print(f"roc-auc score на тестовой выборке: {test_auc:.5f}")

print("5. ОЦЕНКА РАЗБРОСА ПАРАМЕТРОВ МОДЕЛИ")
# Оценка разброса параметров
params_array = np.array(params_list)
param_ranges = np.max(params_array, axis=0) - np.min(params_array, axis=0)

print("Разброс параметров (max - min):")
print(np.round(param_ranges, 6))

# имена признаков
feature_names_poly = poly.get_feature_names_out(feature_columns)

print("\nПодробный разброс по каждому признаку:")
for i, (name, range_val) in enumerate(zip(feature_names_poly, param_ranges)):
    print(f"  {name:25} : {range_val:.6f}")

print("6. АНАЛИЗ ПРИЗНАКОВ С НАИБОЛЬШИМ РАЗБРОСОМ")
# Находим три признака с наибольшим разбросом 
non_bias_indices = list(range(1, len(param_ranges)))
non_bias_ranges = param_ranges[1:]
top_3_indices_in_non_bias = np.argsort(non_bias_ranges)[-3:][::-1]
top_3_indices = [i+1 for i in top_3_indices_in_non_bias]

print("Три признака с наибольшим разбросом параметров (без учета bias):")
for idx in top_3_indices:
    print(f"  {feature_names_poly[idx]}: разброс = {param_ranges[idx]:.6f}")

print("\nФизическое объяснение (на основе знаний физики и химии вина):")
print("1. density (плотность) - разброс 0.688:")
print("   Плотность вина тесно связана с содержанием спирта и сахара.")
print("   При мультиколлинеарности с alcohol и residual_sugar коэффициент")
print("   становится нестабильным, так как модель не может точно разделить")
print("   их вклад.")

print("\n2. alcohol (алкоголь) - разброс 0.405:")
print("   Алкоголь - один из ключевых признаков качества вина.")
print("   Обратная корреляция с плотностью создает нестабильность")
print("   коэффициентов при смене выборки.")

print("\n3. residual_sugar (остаточный сахар) - разброс 0.398:")
print("   Сахар влияет на плотность и вкус вина.")
print("   Коррелирует с density, что приводит к нестабильности оценок.")

print("ПРОВЕРКА ВЛИЯНИЯ УДАЛЕНИЯ ПРИЗНАКОВ")
print("\nПримечание: Проверяем влияние удаления исходных признаков\n")

for idx in top_3_indices:
    feature_name = feature_names_poly[idx]
    original_feature_idx = idx - 1
    
    print(f"\nУдаление признака: {feature_name}")
    
    params_without = []
    auc_scores_without = []
    
    for rnd_state in range(10):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=rnd_state, stratify=y
        )
        
        # Удаляем признак из данных
        mask = np.ones(X_train.shape[1], dtype=bool)
        mask[original_feature_idx] = False
        
        X_train_reduced = X_train[:, mask]
        X_test_reduced = X_test[:, mask]
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_reduced)
        X_test_scaled = scaler.transform(X_test_reduced)
        
        poly = PolynomialFeatures(degree=1, include_bias=True)
        X_train_poly = poly.fit_transform(X_train_scaled)
        X_test_poly = poly.transform(X_test_scaled)
        
        model = LogisticRegression(fit_intercept=False, penalty=None, max_iter=1000)
        model.fit(X_train_poly, y_train)
        
        params_without.append(model.coef_[0])
        
        y_test_pred_proba = model.predict_proba(X_test_poly)[:, 1]
        auc_scores_without.append(roc_auc_score(y_test, y_test_pred_proba))
    
    params_array_without = np.array(params_without)
    new_range = np.max(params_array_without, axis=0) - np.min(params_array_without, axis=0)
    mean_auc = np.mean(auc_scores_without)
    original_auc = np.mean(test_auc_scores)
    
    print(f"  Средний разброс параметров после удаления: {np.mean(new_range):.6f}")
    print(f"  Средний ROC-AUC на тесте: {mean_auc:.5f}")
    print(f"  Изменение ROC-AUC: {mean_auc - original_auc:+.5f}")

print("7. РЕГУЛЯРИЗАЦИЯ L1 И L2")
# Используем фиксированное разбиение для сравнения
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

poly = PolynomialFeatures(degree=1, include_bias=True)
X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

print("\nБез регуляризации (penalty=None):")
model_no_reg = LogisticRegression(fit_intercept=False, penalty=None, max_iter=1000)
model_no_reg.fit(X_train_poly, y_train)
y_pred_no_reg = model_no_reg.predict_proba(X_test_poly)[:, 1]
auc_no_reg = roc_auc_score(y_test, y_pred_no_reg)
print(f"  ROC-AUC на тесте: {auc_no_reg:.5f}")

print("\nL1 регуляризация (Lasso):")
param_grid_l1 = {'C': [0.01, 0.1, 1, 10]}
grid_l1 = GridSearchCV(
    LogisticRegression(fit_intercept=False, penalty='l1', solver='saga', max_iter=1000),
    param_grid_l1,
    cv=3,  # Уменьшаем cv для ускорения
    scoring='roc_auc',
    n_jobs=1  # Используем один процесс для избежания ошибок
)
grid_l1.fit(X_train_poly, y_train)
print(f"  Лучший параметр C: {grid_l1.best_params_['C']}")
print(f"  Лучший ROC-AUC на CV: {grid_l1.best_score_:.5f}")

y_pred_l1 = grid_l1.best_estimator_.predict_proba(X_test_poly)[:, 1]
auc_l1 = roc_auc_score(y_test, y_pred_l1)
print(f"  ROC-AUC на тесте: {auc_l1:.5f}")

n_zero_l1 = np.sum(np.abs(grid_l1.best_estimator_.coef_[0]) < 1e-6)
print(f"  Обнулено признаков: {n_zero_l1} из {X_train_poly.shape[1]}")

print("\nL2 регуляризация (Ridge):")
param_grid_l2 = {'C': [0.01, 0.1, 1, 10]}
grid_l2 = GridSearchCV(
    LogisticRegression(fit_intercept=False, penalty='l2', max_iter=1000),
    param_grid_l2,
    cv=3,
    scoring='roc_auc',
    n_jobs=1
)
grid_l2.fit(X_train_poly, y_train)
print(f"  Лучший параметр C: {grid_l2.best_params_['C']}")
print(f"  Лучший ROC-AUC на CV: {grid_l2.best_score_:.5f}")

y_pred_l2 = grid_l2.best_estimator_.predict_proba(X_test_poly)[:, 1]
auc_l2 = roc_auc_score(y_test, y_pred_l2)
print(f"  ROC-AUC на тесте: {auc_l2:.5f}")

print("\nСравнение моделей:")
print(f"  Без регуляризации: AUC = {auc_no_reg:.5f}")
print(f"  L1 регуляризация:   AUC = {auc_l1:.5f}")
print(f"  L2 регуляризация:   AUC = {auc_l2:.5f}")

print("8. ПОЛИНОМЫ ВТОРОЙ СТЕПЕНИ (С ОПТИМИЗАЦИЕЙ ПАМЯТИ)")
# Для полинома второй степени используем только L2 регуляризацию с подбором параметра
print("\nПолином степени 2")

poly2 = PolynomialFeatures(degree=2, include_bias=True)
X_train_poly2 = poly2.fit_transform(X_train_scaled)
X_test_poly2 = poly2.transform(X_test_scaled)

print(f"  Количество признаков: {X_train_poly2.shape[1]}")

# Подбираем регуляризацию для полинома 2 степени
param_grid_deg2 = {'C': [0.01, 0.05, 0.1, 0.5, 1]}
print("  Подбор оптимальной регуляризации...")

grid_deg2 = GridSearchCV(
    LogisticRegression(fit_intercept=False, penalty='l2', max_iter=2000, solver='lbfgs'),
    param_grid_deg2,
    cv=3,
    scoring='roc_auc',
    n_jobs=1
)
grid_deg2.fit(X_train_poly2, y_train)
best_C_deg2 = grid_deg2.best_params_['C']
print(f"  Оптимальный C: {best_C_deg2}")

model_deg2 = LogisticRegression(fit_intercept=False, penalty='l2', C=best_C_deg2, max_iter=2000)
model_deg2.fit(X_train_poly2, y_train)

y_train_pred2 = model_deg2.predict_proba(X_train_poly2)[:, 1]
y_test_pred2 = model_deg2.predict_proba(X_test_poly2)[:, 1]

train_auc2 = roc_auc_score(y_train, y_train_pred2)
test_auc2 = roc_auc_score(y_test, y_test_pred2)

print(f"  ROC-AUC на обучении: {train_auc2:.5f}")
print(f"  ROC-AUC на тесте: {test_auc2:.5f}")
print(f"  Разница (переобучение): {train_auc2 - test_auc2:.5f}")

print("""
1. ПРОБЛЕМА ПЕРЕОБУЧЕНИЯ:
   - Как показано в лекции, при большом количестве признаков модель переобучается
   - Регуляризация помогает бороться с этой проблемой
   
2. МУЛЬТИКОЛЛИНЕАРНОСТЬ:
   - density, alcohol, residual_sugar имеют сильную корреляцию
   - Это приводит к нестабильности коэффициентов (разброс 0.688, 0.405, 0.398)
   
3. ЭФФЕКТИВНОСТЬ РЕГУЛЯРИЗАЦИИ:
   - L1 обнуляет незначимые признаки (упрощает модель)
   - L2 уменьшает все веса (стабилизирует решение)
   
4. ПОЛИНОМЫ ВЫСШИХ СТЕПЕНЕЙ:
   - Степень 2 создает 78 признаков (в 6.5 раз больше)
   - Требует более сильной регуляризации для борьбы с переобучением
   - Может дать небольшое улучшение качества
""")
