import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.metrics import r2_score

#  1. ЗАГРУЗКА И ФИЛЬТРАЦИЯ 
print("ЗАДАНИЕ 1: Загрузка и фильтрация данных")

df = pd.read_csv('Wine_Quality_Data.csv')
print(f"Исходное количество записей: {len(df)}")

filtered_df = df[(df['density'] <= 1.0) & (df['color'] == 'white')]
print(f"Количество записей после фильтрации: {len(filtered_df)}")

feature_cols = [col for col in filtered_df.columns 
                if col not in ['color', 'quality', 'density']]
#2-4. ЦИКЛ ДЛЯ LINEARREGRESSION (степень 1)
print("ЗАДАНИЯ 2-4: Линейная регрессия с полиномами 1-й степени")

coeffs_list_deg1 = []
r2_train_list_deg1 = []
r2_test_list_deg1 = []

for rnd_state in range(10):
    train = filtered_df.sample(frac=0.7, random_state=rnd_state)
    test = filtered_df.drop(train.index)
    
    X_train = train[feature_cols]
    y_train = train['density']
    X_test = test[feature_cols]
    y_test = test['density']
    
    train_mean = y_train.mean()
    test_mean = y_test.mean()
    print(f"\nrnd_state = {rnd_state}")
    print(f"  Средняя плотность в обучающей выборке: {train_mean:.5f}")
    print(f"  Средняя плотность в тестовой выборке:   {test_mean:.5f}")
    
    # Стандартизация
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Полиномиальные признаки 1-й степени 
    poly = PolynomialFeatures(degree=1, include_bias=True)
    X_train_poly = poly.fit_transform(X_train_scaled)
    X_test_poly = poly.transform(X_test_scaled)
    
    # Линейная регрессия (fit_intercept=False, т.к. bias уже есть)
    lr = LinearRegression(fit_intercept=False)
    lr.fit(X_train_poly, y_train)
    
    coeffs_list_deg1.append(lr.coef_)
    
    # Предсказания и R²
    y_train_pred = lr.predict(X_train_poly)
    y_test_pred = lr.predict(X_test_poly)
    r2_train = r2_score(y_train, y_train_pred)
    r2_test = r2_score(y_test, y_test_pred)
    r2_train_list_deg1.append(r2_train)
    r2_test_list_deg1.append(r2_test)
    
    print(f"  R² на обучающей выборке: {r2_train:.5f}")
    print(f"  R² на тестовой выборке:   {r2_test:.5f}")

# 5. РАЗБРОС ПАРАМЕТРОВ ДЛЯ СТЕПЕНИ 1 
print("ЗАДАНИЕ 5: Разброс параметров модели (степень 1)")

coeffs_array_deg1 = np.array(coeffs_list_deg1)
ranges_deg1 = np.max(coeffs_array_deg1, axis=0) - np.min(coeffs_array_deg1, axis=0)
sorted_ranges_deg1 = np.sort(ranges_deg1)

print(np.array2string(sorted_ranges_deg1[-10:], formatter={'float_kind': lambda x: f"{x:.3e}"}))
print()

#6. ЦИКЛ ДЛЯ СТЕПЕНЕЙ 2, 3, 4
print("ЗАДАНИЕ 6: Полиномы 2, 3 и 4 степени")

for degree in [2, 3, 4]:
    print(f"\nСтепень полинома: {degree}")
    coeffs_list = []
    r2_train_list = []
    r2_test_list = []
    
    for rnd_state in range(10):
        train = filtered_df.sample(frac=0.7, random_state=rnd_state)
        test = filtered_df.drop(train.index)
        
        X_train = train[feature_cols]
        y_train = train['density']
        X_test = test[feature_cols]
        y_test = test['density']
        
        train_mean = y_train.mean()
        test_mean = y_test.mean()
        print(f"\nrnd_state = {rnd_state}")
        print(f"  Средняя плотность в обучающей выборке: {train_mean:.5f}")
        print(f"  Средняя плотность в тестовой выборке:   {test_mean:.5f}")
        
        # Стандартизация
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        poly = PolynomialFeatures(degree=degree, include_bias=True)
        X_train_poly = poly.fit_transform(X_train_scaled)
        X_test_poly = poly.transform(X_test_scaled)
        
        # Линейная регрессия 
        lr = LinearRegression(fit_intercept=False)
        lr.fit(X_train_poly, y_train)
        
        coeffs_list.append(lr.coef_)
        
        # Предсказания и R²
        y_train_pred = lr.predict(X_train_poly)
        y_test_pred = lr.predict(X_test_poly)
        r2_train = r2_score(y_train, y_train_pred)
        r2_test = r2_score(y_test, y_test_pred)
        r2_train_list_deg1.append(r2_train)
        r2_test_list_deg1.append(r2_test)
        
        print(f"  R² на обучающей выборке: {r2_train:.5f}")
        print(f"  R² на тестовой выборке:   {r2_test:.5f}")
    
    coeffs_array = np.array(coeffs_list)
    ranges = np.max(coeffs_array, axis=0) - np.min(coeffs_array, axis=0)
    sorted_ranges = np.sort(ranges)
    
    print(np.array2string(sorted_ranges_deg1[-10:], formatter={'float_kind': lambda x: f"{x:.3e}"}))

#7. ВЫВОДЫ ПО ОБУСЛОВЛЕННОСТИ 
print("ЗАДАНИЕ 7: Анализ обусловленности моделей")
print("""
Наблюдения:
- С ростом степени полинома разброс коэффициентов резко возрастает 
- R² на тесте перестаёт расти после 2-й степени, а разброс продолжает увеличиваться.
- Это признак плохой обусловленности: малые изменения в выборке 
  приводят к сильным изменениям коэффициентов.
- Модели высоких степеней переобучены и неустойчивы.
""")

#  8. L1-РЕГУЛЯРИЗАЦИЯ (LASSO)
print("ЗАДАНИЕ 8: L1-регуляризация (Lasso)")

alpha_lasso = 0.00001

print(f"Используем alpha = {alpha_lasso}\n")

for degree in [1, 2, 3, 4]:
    print(f"Степень {degree}:")
    coeffs_lasso = []
    r2_test_list = []
    
    for rnd_state in range(10):
        train = filtered_df.sample(frac=0.7, random_state=rnd_state)
        test = filtered_df.drop(train.index)
        
        X_train = train[feature_cols]
        y_train = train['density']
        X_test = test[feature_cols]
        y_test = test['density']
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        poly = PolynomialFeatures(degree=degree, include_bias=True)
        X_train_poly = poly.fit_transform(X_train_scaled)
        X_test_poly = poly.transform(X_test_scaled)
        
        lasso = Lasso(alpha=alpha_lasso, fit_intercept=False, max_iter=10000)
        lasso.fit(X_train_poly, y_train)
        coeffs_lasso.append(lasso.coef_)
        
        y_test_pred = lasso.predict(X_test_poly)
        r2_test_list.append(r2_score(y_test, y_test_pred))
    
    coeffs_lasso = np.array(coeffs_lasso)
    ranges_lasso = np.max(coeffs_lasso, axis=0) - np.min(coeffs_lasso, axis=0)
    print(f"  Средний R² на тесте: {np.mean(r2_test_list):.5f}")
    print(f"  Макс. разброс коэфф.: {np.max(ranges_lasso):.3e}")
    print(f"  Доля обнулённых коэфф.: {np.mean(np.abs(coeffs_lasso) < 1e-10):.1%}")

#9. L2-РЕГУЛЯРИЗАЦИЯ (RIDGE)
print("ЗАДАНИЕ 9: L2-регуляризация (Ridge)")

alpha_ridge = 0.01
print(f"Используем alpha = {alpha_ridge}\n")

for degree in [1, 2, 3, 4]:
    print(f"Степень {degree}:")
    coeffs_ridge = []
    r2_test_list = []
    
    for rnd_state in range(10):
        train = filtered_df.sample(frac=0.7, random_state=rnd_state)
        test = filtered_df.drop(train.index)
        
        X_train = train[feature_cols]
        y_train = train['density']
        X_test = test[feature_cols]
        y_test = test['density']
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        poly = PolynomialFeatures(degree=degree, include_bias=True)
        X_train_poly = poly.fit_transform(X_train_scaled)
        X_test_poly = poly.transform(X_test_scaled)
        
        ridge = Ridge(alpha=alpha_ridge, fit_intercept=False)
        ridge.fit(X_train_poly, y_train)
        coeffs_ridge.append(ridge.coef_)
        
        y_test_pred = ridge.predict(X_test_poly)
        r2_test_list.append(r2_score(y_test, y_test_pred))
    
    coeffs_ridge = np.array(coeffs_ridge)
    ranges_ridge = np.max(coeffs_ridge, axis=0) - np.min(coeffs_ridge, axis=0)
    print(f"  Средний R² на тесте: {np.mean(r2_test_list):.5f}")
    print(f"  Макс. разброс коэфф.: {np.max(ranges_ridge):.3e}")

# 10. ИТОГОВЫЕ ВЫВОДЫ 
print("ЗАДАНИЕ 10: Выводы")

print("""
   L1 (Lasso) обнуляет некоторые коэффициенты, делая модель разреженной
   L2 (Ridge) равномерно сжимает все коэффициенты, но не обнуляет их.

   L1 — если нужен отбор признаков.
   L2 — если важны все признаки, но нужно улучшить обусловленность.
   
    Ridge лучше для простых моделей (степени 1–3):
    Lasso лучше для сложных моделей (степень 4 и выше):


""")

