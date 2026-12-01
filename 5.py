import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

# 1) Прочитать набор данных и фильтрация
print("Задание 1")
data = pd.read_csv('Wine_Quality_Data.csv')
print("Информация о наборе данных:")
print(data.info())

# отбор нужен чтобы сосредоточиться на самых важных хим признаках
filtered_data = data[(data['total_sulfur_dioxide'] <= 300) & (data['volatile_acidity'] <= 1.4)]
print(f"Количество записей после фильтрации: {len(filtered_data)}")  

# 2) Гистограммы по признакам для красных и белых вин
#диоксид серы-сохранность вина, летучие вещиства-аромат
print("\nЗадание 2")
red_wine = filtered_data[filtered_data['color'] == 'red']
white_wine = filtered_data[filtered_data['color'] == 'white']

features = ['total_sulfur_dioxide', 'volatile_acidity']
for feature in features:
    plt.figure(figsize=(10,4))
    plt.hist(red_wine[feature], bins=30, alpha=0.5, label='Красное', color='red')
    plt.hist(white_wine[feature], bins=30, alpha=0.5, label='Белое', color='blue')
    plt.xlabel(feature)
    plt.ylabel('Количество')
    plt.legend()
    plt.title(f'Гистограмма для {feature}')
    plt.show()

# 3) Построение логистической регрессии по одному признаку(предсказание вероятности того что обьект принадлежит к опр классу)
print("\nЗадание 3")
X_red = filtered_data[['total_sulfur_dioxide']]
y = (filtered_data['color'] == 'red').astype(int)

# Для диоксида серы
lr_sulfur = LogisticRegression()
lr_sulfur.fit(X_red, y)
coef_sulfur = lr_sulfur.coef_[0][0]
intercept_sulfur = lr_sulfur.intercept_[0]
print(f"Диоксид серы: {intercept_sulfur:.4f} {coef_sulfur:.4f}")


# Для летучих веществ
X_vol = filtered_data[['volatile_acidity']]
lr_vol = LogisticRegression()
lr_vol.fit(X_vol, y)
coef_vol = lr_vol.coef_[0][0]
intercept_vol = lr_vol.intercept_[0]
print(f"Летучие вещества: {intercept_vol:.4f} {coef_vol:.4f}")


# 4) Расчёт вероятностей для 100 точек
print("\nЗадание 4")
max_sulfur = 300
max_vol = 1.4
sulfur_values = np.linspace(0, max_sulfur, 100)
vol_values = np.linspace(0, max_vol, 100)

def predict_proba_manual(coef, intercept, X):
    z = coef * X + intercept
    return 1 / (1 + np.exp(-z))

proba_sulfur = predict_proba_manual(coef_sulfur, intercept_sulfur, sulfur_values)
proba_vol = predict_proba_manual(coef_vol, intercept_vol, vol_values)

# 5) Сравнение с методом predict_proba
print("\nЗадание 5")
# Создаем DataFrame 
sulfur_df = pd.DataFrame(sulfur_values, columns=['total_sulfur_dioxide'])
proba_sulfur_lib = lr_sulfur.predict_proba(sulfur_df)[:, 1]

vol_df = pd.DataFrame(vol_values, columns=['volatile_acidity'])
proba_vol_lib = lr_vol.predict_proba(vol_df)[:, 1]

print('Диоксид серы: первые 5 значений ручного метода:', proba_sulfur_lib[:5])
print('Диоксид серы: первые 5 значений sklearn:', proba_sulfur_lib[:5])

print('Летучие вещества: первые 5 значений ручного метода:', proba_vol_lib[:5])
print('Летучие вещества: первые 5 значений sklearn:', proba_vol_lib[:5])

# 6) Графики зависимости вероятности
print("\nЗадание 6")
plt.figure()
plt.plot(sulfur_values, proba_sulfur, label='Ручной расчет')
plt.plot(sulfur_values, proba_sulfur_lib, '--', label='sklearn')
plt.xlabel('Диоксид серы')
plt.ylabel('Вероятность')
plt.legend()
plt.title('Зависимость вероятности от диоксида серы')
plt.show()

plt.figure()
plt.plot(vol_values, proba_vol, label='Ручной расчет')
plt.plot(vol_values, proba_vol_lib, '--', label='sklearn')
plt.xlabel('Летучие вещества')
plt.ylabel('Вероятность')
plt.legend()
plt.title('Зависимость вероятности от летучих веществ')
plt.show()

# 7) Значения признаков при вероятности 25%, 50%, 75%
print("\nЗадание 7")
def find_feature_value(coef, intercept, target_prob):
    return (np.log(target_prob / (1 - target_prob)) - intercept) / coef

for p in [0.25, 0.5, 0.75]:
    sulfur_val = find_feature_value(coef_sulfur, intercept_sulfur, p)
    vol_val = find_feature_value(coef_vol, intercept_vol, p)
    print(f"Диоксид серы при P={p}: {sulfur_val:.2f}")
    print(f"Летучие вещества при P={p}: {vol_val:.4f}")

# 8) Предсказанные вероятности для фильтрованного набора
#показывает, насколько хорошо модель предсказывает вероятности. Чем ниже значение — тем лучше
print("\nЗадание 8")
proba_sulfur_all = lr_sulfur.predict_proba(X_red)[:,1]
proba_vol_all = lr_vol.predict_proba(X_vol)[:,1]
loss_sulfur = log_loss(y, proba_sulfur_all)
loss_vol = log_loss(y, proba_vol_all)
print(f"Логарифмическая функция потерь (сера): {loss_sulfur:.7f}")
print(f"Логарифмическая функция потерь (летучие): {loss_vol:.7f}")

# 9) Своя реализация log_loss
print("\nЗадание 9")
def my_log_loss(y_true, y_pred_proba):
    epsilon = 1e-15
    y_pred_proba = np.clip(y_pred_proba, epsilon, 1 - epsilon)
    return -np.mean(y_true * np.log(y_pred_proba) + (1 - y_true) * np.log(1 - y_pred_proba))

loss_sulfur_manual = my_log_loss(y, proba_sulfur_all)
loss_vol_manual = my_log_loss(y, proba_vol_all)
print(f"Моя реализация log_loss (сера): {loss_sulfur_manual:.7f}")
print(f"Моя реализация log_loss (летучие): {loss_vol_manual:.7f}")

# 10) График по двум признакам для всех данных
print("\nЗадание 10")
plt.figure()
colors_map = {'red':'red', 'white':'blue'}
plt.scatter(filtered_data['total_sulfur_dioxide'], filtered_data['volatile_acidity'], c=filtered_data['color'].map(colors_map), alpha=0.5)
plt.xlabel('Диоксид серы')
plt.ylabel('Летучие вещества')
plt.title('Цвет вина по признакам')
plt.show()

# 11) Модель множественной логистической регрессии
print("\nЗадание 11")
# Выбираем признаки
X_multi = filtered_data[['total_sulfur_dioxide', 'volatile_acidity']]

# Обучаем модель
lr_multi = LogisticRegression()
lr_multi.fit(X_multi, y)

# Получаем параметры модели
coef_multi = lr_multi.coef_[0]
intercept_multi = lr_multi.intercept_[0]
print(f"Параметры модели: {coef_multi[0]:.4f} {intercept_multi:.4f} {coef_multi[1]:.4f}")

# Предсказываем классы
predictions = lr_multi.predict(X_multi)

# Проверяем, насколько предсказания совпадают с y
correct_predictions = np.sum(predictions == y)
print(f"Количество правильных предсказаний: {correct_predictions} из {len(y)}")
# 12) Линия разделения
print("\nЗадание 12")
x_vals = np.linspace(filtered_data['total_sulfur_dioxide'].min(), filtered_data['total_sulfur_dioxide'].max(), 200)
# Граница разделения: 0 = coef0*x + coef1*y + intercept
# => y = -(coef0*x + intercept)/coef1
y_vals = -(coef_multi[0] * x_vals + intercept_multi) / coef_multi[1]
plt.scatter(filtered_data['total_sulfur_dioxide'], filtered_data['volatile_acidity'], c=filtered_data['color'].map(colors_map), alpha=0.5)
plt.plot(x_vals, y_vals, color='green')
plt.xlabel('Диоксид серы')
plt.ylabel('Летучие вещества')
plt.title('Линия разделения классов')
plt.show()

# 13) Предсказанные вероятности для исходных данных
print("\nЗадание 13")
proba_multi = lr_multi.predict_proba(X_multi)[:,1]

# 14) Своя реализация predict_proba для модели
print("\nЗадание 14")
def predict_proba_custom(coef, intercept, X):
    z = np.dot(X, coef) + intercept
    return 1 / (1 + np.exp(-z))

proba_custom = predict_proba_custom(coef_multi, intercept_multi, X_multi)
print(f"Первые 5 предсказанных вероятностей (sklearn): {proba_multi[:5]}")
print(f"Первые 5 предсказанных вероятностей (своя реализация): {proba_custom[:5]}")

# 15) Логарифмическая функция потерь
print("\nЗадание 15")
loss_multi = log_loss(y, proba_multi)
print(f"Лог. потеря (модель): {loss_multi:.7f}")
# Ожидаемый ответ: примерно 0.1326794
