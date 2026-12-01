import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

#  1. Загрузите таблицу с данными из файла avocado.csv Выполните фильтрацию данных по столбцу 
#  'type', оставив строки со значением 'conventional' и столбцы 'region', 'AveragePrice', 
#  'Total Volume'. Переименуйте столбцы в 'region', 'price', 'volume'. Выведите статистику, 
#   используя метод info().
print('------ 1 ------')
df = pd.read_csv('avocado.csv')

df_filtered = df[df['type'] == 'conventional'][['region', 'AveragePrice', 'Total Volume']].copy()
df_filtered.columns = ['region', 'price', 'volume']

print(df_filtered.info())
print(df_filtered.head())

#  2. Постройте модель парной регрессии для для предсказания объема продаж по цене, используя
#  класс LinearRegression. Выведите уравнение регрессии, используя коэффициенты, найденные в модели.
#  Оцените качество модели по коэффициенту детерминации. Найдите среднеквадратическую ошибку, используя 
#  функцию mean_squared_error. Постройте график уравнения регрессии, используя
#  найденное уравнение.
#  Нанесите на график точки, соответствующие измерениям цены и объема продаж.
print('------ 2 ------')

X = df_filtered[['price']].values
y = df_filtered['volume'].values

model = LinearRegression()#обьект модели лин регрессии
model.fit(X, y)#обучаем

slope = model.coef_[0]#коэфициенты(наклоны)
intercept = model.intercept_#свободный член(точка пересечения с Y)

print(f"уравнение регрессии y =  {intercept} + {slope} * x")

# Оценка качества
y_pred = model.predict(X)#редсказывает значения у для х
r2 = r2_score(y, y_pred)#коэфициент детерминации
mse = mean_squared_error(y, y_pred)  #среднеквадратическая ошибка(чем меньше тем лучше)

print(f"R2 =  {r2}")#значение маленькое => цена слабо влияет на обьем продаж
print(f"MSE =  {mse}")#число большое => модель не подходит для точных вычислений

plt.figure(figsize=(10, 6))
plt.scatter(X, y, alpha=0.5, label='Фактические данные')
plt.plot(X, y_pred, color='red', linewidth=2, label='Линия регрессии')
plt.xlabel('Цена (AveragePrice)')
plt.ylabel('Объем продаж (Total Volume)')
plt.title('Зависимость объема продаж от цены')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

#  3. Напишите функции для нахождения коэффициентов уравнения регрессии (аналог fit),
#  для нахождения предсказанных значений (аналог predict), для нахождения
#  коэффициента детермигации (аналог r2_score) и для нахождения среднеквадратической ошибки
#  Повторите решение задания предыдущего пункта, используя написанные самостоятельно функции.
print('------ 3 ------')
class MyLinearRegression:
    def fit(self, X, y):
        """нахождение коэффициентов регрессии"""
        X_mean = np.mean(X)#ср.ар.
        y_mean = np.mean(y)
        
        numerator = np.sum((X - X_mean) * (y - y_mean))#формула для числителя коэф. наклона
        denominator = np.sum((X - X_mean) ** 2)#знаменатель
        self.slope = numerator / denominator
        
        #свободный член
        self.intercept = y_mean - self.slope * X_mean
        
        return self
    
    def predict(self, X):
        """предсказание значений"""
        return self.slope * X + self.intercept#метод предсказания кх+б

def my_r2_score(y_true, y_pred):
    """коэффициент детерминации"""
    ss_res = np.sum((y_true - y_pred) ** 2)#сумма квадратов остатков
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)#общая сумма остатков
    return 1 - (ss_res / ss_tot)

def my_mse(y_true, y_pred):
    """среднеквадратическая ошибка"""
    return np.mean((y_true - y_pred) ** 2)#среднее квадратов ошибок

# Использование своих функций
my_model = MyLinearRegression()
my_model.fit(X.flatten(), y)#преобразуем двумерный массив в одномерный
y_pred_my = my_model.predict(X.flatten())

print(f"уравнение регрессии y =  {my_model.intercept} + {my_model.slope} * x")
print(f"R2 =  {my_r2_score(y, y_pred_my)}")
print(f"MSE =  {my_mse(y, y_pred_my)}")
#значения совпали с предыдущими => 
#  4. Найдите средний объем продаж для каждого региона. Добавьте в таблицу столбец 'meanvol' 
#  со средним объемом продаж. Выведите статистику, используя метод info().
#  Постройте модель регреccии с факторами 'price' и 'meanvol'. 
#  Найдите коэффициент детерминации и среднеквадратическую ошибку.
print('------ 4 ------')
mean_volume_by_region = df_filtered.groupby('region')['volume'].transform('mean')
df_filtered['meanvol'] = mean_volume_by_region

print(df_filtered.info())
print("\nПервые 5 строк:")
print(df_filtered.head())

X_multi = df_filtered[['price', 'meanvol']].values#матрица факторов
y = df_filtered['volume'].values

model_multi = LinearRegression()
model_multi.fit(X_multi, y)
y_pred_multi = model_multi.predict(X_multi)

r2_multi = r2_score(y, y_pred_multi)
mse_multi = mean_squared_error(y, y_pred_multi)

print(f"R2 =  {r2_multi}")
print(f"MSE =  {mse_multi}")

#  5. Уберите из модели фактор 'price'. Проверьте, как делает предсказание эта модель. Для этого
#  добавьте в данные столбец с предсказанными значениями и выведите каждую пятисотую строку матрицы.
#  Проверьте коэффициент детерминации и среднеквадратическую ошибку. Сделайте вывод.
print('------ 5 ------')

X_meanonly = df_filtered[['meanvol']].values#только столбец срзнач как фактор
model_meanonly = LinearRegression()
model_meanonly.fit(X_meanonly, y)
y_pred_meanonly = model_meanonly.predict(X_meanonly)

df_filtered['predict'] = y_pred_meanonly

print(df_filtered.iloc[::500][['region', 'price', 'volume', 'meanvol', 'predict']])

r2_meanonly = r2_score(y, y_pred_meanonly)
mse_meanonly = mean_squared_error(y, y_pred_meanonly)

print(f"R2 =  {r2_meanonly}")
print(f"MSE =  {mse_meanonly}")



