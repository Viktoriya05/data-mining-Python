
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris
from sklearn.svm import SVC
from sklearn.inspection import DecisionBoundaryDisplay
from matplotlib.colors import ListedColormap
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')


# 1. Загрузите набор данных "Iris Dataset" при помощи метода
# x,y = load_iris(return_X_y=True,as_frame=True)
# Набор данных содержит геометрические характеристики цветков трех
# видов Ирисов. Выведите по одному примеру геометрических характеристик
# для каждого их трех видов Ирисов.
# Правильный ответ:
# Класс 0 :
# sepal length (cm) sepal width (cm) petal length (cm) petal width (cm)
# 0 5.1 3.5 1.4 0.2
# Класс 1 :
# sepal length (cm) sepal width (cm) petal length (cm) petal width (cm)
# 50 7.0 3.2 4.7 1.4
# Класс 2 :
# sepal length (cm) sepal width (cm) petal length (cm) petal width (cm)
# 100 6.3 3.3 6.0 2.5
print(" 1 ")
x, y = load_iris(return_X_y = True, as_frame = True)
for i in range(3):
    print(f"Класс {i}:")
    print(x[y==i].head(1))


# 2. В этом задании требуется протестировать модель классификации по методу
# опорных векторов с радиальной базисной функцией в качестве ядра с различными
# значениями параметра "гамма". Классификация сорта Ирисов будет проводиться
# на основании двух признаков: "petal length" и "sepal length". Требуется
# создать модель, которая будет выполнять сначала стандартизацию признаков,
# а потом классификацию по методу опорных векторов с радиальной базисной
# функцией в качестве ядра. Это можно сделать при помощи функции make_pipeline.
# Функции надо передать список из двух объектов. Первый объект класса StandardScaler(),
# второй — SVC(gamma=gamma_val,kernel='rbf',C=1). Значения gamma_val следует 
# взять из списка [0.1,0.2,0.5,1.0,2.0,5.0].
# Для каждой модели посчитайте значение метрики accuracy.
# Результаты следует отобразить на графике.
# Ответьте на вопрос, как параметр gamma влияет на модель.
print(" 2 ")
X = x[['sepal length (cm)', 'petal length (cm)']]
fig, sub = plt.subplots(2, 3, figsize=(12, 9))
plt.subplots_adjust(hspace=0.3)
for i, gamma_val in enumerate([0.1,0.2,0.5,1.0,2.0,5.0]):
    model = make_pipeline(
        StandardScaler(),
        SVC(gamma=gamma_val, kernel='rbf', C=1)
    )
    model.fit(X,y)
    py = model.predict(X)
    acc = accuracy_score(y, py)
    # График
    DecisionBoundaryDisplay.from_estimator(model, X, response_method="predict", grid_resolution=200, 
                                           cmap=ListedColormap(['cyan', 'cornflowerblue', 'gold']),
                                           ax=sub.flatten()[i])
    sub.flatten()[i].scatter(X.iloc[:, 0], X.iloc[:, 1], s=5, c=y, 
                             cmap=ListedColormap(['red', 'green', 'blue']))
    sub.flatten()[i].set_title(f'gamma = {gamma_val}, acc = {acc:.3g}')
plt.show()


# 3. Проверьте работу других встроенных ядер, в частности, полиномиального ядра.
# Постройте еще четыре аналогичных графика с полиномиальным ядром со степенями
# 2, 3, 4, 5.
# Проанализируйте полученные результаты. Как влияет на результат степень ядра
# и параметр gamma?
print(" 3 ")
degrees = [2, 3, 4, 5]
fig, sub = plt.subplots(2, 2, figsize=(10, 10))
plt.subplots_adjust(hspace=0.3)
for i, degree in enumerate(degrees):
    model = make_pipeline(
        StandardScaler(),
        SVC(kernel='poly', degree=degree, C=1)
    )
    model.fit(X, y)
    py = model.predict(X)
    acc = accuracy_score(y, py)
    # График
    DecisionBoundaryDisplay.from_estimator(model, X, response_method="predict", grid_resolution=200, 
                                           cmap=ListedColormap(['cyan', 'cornflowerblue', 'gold']),
                                           ax=sub.flatten()[i])
    sub.flatten()[i].scatter(X.iloc[:, 0], X.iloc[:, 1], s=5, c=y, 
                             cmap=ListedColormap(['red', 'green', 'blue']))
    sub.flatten()[i].set_title(f'degree = {degree}, acc = {acc:.3g}')
plt.show()
print("""
Чем выше степень, тем сложнее становятся границы
. 
Слишком высокая степень может привести к переобучению.
При четной и нечетной степенях границы отличаются
при четных они симметричны а при нечетных нет
тк четные степени дают квадратичные члены
""")


# 4. Постройте модель классификации сорта Ирисов по методу опорных векторов на
# основании всех четырех признаков. Подберите вид и параметры модели так,
# чтобы метрика accuracy достигла 100%.
# Скорее всего вы получите переобученную модель. В данном случае это не будет
# считаться ошибкой.
print(" 4 ")
X = x[['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']]
print("RBF")
model = make_pipeline(StandardScaler(), SVC(gamma=6, kernel='rbf', C=1))
model.fit(X,y)
py = model.predict(X)
acc = accuracy_score(y, py)
print("acc =", acc)


# 5. Используя метод decision_function для построенной модели найдите 
# предсказания для всех экземпляров набора данных.
print(" 5 ")
X = x[['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']]
model = make_pipeline(StandardScaler(), SVC(gamma=6, kernel='rbf', C=1))
model.fit(X,y)
decision_values = model.decision_function(X)
print(decision_values[:5])


# 6. Реализуйте самостоятельно метод decision_function, используя найденные 
# моделью опорные вектора, двойственные коэффициенты и свободный член. Сравните 
# результат работы вашей функции и библиотечной. При реализации этого задания 
# можно использовать циклы. Функцию из лекции приводить в качестве ответа нельзя.
print(" 6 ")
