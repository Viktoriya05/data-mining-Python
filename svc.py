import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import PolynomialFeatures,StandardScaler
from sklearn.svm import SVC
from sklearn.inspection import DecisionBoundaryDisplay
from matplotlib.colors import ListedColormap

# 1. Прочитайте набор данных Wine_Quality_Data.csv. Отфильтруйте набор данных,
# оставив только те строки для которых total_sulfur_dioxide<=250,
# volatile_acidity<=1.4, quality>6. Выведите количество записей в полученном наборе.
# Правильный ответ: 1275
print("---------- 1 ----------")
wine = pd.read_csv("Wine_Quality_Data.csv")
wine = wine[(wine["total_sulfur_dioxide"] <=250) & (wine["volatile_acidity"] <= 1.4) & (wine["quality"] > 6)]
print("Количество записей:", len(wine))


#2. Постройте модель бинарной классификации методом опорных векторов.
# Будем предсказывать цвет (color) на основании двух признаков: total_sulfur_dioxide
# и volatile_acidity. При построении модели будем использовать линейное ядро:
# kernel='linear'. Значение регуляризационного параметра C изменять не надо
# (по умолчанию 1). Выполните обучение модели. Выведите коэффициенты разделяющей прямой.
# Правильный ответ:[[-0.05299195 3.09832402]] [2.21681478]
print("\n---------- 2 ----------")
X = wine[["total_sulfur_dioxide", "volatile_acidity"]]
y = wine["color"] == "red"
model = SVC(kernel = "linear")
model.fit(X, y)
print("Коэффициенты разделяющей прямой:\n", model.coef_, model.intercept_, sep="")

# 3. Нарисуйте график с использованием класса DecisionBoundaryDisplay.
# Отобразите элементы выборки в виде точек поверх диаграммы.
print("\n---------- 3 ----------")
DecisionBoundaryDisplay.from_estimator(
        model,
        X,
        response_method="predict",
        grid_resolution=200,
        cmap=ListedColormap(['cyan','cornflowerblue']))
plt.scatter(
        X["total_sulfur_dioxide"],
        X["volatile_acidity"],
        c=y,
        s=1,
        cmap=ListedColormap(['yellow', 'red']))
plt.xlabel(None)
plt.ylabel(None)
plt.show()


# 4. Отобразите точки, которые используются для классификации, треугольниками
# или крестиками в зависимости от того, были ли они сами верно классифицированы.
print("\n---------- 4 ----------")
DecisionBoundaryDisplay.from_estimator(
        model,
        X,
        response_method="predict",
        grid_resolution=200,
        cmap=ListedColormap(['cyan','cornflowerblue']))
plt.scatter(
        X["total_sulfur_dioxide"],
        X["volatile_acidity"],
        c=y,
        s=1,
        cmap=ListedColormap(['yellow', 'red']))
plt.xlabel(None)
plt.ylabel(None)

sup = model.support_
sX = X.iloc[sup]
sY = y.iloc[sup]
py = model.predict(sX)

plt.scatter(
        sX[sY==py].iloc[:, 0],
        sX[sY==py].iloc[:, 1],
        c= sY[sY==py],
        s=15,
        cmap=ListedColormap(['yellow', 'red']),
        marker='v')

plt.scatter(
        sX[sY!=py].iloc[:, 0],
        sX[sY!=py].iloc[:, 1],
        s=15,
        c= sY[sY!=py],
        cmap=ListedColormap(['yellow', 'red']),
        marker='x')
plt.show()


# 5. Отобразите на графике линию разделения классов и полосу классификации.
print("\n---------- 5 ----------")
DecisionBoundaryDisplay.from_estimator(
        model,
        X,
        response_method="predict",
        grid_resolution=200,
        cmap=ListedColormap(['cyan','cornflowerblue']))
plt.scatter(
        X["total_sulfur_dioxide"],
        X["volatile_acidity"],
        c=y,
        s=1,
        cmap=ListedColormap(['yellow', 'red']))
plt.xlabel(None)
plt.ylabel(None)

plt.scatter(
        sX[sY==py].iloc[:, 0],
        sX[sY==py].iloc[:, 1],
        c= sY[sY==py],
        s=15,
        cmap=ListedColormap(['yellow', 'red']),
        marker='v')

plt.scatter(
        sX[sY!=py].iloc[:, 0],
        sX[sY!=py].iloc[:, 1],
        s=15,
        c= sY[sY!=py],
        cmap=ListedColormap(['yellow', 'red']),
        marker='x')

ptx = np.linspace(0, 150, 2)
for s in (-1,0,1):
        pty = (-model.intercept_ + s- model.coef_[0][0]*ptx)/model.coef_[0][1]
        plt.plot(ptx,pty, color='black')

plt.show()


# 6. Реализуйте самостоятельно функцию predict(). При реализации можно использовать
# свойства support_ и dual_coef_ модели. Проверьте, совпадают ли предсказания, 
# сделанные вашей функцией и библиотечной.
print("\n---------- 6 ----------")
def predict(X, model):
        # L(a, b, x)=⟨a, x⟩ + b
        # a = ∑ λi * ci * xi
        # dual_coef содержит ci * λi => a = dual_coef @ X_sup

        X_sup = X.iloc[model.support_]
        a = model.dual_coef_[0] @ X_sup.values
        b = model.intercept_
        L = a @ X.values.T + b
        return L.flatten() > 0 


print("Предсказание модели:")
print(model.predict(X))
print("Предсказание по функции:")
print(predict(X, model))


# 7. Измените значения регуляризационного параметра C, который указывается 
# при создании модели. Как изменяется классификация в зависимости от C?
print("\n---------- 7 ----------")
x_min, x_max = X.iloc[:,0].min(), X.iloc[:,0].max()
y_min, y_max = X.iloc[:,1].min(), X.iloc[:,1].max()

fig, sub = plt.subplots(2, 2, figsize=(15, 10))

for i, C in enumerate((500, 100, 1, 0.01)):
        model = SVC(kernel = "linear", C = C)
        model.fit(X, y)

        ax = sub.flatten()[i]
        DecisionBoundaryDisplay.from_estimator(
                model,
                X,
                response_method="predict",
                grid_resolution=200,
                cmap=ListedColormap(['cyan','cornflowerblue']),
                ax=ax)
        
        ax.scatter(
                X["total_sulfur_dioxide"],
                X["volatile_acidity"],
                c=y,
                s=1,
                cmap=ListedColormap(['yellow', 'red']))

        ax.scatter(
                sX[sY==py].iloc[:, 0],
                sX[sY==py].iloc[:, 1],
                c= sY[sY==py],
                s=15,
                cmap=ListedColormap(['yellow', 'red']),
                marker='v')

        ax.scatter(
                sX[sY!=py].iloc[:, 0],
                sX[sY!=py].iloc[:, 1],
                s=15,
                c= sY[sY!=py],
                cmap=ListedColormap(['yellow', 'red']),
                marker='x')

        ptx = np.linspace(x_min, x_max)
        for s in (-1,0,1):
                pty = (-model.intercept_ + s - model.coef_[0][0]*ptx)/model.coef_[0][1]
                ax.plot(ptx,pty, color='black')

        ax.set_title("C = " + str(C))
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel(None)
        ax.set_ylabel(None)
plt.show()

print("Параметр регуляризации C отвечает за баланс между \n" \
"максимизацией ширины полосы и минимизацией суммарного штрафа.\n" \
"Чем больше С, тем уже полоса и меньше штраф.\n")


# 8. Измените вид ядра на радиальную базисную функцию (rbf). Поскольку ядро 
# стало нелинейным, из программы придется удалить все, что было сделано после четвертого шага.
print("\n---------- 8 ----------")
model = SVC(kernel = "rbf")
model.fit(X, y)
DecisionBoundaryDisplay.from_estimator(
        model,
        X,
        response_method="predict",
        grid_resolution=200,
        cmap=ListedColormap(['cyan','cornflowerblue']))
plt.scatter(
        X["total_sulfur_dioxide"],
        X["volatile_acidity"],
        c=y,
        s=1,
        cmap=ListedColormap(['yellow', 'red']))
plt.xlabel(None)
plt.ylabel(None)

sup = model.support_
sX = X.iloc[sup]
sY = y.iloc[sup]
py = model.predict(sX)

plt.scatter(
        sX[sY==py].iloc[:, 0],
        sX[sY==py].iloc[:, 1],
        c= sY[sY==py],
        s=15,
        cmap=ListedColormap(['yellow', 'red']),
        marker='v')

plt.scatter(
        sX[sY!=py].iloc[:, 0],
        sX[sY!=py].iloc[:, 1],
        s=15,
        c= sY[sY!=py],
        cmap=ListedColormap(['yellow', 'red']),
        marker='x')
plt.show()


# 9. Как видим, классификация выродилась. Почему это произошло? 
# Как это исправить? Ядро должно иметь вид rbf.
print("\n---------- 9 ----------")

print("В формуле РБФ используется евклидово расстояние, а оно очень\n" \
"чувствительно к масштабу признаков. В выборке разница масштабов большая (0-250 и 0-1.4).\n" \
"Для исправления необходимо выполнить стандартизацию выборки.")

X = StandardScaler().fit_transform(X)
model = SVC(kernel = "rbf")
model.fit(X, y)
DecisionBoundaryDisplay.from_estimator(
        model,
        X,
        response_method="predict",
        grid_resolution=200,
        cmap=ListedColormap(['cyan','cornflowerblue']))
plt.scatter(
        X[:, 0],
        X[:, 1],
        c=y,
        s=1,
        cmap=ListedColormap(['yellow', 'red']))
plt.xlabel(None)
plt.ylabel(None)

sup = model.support_
sX = X[sup]
sY = y.iloc[sup]
py = model.predict(sX)

plt.scatter(
        sX[sY==py][:, 0],
        sX[sY==py][:, 1],
        c= sY[sY==py],
        s=15,
        cmap=ListedColormap(['yellow', 'red']),
        marker='v')

plt.scatter(
        sX[sY!=py][:, 0],
        sX[sY!=py][:, 1],
        s=15,
        c= sY[sY!=py],
        cmap=ListedColormap(['yellow', 'red']),
        marker='x')
plt.show()