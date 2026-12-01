import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

avo = pd.read_csv('avocado.csv', index_col='Id')

avo['Date'] = pd.to_datetime(avo['Date'])

minDate = min(avo['Date'])
avo['days'] = (avo['Date'] - minDate).dt.days

# 1. Пропуски в данных. На первый взгляд пропусков нет. Однако, надо
# проверить, верно ли, что для каждого региона, каждого вида авокадо и даты
# в таблице есть запись.
# Найдите количество различных дат в данных. Выведите полученное число
# Сгруппируйте данные по регионам и видам авокадо и постройте таблицу в которой
# для каждого региона и вида авокадо записано количество записей каждого вида.
# Найдите регионы в которых количество записей меньше чем количество дат.
# Выведите список найденных регионов.
print('------ 1 ------')
print("Количество дат ",avo['Date'].nunique())
tbl = avo.groupby(['region','type'], as_index=False).agg({'Date':'count'})
print(tbl)
print(tbl[tbl['Date']!=169], '\n\n')

# 2. Для найденного региона и вида авокадо найдите все отсутствующие даты
# Для этого надо отобрать все существующие даты для найденного региона
# и вида авокадо и создать из них множество (set)
# Далее создать Series из всех различных дат в данных. Можно использовать 
# метод unique() или индексы из таблицы, возвращенной методом value_counts().
# Далее можно использовать метод isin из класса Series. Оператор ~ позволяет сделать
# поэлементное отрицание для Series из логических значений. Возможны и другие решения.
# Формат вывода может отличаться.
print('------ 2 ------')
reg = avo[(avo['region']=='WestTexNewMexico')&(avo['type']=='organic')]
reg_date = set(reg['Date'].unique())
unique_date = pd.Series(avo['Date'].unique())
ans = unique_date[-unique_date.isin(reg_date)]
print(ans, '\n\n')
# 3. Для каждой даты и вида авокадо найдите минимальную, максимальную
# и среднюю цены по регионам (в таблице 5 колонок: Date, type, MinPrice, MaxPrice, MeanPrice)
# Переименовать столбцы можно при помощи свойства columns.
# Для проверки выведите первые пять записей при помощи метода head()
print('------ 3 ------')
prices = avo.groupby(['Date','type'], as_index=False).agg({'AveragePrice':['min','max','mean']})
prices.columns=['Date', 'type', 'MinPrice', 'MaxPrace', 'MeanPrice']
print(prices.head(),'\n\n')

# 4. На основе полученной таблицы из предыдущего задания сделайте таблицу
# в которой индексом будет дата и будет 6 колонок в которых для каждой даты
# будет записана максимальная, минимальная и средняя цена для conventional
# авокадо и для organic авокадо.
# Сначала можно разбить таблицу на две по полю type. Далее можно
# использовать метод set_index для установки столбца 'Date' в качестве индекса.
# Объединить таблицы можно при помощи метода join. Используйте параметры lsuffix и rsuffix.
# Для проверки выведите первые пять записей таблицы.
print('------ 4 ------')
prices.set_index(['Date'],inplace=True)
conv = prices[prices['type']=='conventional']
org = prices[prices['type']=='organic']
print(conv.head(), '\n',org.head())
conv.drop(columns='type',inplace=True)
org.drop(columns='type',inplace=True)
prices=conv.join(org,lsuffix='_conv',rsuffix='_org')
print(prices.head(),'\n\n')
# 5. Постройте графики изменения цен на авокадо (В одном окне 6 графиков)
print('------ 5 ------')
pivot_prices = prices.sort_index()
plt.figure(figsize=(15, 8))
colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
for i, col in enumerate(pivot_prices.columns):
    plt.plot(pivot_prices.index, pivot_prices[col], color=colors[i], linewidth=2, label=col)

plt.title('Изменение цен на авокадо по датам', fontsize=16)
plt.xlabel('Дата', fontsize=12)
plt.ylabel('Цена', fontsize=12)
plt.legend(fontsize=10, loc='upper right')
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
# 6. Создайте таблицу, в которой для каждой даты будет хранится суммарный объем продаж по всем регионам
# для каждого типа авокадо. В таблице должно быть два столбца: Total Volume Org и Total Volume Conv.
# Дата должна быть индексом. Для проверки выведите графики изменения суммарного объема продаж по датам.
print('------ 6 ------')
grp_volume = avo.groupby(['Date', 'type'])
total_volume = grp_volume.agg(
    TotalVolume=pd.NamedAgg('Total Volume', 'sum')
).reset_index()

org_volume = total_volume[total_volume['type'] == 'organic'].copy()
conv_volume = total_volume[total_volume['type'] == 'conventional'].copy()

org_volume = org_volume.set_index('Date')
conv_volume = conv_volume.set_index('Date')

org_volume = org_volume.drop('type', axis=1)
conv_volume = conv_volume.drop('type', axis=1)

org_volume.columns = ['Total Volume Org']
conv_volume.columns = ['Total Volume Conv']

total_volume_pivot = org_volume.join(conv_volume)
total_volume_pivot = total_volume_pivot.sort_index()

plt.figure(figsize=(15, 8))
plt.plot(total_volume_pivot.index, total_volume_pivot['Total Volume Org'], 
         color='green', linewidth=2, label='Organic')
plt.plot(total_volume_pivot.index, total_volume_pivot['Total Volume Conv'], 
         color='blue', linewidth=2, label='Conventional')

plt.title('Суммарный объем продаж по датам', fontsize=16)
plt.xlabel('Дата', fontsize=12)
plt.ylabel('Объем продаж', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 7. Создайте таблицу, в которой для каждого региона и типа авокадо будет хранится максимальная
# стоимость только по тем дням, когда объем продаж был выше среднего. Для решения задачи используйте
# метод apply. Для проверки выведите первые восемь записей таблицы.
print('------ 7 ------')
grp = avo.groupby(['region', 'type'])

def max_price_above_avg(group):
    # Средний объем продаж 
    meanvol = group['Total Volume'].mean()
    # дни с объемом выше среднего
    above_avg = group[group['Total Volume'] > meanvol]
    return above_avg['AveragePrice'].max()
result = grp.apply(max_price_above_avg, include_groups=False).reset_index()
result.columns = ['region', 'type', 'max_price']
print(result.head(8))

# 8. Отберите из набора данных строки с type==conventional. Сгруппируйте данные по дате. Для 
# каждой даты найдите среднюю, медианную и средневзвешенную цену на авокадо.
# Постройте графики изменения цен.
print('------ 8 ------')

# Отбираем только conventional
conv_data = avo[avo['type'] == 'conventional'].copy()
def calc_stats(group):
    mean_price = group['AveragePrice'].mean()
    median_price = group['AveragePrice'].median()
    # Средневзвешенное = сумма(цена * объем) / сумма(объема)
    weighted_price = (group['AveragePrice'] * group['Total Volume']).sum() / group['Total Volume'].sum()
    return pd.Series({
        'mean_price': mean_price,
        'median_price': median_price,
        'weighted_price': weighted_price
    })

# Группируем по дате и применяем функцию
grp_conv = conv_data.groupby('Date')
conv_stats = grp_conv.apply(calc_stats, include_groups=False).reset_index()

conv_stats = conv_stats.set_index('Date')
conv_stats = conv_stats.sort_index()

# График изменения цен 
plt.figure(figsize=(15, 8))
plt.plot(conv_stats.index, conv_stats['mean_price'], color='blue', linewidth=2, label='Средняя цена')
plt.plot(conv_stats.index, conv_stats['median_price'], color='red', linewidth=2, label='Медианная цена')
plt.plot(conv_stats.index, conv_stats['weighted_price'], color='green', linewidth=2, label='Средневзвешенная цена')

plt.title('Сравнение цен на conventional авокадо', fontsize=16)
plt.xlabel('Дата', fontsize=12)
plt.ylabel('Цена', fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
#для каждого качества найти среднее значение летучих веществ
