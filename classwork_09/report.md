## Задача 1. Линейная аппроксимация с выбросом

Условие. 

Даны 30 измерений:  x(i) ~ U(0, 10), y(i) = 3*x(i) + 2 + e, где e ~ N(0, 1.5). 

В одну из точек (i=15) подброшен выброс y(15) = y(15) + 20

### 1. Сгенерируйте данные с rng = np.random.default_rng(0)



```python
import numpy as np
import matplotlib.pyplot as plt


rng = np.random.default_rng(0)
n = 30
x = rng.uniform(0, 10, n)
y_true = 3.0 * x + 2.0
y = y_true + rng.normal(0, 1.5, n)

```

### 2. Постройте МНК-прямую по всем 30 точкам.



```python
def least_squares_linear(x, y):
    """
    Возвращает (a, b) для модели y = a*x + b по формулам нормальных уравнений.
    """
    n = len(x)
    sum_x = np.sum(x)
    sum_y = np.sum(y)
    sum_xx = np.sum(x * x)
    sum_xy = np.sum(x * y)
    a = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x ** 2)
    b = (sum_y - a * sum_x) / n
    return a, b


a, b = least_squares_linear(x, y)
print(f"МНК (вручную): y = {a:.4f} x + {b:.4f}")

```

    МНК (вручную): y = 2.9964 x + 2.4332
    

3. Повторите МНК без выброса (30-я точка исключена).



```python

y1 = y.copy()
y1[15] -= 20
a1, b1 = least_squares_linear(x, y1)
print(f"МНК (вручную) без выброса: y = {a1:.4f} x + {b1:.4f}")


```

    МНК (вручную) без выброса: y = 3.2347 x + 0.4936
    

### 4. Сравните коэффициенты   в обоих случаях. Заполните таблицу:



```python
y_pred = a * x + b
residuals = y - y_pred
ss_res = np.sum(residuals ** 2)
ss_tot = np.sum((y - y.mean()) ** 2)
r2 = 1 - ss_res / ss_tot
rmse = np.sqrt(ss_res / n)

y_pred1 = a1 * x + b1
residuals1 = y1 - y_pred1
ss_res1 = np.sum(residuals1 ** 2)
ss_tot1 = np.sum((y1 - y1.mean()) ** 2)
r21 = 1 - ss_res1 / ss_tot1
rmse1 = np.sqrt(ss_res1 / n)

print( "| Случай      | a       | b       | R²  | RMSE |")
print( "| ----------- | ------- | ------- | --- | --- |")
print(f"| С выбросом  | {a} | {b} | {r2:.4f} | {rmse:.4f} |")
print(f"| Без выброса | {a1} | {b1} | {r21:.4f} | {rmse1:.4f} |")
print(f"| Истина | {3.0} | {2.0} | {'--'} | {1.5} |")

```

    | Случай      | a       | b       | R²  | RMSE |
    | ----------- | ------- | ------- | --- | --- |
    | С выбросом  | 2.99642001587614 | 2.4332471005770193 | 0.9786 | 1.4047 |
    | Без выброса | 3.2346570137558004 | 0.49355599849274845 | 0.8715 | 3.9357 |
    | Истина | 3.0 | 2.0 | -- | 1.5 |
    


5. Постройте два графика остатков — для обоих случаев. Обратите внимание: где остаток в точке выброса?



```python
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
# левый: точки и прямая
axes[0][0].scatter(x, y, alpha=0.6, color='steelblue', label='наблюдения')
axes[0][0].plot(x, y_pred, 'r-', lw=2, label=f'МНК: y = {a:.3f}x + {b:.3f}')
axes[0][0].plot(x, y_true, 'g--', lw=1, alpha=0.7, label='истина')
axes[0][0].set_xlabel('x')
axes[0][0].set_ylabel('y')
axes[0][0].set_title(f'Линейная аппроксимация, R² = {r2:.4f}')
axes[0][0].grid(True, alpha=0.3)
axes[0][0].legend()
# правый: остатки от прогноза
axes[0][1].scatter(y_pred, residuals, alpha=0.6, color='crimson')
axes[0][1].axhline(0, color='black', lw=1, linestyle='--')
axes[0][1].set_xlabel('прогноз ŷ')
axes[0][1].set_ylabel('остаток y − ŷ')
axes[0][1].set_title('График остатков')
axes[0][1].grid(True, alpha=0.3)


# левый: точки и прямая
axes[1][0].scatter(x, y, alpha=0.6, color='steelblue', label='наблюдения')
axes[1][0].plot(x, y_pred1, 'r-', lw=2, label=f'МНК: y = {a1:.3f}x + {b1:.3f}')
axes[1][0].plot(x, y_true, 'g--', lw=1, alpha=0.7, label='истина')
axes[1][0].set_xlabel('x')
axes[1][0].set_ylabel('y')
axes[1][0].set_title(f'Линейная аппроксимация, R² = {r21:.4f}')
axes[1][0].grid(True, alpha=0.3)
axes[1][0].legend()
# правый: остатки от прогноза
axes[1][1].scatter(y_pred1, residuals1, alpha=0.6, color='crimson')
axes[1][1].axhline(0, color='black', lw=1, linestyle='--')
axes[1][1].set_xlabel('прогноз ŷ')
axes[1][1].set_ylabel('остаток y − ŷ')
axes[1][1].set_title('График остатков')
axes[1][1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

```


    
![png](report_files/report_9_0.png)
    



### 6. Вывод :
Эксперимент показал, что даже одна точка-выброс может заметно повлиять на результат метода наименьших квадратов. При наличии выброса изменяются коэффициенты наклона и свободного члена прямой, а также ухудшаются показатели R² и RMSE. Это подтверждает чувствительность МНК к выбросам, поскольку метод минимизирует сумму квадратов отклонений и большие ошибки получают больший вес. Уменьшить влияние выбросов можно с помощью робастных методов регрессии, например метода наименьших абсолютных отклонений.


## Задача 2. Выбор модели: линейная или квадратичная
Условие. Даны 40 измерений: x(i) ~ U(-5, 5), истинная зависимость y(i) = 0.5*x(i)^2 + x(i) + 3 + e(i) где  e(i) ~ N(0.1)

### 1. Сгенерируйте данные с rng = np.random.default_rng(1)



```python
rng = np.random.default_rng(1)
n = 40
x = rng.uniform(-5, 5, n)
y_true = 0.5 * x**2 + x + 3
y = y_true + rng.normal(0, 1, n)

```

### 2. Постройте линейную модель у = ax + b  методом МНК. Посчитайте  R^2 , RMSE.



```python
a, b = least_squares_linear(x, y)
print(f"МНК (вручную): y = {a:.4f} x + {b:.4f}")

y_pred = a * x + b
residuals = y - y_pred
ss_res = np.sum(residuals ** 2)
ss_tot = np.sum((y - y.mean()) ** 2)
r2 = 1 - ss_res / ss_tot
rmse = np.sqrt(ss_res / n)

print(f"R² = {r2:.4f}")
print(f"RMSE = {rmse:.4f}")

```

    МНК (вручную): y = 1.1350 x + 6.9234
    R² = 0.4068
    RMSE = 3.9047
    


### 3. Постройте квадратичную модель методом МНК ( np.polyfit(x, y, deg=2) ) Посчитайте  R^2, RMSE.




```python
a1, b1, c1 =  np.polyfit(x, y, deg=2)

print(f"МНК : y = {a1:.4f}x^2 + {b1:.4f}x + {c1:.4f}")

y_pred1 = a1 * x**2 + b1 * x + c1
residuals1 = y - y_pred1
ss_res1 = np.sum(residuals1 ** 2)
ss_tot1 = np.sum((y - y.mean()) ** 2)
r21 = 1 - ss_res1 / ss_tot1
rmse1 = np.sqrt(ss_res1 / n)

print(f"R² = {r21:.4f}")
print(f"RMSE = {rmse1:.4f}")

```

    МНК : y = 0.4895x^2 + 0.9377x + 2.9538
    R² = 0.9807
    RMSE = 0.7040
    



4. Постройте кубическую модель (deg=3). Посчитайте  , RMSE. Улучшилась ли она существенно по сравнению с квадратичной?



```python
a2, b2, c2, d2 =  np.polyfit(x, y, deg=3)

print(f"МНК : y = {a2:.4f}x^3 + {b2:.4f}x^2 + {c2:.4f}x  + {d2:.4f}")

y_pred2 = a2 * x**2 + b2 * x + c2
residuals2 = y - y_pred2
ss_res2 = np.sum(residuals2 ** 2)
ss_tot2 = np.sum((y - y.mean()) ** 2)
r22 = 1 - ss_res2 / ss_tot2
rmse2 = np.sqrt(ss_res2 / n)

print(f"R² = {r22:.4f}")
print(f"RMSE = {rmse2:.4f}")

```

    МНК : y = -0.0177x^3 + 0.4946x^2 + 1.2158x  + 2.9688
    R² = -1.1041
    RMSE = 7.3537
    



### 5. Заполните таблицу:

| Модель       | R^2   | RMSE  | Совпадает с истинными коэффициентами? |
| ------------ | ----- | ------- | --- |
| Линейная     | 0.4068 | 3.9047 | - |
| Квадратичная |  0.9807 | 0.7040 | почти совпадает |
| Кубическая   | -1.1041 | 7.3537 | - |
| Истина       | —     | 1.0 |  |


### 6. Постройте два графика остатков: для линейной и квадратичной модели. На каком графике видна систематика (параболическая дуга)?



```python

# Плотная сетка для построения гладких линий
x_plot = np.linspace(x.min(), x.max(), 300)

# Значения моделей на плотной сетке
y_linear_plot = a * x_plot + b
y_quad_plot = a1 * x_plot**2 + b1 * x_plot + c1
y_cubic_plot = a2 * x_plot**3 + b2 * x_plot**2 + c2 * x_plot + d2

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Исходные данные и три модели
axes[0][0].scatter(x, y, alpha=0.6, color='steelblue',
                   label='Наблюдения')
axes[0][0].plot(x_plot, y_true[np.argsort(x)] if False else
                0.5*x_plot**2 + x_plot + 3,
                'g--', lw=2, label='Истинная функция')
axes[0][0].plot(x_plot, y_linear_plot, 'r-', label='Линейная')
axes[0][0].plot(x_plot, y_quad_plot, 'b-', label='Квадратичная')
axes[0][0].plot(x_plot, y_cubic_plot, 'orange',
                label='Кубическая')

axes[0][0].set_title('Сравнение моделей')
axes[0][0].set_xlabel('x')
axes[0][0].set_ylabel('y')
axes[0][0].grid(True, alpha=0.3)
axes[0][0].legend()

# 2. Остатки линейной модели
axes[0][1].scatter(x, residuals, color='crimson')
axes[0][1].axhline(0, color='black', linestyle='--')
axes[0][1].set_title('Остатки линейной модели')
axes[0][1].set_xlabel('x')
axes[0][1].set_ylabel('y - ŷ')
axes[0][1].grid(True, alpha=0.3)

# 3. Остатки квадратичной модели
axes[1][0].scatter(x, residuals1, color='crimson')
axes[1][0].axhline(0, color='black', linestyle='--')
axes[1][0].set_title('Остатки квадратичной модели')
axes[1][0].set_xlabel('x')
axes[1][0].set_ylabel('y - ŷ')
axes[1][0].grid(True, alpha=0.3)

# 4. Остатки кубической модели
axes[1][1].scatter(x, residuals2, color='crimson')
axes[1][1].axhline(0, color='black', linestyle='--')
axes[1][1].set_title('Остатки кубической модели')
axes[1][1].set_xlabel('x')
axes[1][1].set_ylabel('y - ŷ')
axes[1][1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

```


    
![png](report_files/report_20_0.png)
    


### 7. Вывод:

Для описания исходных данных наиболее подходящей оказалась квадратичная модель, поскольку истинная зависимость имеет параболическую форму. Линейная модель не учитывает кривизну функции, поэтому на графике её остатков заметна систематическая параболическая дуга. Переход к квадратичной модели существенно уменьшает ошибку и устраняет выраженную систематику в остатках. Кубическая модель практически не улучшает результат по сравнению с квадратичной, поскольку дополнительная степень полинома не требуется для описания исходной зависимости. Таким образом, графики остатков и показатели R² и RMSE помогают выбрать модель, которая лучше соответствует данным.

