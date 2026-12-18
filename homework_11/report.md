# Домашнее задание

## Аппроксимация и метод наименьших квадратов

Функция из лекции и я добавил второую для взвешанного


```python
import numpy as np
import matplotlib.pyplot as plt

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

def weighted_least_squares_linear(x, y, w):
    """
    Возвращает (a, b) для модели y = a*x + b по формулам взвешенных нормальных уравнений.
    w — массив весов (w = 1 / sigma**2).
    """
    sum_w = np.sum(w)
    sum_wx = np.sum(w * x)
    sum_wy = np.sum(w * y)
    sum_wxx = np.sum(w * x * x)
    sum_wxy = np.sum(w * x * y)
    
    a = (sum_w * sum_wxy - sum_wx * sum_wy) / (sum_w * sum_wxx - sum_wx ** 2)
    b = (sum_wy - a * sum_wx) / sum_w
    return a, b


```

## Задача 1. Взвешенный МНК: точки разной точности

![](screens/01_task1_1.png)


```python
from IPython.display import display, Markdown

f = lambda x: 4*x - 1

rng = np.random.default_rng(3)
n = 25
x = rng.uniform(0, 10, n)
y_true = f(x)
y = y_true + np.concatenate((rng.normal(0, 0.5, 10), rng.normal(0, 3.0, n-10)))
weights = 1 / (np.concatenate((np.full(10, 0.5), np.full(n - 10, 3.0))))**2

a, b = least_squares_linear(x, y)
print(f"МНК (обычный): y = {a:.4f} x + {b:.4f}")

a1, b1 = weighted_least_squares_linear(x, y, weights)
print(f"МНК (взвешанный): y = {a1:.4f} x + {b1:.4f}")

y_pred = a * x + b
residuals = y - y_pred
ss_res = np.sum(residuals ** 2)
ss_tot = np.sum((y - y.mean()) ** 2)
r2 = 1 - ss_res / ss_tot
rmse = np.sqrt(ss_res / n)

y_pred1 = a1 * x + b1
residuals1 = y - y_pred1
ss_res1 = np.sum(residuals1 ** 2)
r21 = 1 - ss_res1 / ss_tot
rmse1 = np.sqrt(ss_res1 / n)

tab = [
    "| Случай      | a       | b       | R²  | RMSE |",
     "| ----------- | ------- | ------- | --- | --- |",
    f"| Обычный МНК | {a:.4f} | {b:.4f} | {r2:.4f} | {rmse:.4f} |",
    f"| Взвешенный МНК | {a1:.4f} | {b1:.4f} | {r21:.4f} | {rmse1:.4f} |",
    f"| Истина | {4.0} | {-1.0} | {'--'} | {'--'} |",
]

display(Markdown('\n'.join(tab)))

```

    МНК (обычный): y = 3.9572 x + -0.8376
    МНК (взвешанный): y = 3.9296 x + -0.5803



| Случай      | a       | b       | R²  | RMSE |
| ----------- | ------- | ------- | --- | --- |
| Обычный МНК | 3.9572 | -0.8376 | 0.9466 | 2.6213 |
| Взвешенный МНК | 3.9296 | -0.5803 | 0.9465 | 2.6255 |
| Истина | 4.0 | -1.0 | -- | -- |


### 5. Постройте график: точки (с разными маркерами для двух групп), обе прямые, истинная прямая.




```python
fig, axes = plt.subplots(1, 1, figsize=(14, 10))
axes.scatter(x, y, alpha=0.6, color='steelblue', label='наблюдения')
axes.plot(x, y_pred, 'r-', lw=2, label=f'МНК обычный: y = {a:.3f}x + {b:.3f}')
axes.plot(x, y_pred1, 'b-', lw=2, label=f'МНК взвешанный: y = {a1:.3f}x + {b1:.3f}')
axes.plot(x, y_true, 'g--', lw=1, alpha=0.7, label='истина')
axes.set_xlabel('x')
axes.set_ylabel('y')
axes.set_title('Линейная аппроксимация МНК обычный и взвешанный')
axes.grid(True, alpha=0.3)
axes.legend()

plt.tight_layout()
plt.show()

```


    
![png](report_files/report_5_0.png)
    


### 6.Постройте график остатков для обоих методов. Обратите внимание: где разброс остатков больше?


```python
fig, axes = plt.subplots(2, 1, figsize=(14, 10))

axes[0].scatter(y_pred, residuals, alpha=0.6, color='crimson')
axes[0].axhline(0, color='black', lw=1, linestyle='--')
axes[0].set_xlabel('прогноз ŷ')
axes[0].set_ylabel('остаток y − ŷ')
axes[0].set_title('График остатков обычный МНК')
axes[0].grid(True, alpha=0.3)

axes[1].scatter(y_pred1, residuals1, alpha=0.6, color='crimson')
axes[1].axhline(0, color='black', lw=1, linestyle='--')
axes[1].set_xlabel('прогноз ŷ')
axes[1].set_ylabel('остаток y − ŷ')
axes[1].set_title('График остатков взвешанный МНК')
axes[1].grid(True, alpha=0.3)

```


    
![png](report_files/report_7_0.png)
    


В результате эксперимента обычный и взвешенный МНК дали близкие коэффициенты, однако взвешенный МНК незначительно изменил их в сторону истинных значений. Истинная модель имеет коэффициенты a=4, b=-1, а полученные значения обоих методов достаточно близки к ним. Взвешенный МНК является более разумным методом при различной точности измерений, поскольку он учитывает надёжность каждой точки и придаёт больший вес более точным измерениям. В основе метода лежит предположение, что ошибки измерений имеют разную дисперсию, а веса обратно пропорциональны дисперсии ошибок $w_i=1/\sigma_i^2$.


## Задача 2. Полиномиальная аппроксимация: подбор степени

![](screens/01_task2_1.png)



```python
f = lambda x: x**3 - 2*x**2 + x + 5

rng = np.random.default_rng(4)
n = 50
x = rng.uniform(0, 10, n)
y_true = f(x)
y = y_true + rng.normal(0, 2.0, n)

a = []
y_pred = []
residuals = []
r2 = []
rmse = []

ss_tot = np.sum((y - y.mean()) ** 2)

tab = [
    '| Степень | R² | RMSE | Коэффициенты |',
    '| --- | --- | --- | --- |'
]

for p in range(1, 6):
    k = np.polyfit(x, y, p)
    a.append(k)
    y_pred.append(np.polyval(k, x))
    residuals.append(y - y_pred[-1])
    ss_res = np.sum(residuals[-1] ** 2)
    r2.append(1 - ss_res / ss_tot)
    rmse.append(np.sqrt(ss_res / n))
    with np.printoptions(precision=3):
        tab.append(f'{p} | {r2[-1]:.4f} | {rmse[-1]:.4f} | {k}')
display(Markdown('\n'.join(tab)))

```


| Степень | R² | RMSE | Коэффициенты |
| --- | --- | --- | --- |
1 | 0.8637 | 98.4557 | [  90.422 -270.849]
2 | 0.9974 | 13.6826 | [ 14.564 -76.772  99.529]
3 | 0.9999 | 2.0507 | [ 1.016 -2.228  1.832  4.191]
4 | 0.9999 | 2.0470 | [ 3.848e-03  9.327e-01 -1.613e+00  8.962e-02  5.691e+00]
5 | 0.9999 | 2.0466 | [-5.085e-04  1.736e-02  8.011e-01 -1.040e+00 -9.902e-01  6.369e+00]



```python
fig, axes = plt.subplots(1, 1, figsize=(14, 10))
axes.scatter(x, y, alpha=0.6, color='steelblue', label='наблюдения')

# Плотная сетка для построения гладких линий
x_plot = np.linspace(x.min(), x.max(), 300)
clr = ['r-', 'g-', 'b-', 'y-', 'black']
for i, p in enumerate(range(1, 6)):
    y_plot = np.polyval(a[i], x_plot)
    axes.plot(x_plot, y_plot, clr[i], lw=2, label=f'МНК полиномом степени {p}')
y_plot = f(x_plot)
axes.plot(x_plot, y_plot, 'g--', lw=1, alpha=0.7, label='истина')
axes.set_xlabel('x')
axes.set_ylabel('y')
axes.set_title('Линейная аппроксимация МНК обычный и взвешанный')
axes.grid(True, alpha=0.3)
axes.legend()

plt.tight_layout()
plt.show()

```


    
![png](report_files/report_11_0.png)
    


### 5. Постройте графики остатков для степеней 1, 3, 5. На каком видна систематика?


```python
fig, axes = plt.subplots(3, 1, figsize=(14, 15))

for i, p in enumerate((1, 3, 5)):
    axes[i].scatter(y_pred[p-1], residuals[p-1], alpha=0.6, color='crimson')
    axes[i].axhline(0, color='black', lw=1, linestyle='--')
    axes[i].set_xlabel('прогноз ŷ')
    axes[i].set_ylabel('остаток y − ŷ')
    axes[i].set_title(f'График остатков МНК степень {p}')
    axes[i].grid(True, alpha=0.3)

```


    
![png](report_files/report_13_0.png)
    


Увеличение степени полинома не всегда улучшает качество модели, поскольку при слишком высокой степени она начинает подстраиваться не только под основную зависимость, но и под случайный шум в данных. В результате коэффициенты могут принимать большие или нестабильные значения, а модель становится чувствительной к небольшим изменениям исходных данных. Это называется переобучением. Несмотря на небольшое уменьшение RMSE при переходе от третьей степени к пятой, улучшение практически отсутствует, а коэффициенты полинома пятой степени становятся менее устойчивыми.

Наиболее подходящей для данного набора данных является полиномиальная модель третьей степени, поскольку исходная функция также является кубическим полиномом. Для неё получено $R^2=0.9999$ и $RMSE=2.0507$, что свидетельствует о хорошем качестве аппроксимации. Увеличение степени до пяти практически не улучшает показатели, но приводит к появлению дополнительных коэффициентов, которые могут сделать модель менее устойчивой. Переобучение можно заметить по незначительному улучшению RMSE и $R^2$, а также по нестабильности коэффициентов и поведению графика остатков. При x=4 полином пятой степени даст значение, близкое к истинной функции, однако это не гарантирует точности предсказаний на других данных, особенно за пределами исследуемого диапазона.

## Задача 3. Многомерная линейная регрессия

![](screens/03_task3_1.png)


```python
f = lambda x1, x2: 2*x1 + 3*x2 + 4

rng = np.random.default_rng(5)
n = 100
x1 = rng.uniform(0, 5, n)
x2 = rng.uniform(0, 5, n)
y_true = f(x1, x2)
y = y_true + rng.normal(0, 1.0, n)

X = np.column_stack([np.ones(n), x1, x2])

b = np.linalg.inv(X.T @ X) @ X.T @ y

b1 = np.linalg.lstsq(X, y)[0]

bt = [4, 2, 3]

tab = [
    '| Коэффициент | МНК | NumPy | Истина | Ошибка |',
    '| --- | --- | --- | --- | --- |'
]
for i in range(3):
    tab.append(f'| β{i} | {b[i]:.4f} | {b1[i]:.4f} | {bt[i]:.4f} | {abs(b[i] - bt[i]):.4f} |')

display(Markdown('\n'.join(tab)))


```


| Коэффициент | МНК | NumPy | Истина | Ошибка |
| --- | --- | --- | --- | --- |
| β0 | 4.0334 | 4.0334 | 4.0000 | 0.0334 |
| β1 | 1.9172 | 1.9172 | 2.0000 | 0.0828 |
| β2 | 3.0833 | 3.0833 | 3.0000 | 0.0833 |


### 5. Посчитайте R² и RMSE.



```python
y_pred = b[1]*x1 + b[2]*x2 + b[0]
residuals = y - y_pred
ss_res = np.sum(residuals ** 2)
ss_tot = np.sum((y - y.mean()) ** 2)
r2 = 1 - ss_res / ss_tot
rmse = np.sqrt(ss_res / n)

print(f'R² = {r2:.4f}')
print(f'RMSE = {rmse:.4f}')

```

    R² = 0.9712
    RMSE = 0.9454


### 6. Постройте график: по оси X — прогноз ŷ, по оси Y — наблюдение y. Идеальное совпадение — прямая y = ŷ. 


```python
fig, axes = plt.subplots(1, 1, figsize=(14, 10))

axes.scatter(y_pred, y, alpha=0.6, color='crimson', label='?')
axes.axline((15, 15), slope=1, color='black', lw=1, linestyle='--', label='Идеальное совпадение')
axes.set_xlabel('прогноз ŷ')
axes.set_ylabel('наблюдение y')
axes.set_title('График ?')
axes.grid(True, alpha=0.3)
axes.legend()

plt.tight_layout()
plt.show()

```


    
![png](report_files/report_20_0.png)
    


очки на графике расположены достаточно близко к прямой идеального совпадения $y=\hat{y}$. Это говорит о том, что модель достаточно хорошо предсказывает значения, а небольшие отклонения обусловлены случайным шумом в исходных данных.

### 7. Постройте график остатков


```python
fig, axes = plt.subplots(1, 1, figsize=(14, 10))

axes.scatter(y_pred, residuals, alpha=0.6, color='crimson')
axes.axhline(0, color='black', lw=1, linestyle='--')
axes.set_xlabel('прогноз ŷ')
axes.set_ylabel('остаток y − ŷ')
axes.set_title('График остатков')
axes.grid(True, alpha=0.3)

```


    
![png](report_files/report_23_0.png)
    


### Вывод

МНК обобщается с одной переменной на две путём добавления новых столбцов признаков в матрицу X. Формула $beta=(X^TX)^{-1}X^Ty$ остаётся неизменной, поскольку она применима к линейной регрессии с произвольным количеством признаков. В результате эксперимента получены коэффициенты, близкие к истинным значениям: $beta_0=4.0334$, $beta_1=1.9172$, 
$beta_2=3.0833$. Значения $R^2=0.9712$ и $RMSE=0.9454$ показывают, что модель достаточно хорошо описывает исходные данные. Первый столбец матрицы X, состоящий из единиц, необходим для вычисления свободного коэффициента $beta_0$; без него модель не имела бы свободного члена и прямая регрессии была бы вынуждена проходить через начало координат.
