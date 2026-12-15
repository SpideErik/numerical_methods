# Домашнее задание

## Интерполяция по табличным данным

Функции из лекции

```python
# ── Линейная интерполяция ──────────────────────────────────
def linear_interp(x_nodes, y_nodes, x):
    """
    Кусочно-линейная интерполяция.
    Ищет отрезок [x_i, x_{i+1}], содержащий x, и вычисляет y на прямой.
    """
    for i in range(len(x_nodes) - 1):
        if x_nodes[i] <= x <= x_nodes[i + 1]:
            t = (x - x_nodes[i]) / (x_nodes[i + 1] - x_nodes[i])
            return y_nodes[i] + t * (y_nodes[i + 1] - y_nodes[i])
    raise ValueError(f"x={x} вне диапазона [{x_nodes[0]}, {x_nodes[-1]}]")

# ── Полином Лагранжа ───────────────────────────────────────
def lagrange(x_nodes, y_nodes, x):
    """
    Интерполяционный полином Лагранжа.
    Суммирует y_i * L_i(x), где L_i(x) = prod_{j != i} (x - x_j)/(x_i - x_j).
    """
    n = len(x_nodes)
    result = 0.0
    for i in range(n):
        L_i = 1.0
        for j in range(n):
            if i != j:
                L_i *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * L_i
    return result

```

## Задача 1

![](screens/01_task1_1.png)

```python
import numpy as np
import matplotlib.pyplot as plt

f = lambda x: np.exp(x)

# исходные данные
x_table = np.arange(0.0, 3.1, 0.5)
y_table = np.array([1.000, 1.649, 2.718, 4.482, 7.389, 12.182, 20.086])

x_test = np.arange(0.25, 2.76, 0.5)

print("\nВосстановленные значения:")
print(f"{'x':>6} | {'exp(x)':>10} | {'линейно':>10} | {'Лагранж':>10} | {'ошибка лин':>12} | {'ошибка Лагр':>12}")
print("-" * 75)

for x in x_test:
    true_val = f(x) # «эталон»
    lin = linear_interp(x_table, y_table, x)
    lag = lagrange(x_table, y_table, x)
    err_lin = abs(lin - true_val)
    err_lag = abs(lag - true_val)
    print(f"{x:>6.2f} | {true_val:>10.6f} | {lin:>10.6f} | {lag:>10.6f} | {err_lin:>12.2e} | {err_lag:>12.2e}")

```

![](screens/02_task1_2.png)

```python
x_dense = np.linspace(x_table[0], x_table[-1], 300)
y_linear = np.array([linear_interp(x_table, y_table, x) for x in x_dense])
y_lagrange = np.array([lagrange(x_table, y_table, x) for x in x_dense])

plt.figure(figsize=(10, 6))
plt.plot(x_dense, f(x_dense), 'k--', lw=1, label='exp(x) — истина')
plt.plot(x_dense, y_linear, 'b-', lw=2, label='линейная интерполяция')
plt.plot(x_dense, y_lagrange, 'r-', lw=1.5, label='полином Лагранжа')
plt.plot(x_table, y_table, 'ko', markersize=8, label='узлы таблицы')
plt.axhline(0, color='gray', lw=0.5)
plt.grid(True, alpha=0.3)
plt.legend()
plt.title('Интерполяция табличных данных')
plt.xlabel('x')
plt.ylabel('y')
plt.tight_layout()
plt.show()

```

Полином Лагранжа оказался значительно точнее линейной интерполяции. В проведённом эксперименте его абсолютная погрешность составила примерно от $5.1 \cdot 10^{-5}$ до $6.6 \cdot 10^{-4}$, тогда как у линейной интерполяции — от 0.04 до 0.49. Таким образом, полином Лагранжа оказался точнее примерно в 500–800 раз. При этом линейная интерполяция демонстрирует ожидаемую зависимость погрешности от шага $O(h^2)$, поскольку при уменьшении шага точность такого метода повышается.

## Задача 2

![](screens/01_task2_1.png)

```python
f = lambda x: np.abs(x)

# исходные данные
x_table = np.arange(-2.0, 2.1, 0.5)
y_table = f(x_table)

x_test = np.array([-1.75, -0.75, -0.25, 0.25, 0.75, 1.75])

print("\nВосстановленные значения:")
print(f"{'x':>6} | {'|x|':>10} | {'линейно':>10} | {'Лагранж':>10} | {'ошибка лин':>12} | {'ошибка Лагр':>12}")
print("-" * 75)

for x in x_test:
    true_val = f(x) # «эталон»
    lin = linear_interp(x_table, y_table, x)
    lag = lagrange(x_table, y_table, x)
    err_lin = abs(lin - true_val)
    err_lag = abs(lag - true_val)
    print(f"{x:>6.2f} | {true_val:>10.6f} | {lin:>10.6f} | {lag:>10.6f} | {err_lin:>12.2e} | {err_lag:>12.2e}")

```

![](screens/02_task2_2.png)

```python
x_dense = np.linspace(x_table[0], x_table[-1], 300)
y_linear = np.array([linear_interp(x_table, y_table, x) for x in x_dense])
y_lagrange = np.array([lagrange(x_table, y_table, x) for x in x_dense])

plt.figure(figsize=(10, 6))
plt.plot(x_dense, f(x_dense), 'k--', lw=1, label='|x| — истина')
plt.plot(x_dense, y_linear, 'b-', lw=2, label='линейная интерполяция')
plt.plot(x_dense, y_lagrange, 'r-', lw=1.5, label='полином Лагранжа')
plt.plot(x_table, y_table, 'ko', markersize=8, label='узлы таблицы')
plt.axhline(0, color='gray', lw=0.5)
plt.grid(True, alpha=0.3)
plt.legend()
plt.title('Интерполяция табличных данных')
plt.xlabel('x')
plt.ylabel('y')
plt.tight_layout()
plt.show()

```

Линейная интерполяция дала абсолютно точные результаты во всех проверяемых точках, поскольку функция |x| является линейной на каждом из промежутков слева и справа от нуля, а ноль присутствует среди узлов таблицы. Полином Лагранжа, напротив, показал заметные ошибки, достигающие 0.53. Это связано с тем, что функция |x| имеет излом в нуле и не является дифференцируемой в этой точке. Полиномиальная интерполяция по большому количеству узлов не всегда хорошо приближает функции с такими особенностями, поэтому в данном случае кусочно-линейный метод оказался предпочтительнее.

## Задача 3. Интерполяция реальных данных с пропуском

![](screens/01_task3_1.png)

```python
# исходные данные
x_table = np.array([i for i in range(0, 23, 2) if i != 12], dtype=np.float64)
y_table = np.array([15.2, 14.1, 13.5, 14.8, 17.2, 20.5, 24.0, 23.2, 20.1, 17.5, 15.8])

print("Восстановленное значение при x = 12:")

x = 12
true_val = 23.1
lin = np.round(linear_interp(x_table, y_table, x), 1)
lag = np.round(lagrange(x_table, y_table, x), 1)
err_lin = abs(lin - true_val)
err_lag = abs(lag - true_val)
sig_lin = abs(err_lin / true_val)
sig_lag = abs(err_lag / true_val)

print( '|  Метод   | Значение |  Δ  |  δ% |')
print( '-----------------------------------')
print(f'| Линейная | {lin:8.1f} | {err_lin:.1f} | {sig_lin*100:.1f} |')
print(f'| Лагранж  | {lag:8.1f} | {err_lag:.1f} | {sig_lag*100:.1f} |')

```

![](screens/02_task3_2.png)

```python
x_dense = np.linspace(x_table[0], x_table[-1], 300)
y_linear = np.array([linear_interp(x_table, y_table, x) for x in x_dense])
y_lagrange = np.array([lagrange(x_table, y_table, x) for x in x_dense])

x_g = np.insert(x_table, 6, 12)
y_g = np.insert(y_table, 6, 23.1)

plt.figure(figsize=(10, 6))
plt.plot(x_dense, y_linear, 'b-', lw=2, label='линейная интерполяция')
plt.plot(x_dense, y_lagrange, 'r-', lw=1.5, label='полином Лагранжа')
plt.plot(x_g, y_g, 'ko', markersize=8, label='узлы таблицы')
plt.axhline(0, color='gray', lw=0.5)
plt.grid(True, alpha=0.3)
plt.legend()
plt.title('Интерполяция табличных данных')
plt.xlabel('время, ч')
plt.ylabel('температура, С')

plt.tight_layout()
plt.show()

```

![](screens/03_task3_3.png)

```python
x_test = np.array([3, 7, 13, 19])

print("\nВосстановленные значения:")
print(f"{'x':>6} | {'линейно':>10} | {'Лагранж':>10}")
print("-" * 32)

for x in x_test:
    lin = np.round(linear_interp(x_table, y_table, x), 1)
    lag = np.round(lagrange(x_table, y_table, x), 1)
    print(f"{x:>6.0f} | {lin:>10.1f} | {lag:>10.1f}")

```

При восстановлении пропущенного значения в точке x=12 полином Лагранжа оказался точнее: он дал значение 23.1, совпадающее с эталонным, тогда как линейная интерполяция дала 22.2 с абсолютной погрешностью 0.9 (3.9%). Это объясняется тем, что полином Лагранжа учитывает все узлы таблицы и лучше описывает общую форму гладкой кривой. При 11 узлах интерполяция ещё показала хороший результат, однако при увеличении количества узлов до 20 возможны дополнительные колебания полинома и рост погрешности. Поэтому увеличение числа узлов не всегда гарантирует повышение точности.
