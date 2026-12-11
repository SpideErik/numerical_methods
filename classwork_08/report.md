## Задача 1. Восстановить значение по таблице

Условие. Дана таблица значений функции

| x | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| y | 1.0 | 2.718 | 7.389 | 20.086 | 54.598 |

( это значения $e^x$ )

```python
import numpy as np
import matplotlib.pyplot as plt

# исходные данные
x_table = np.arange(0.0, 4.1, 1.0)
y_table = np.array([1.0, 2.718, 7.389, 20.086, 54.598])
```

### 1. Реализуйте линейную интерполяцию и полином Лагранжа (можно взять из лекции).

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

### 2. Восстановите значения в точках

x = 0.5, 1.5, 2.5, 3.5 и заполните таблицу

```python
x_test = np.array([0.5, 1.5, 2.5, 3.5])

print("\nВосстановленные значения:")
print(f"{'x':>6} | {'exp(x)':>10} | {'линейно':>10} | {'Лагранж':>10} | {'ошибка лин':>12} | {'ошибка Лагр':>12}")
print("-" * 75)

for x in x_test:
    true_val = np.exp(x) # «эталон»
    lin = linear_interp(x_table, y_table, x)
    lag = lagrange(x_table, y_table, x)
    err_lin = abs(lin - true_val)
    err_lag = abs(lag - true_val)
    print(f"{x:>6.2f} | {true_val:>10.6f} | {lin:>10.6f} | {lag:>10.6f} | {err_lin:>12.2e} | {err_lag:>12.2e}")

```

### 3. Постройте график: узлы, истинная , обе интерполяции.

```python
x_dense = np.linspace(x_table[0], x_table[-1], 300)
y_linear = np.array([linear_interp(x_table, y_table, x) for x in x_dense])
y_lagrange = np.array([lagrange(x_table, y_table, x) for x in x_dense])

plt.figure(figsize=(10, 6))
plt.plot(x_dense, np.exp(x_dense), 'k--', lw=1, label='exp(x) — истина')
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

### 4. Вывод:

В проведённом эксперименте полином Лагранжа оказался точнее линейной интерполяции во всех четырёх проверяемых точках.
Преимущество составило от 1,15 до 14,7 раза в зависимости от точки.
Полученная погрешность линейной интерполяции не превышает теоретическую оценку, рассчитанную по второй производной функции.
Это подтверждает теоретическую оценку, поскольку она задаёт верхнюю границу возможной погрешности, а не её точное значение.

## Задача 2. Феномен Рунге
Условие. Дана функция на отрезке f(x) = 1/(1 + 25*x**2) на отрезке [-1; 1]

1. Постройте равномерную сетку из n+1 узлов для n = 4, 8, 12, 16. Вычислите значения f(x) в узлах.

```python
f = lambda x: 1/(1 + 25*x**2)
xx_table = []
yy_table = []
n_table = (4, 8, 12, 16)

for n in n_table:
    xx_table.append(np.linspace(-1.0, 1.0, n+1))
    yy_table.append(f(xx_table[-1]))

```

### 2. Для каждого постройте полином Лагранжа и вычислите его значения на плотной сетке.

```python
yy_lagrange = []
x_dense = np.linspace(-1, 1, 500*16)

for x_table, y_table in zip(xx_table, yy_table):
    yy_lagrange.append(np.array([lagrange(x_table, y_table, x) for x in x_dense]))

```

### 3. Постройте графики: для каждого — истинная , полином Лагранжа, узлы.
Расположите четыре графика на одном рисунке.

```python

yy_fx = f(x_dense)

plt.figure(figsize=(10, 6))
plt.plot(x_dense, yy_fx, 'k--', lw=1, label='f(x)')
for n, y_lagrange, clr in zip(n_table, yy_lagrange, ('r-', 'b-', 'g-', 'y-')):
    plt.plot(x_dense, y_lagrange, clr, lw=1.5, label=f'полином Лагранжа, n={n}')
plt.axhline(0, color='gray', lw=0.5)
plt.grid(True, alpha=0.3)
plt.legend()
plt.title('Интерполяция f(x) = 1/(1 + 25*x**2) на отрезке [-1; 1]')
plt.xlabel('x')
plt.ylabel('y')
plt.tight_layout()
plt.show()

```

### 4. Для каждого посчитайте максимальную ошибку между узлами, на плотной сетке.
Постройте таблицу.

```python
print(f"|  n | Узлов | Максимальная ошибка |")
print( "|----|-------|---------------------|")
for n, y_lagrange in zip(n_table, yy_lagrange):
    max_err = np.max(np.abs(yy_fx - y_lagrange))
    print(f'| {n:2} | {n+1:5} | {max_err:19} |')
```

### 5. Вывод

При увеличении количества узлов равномерной сетки максимальная ошибка интерполяции не уменьшается, а наоборот, значительно возрастает.
Особенно заметны отклонения полинома вблизи краёв отрезка.
Это явление называется феноменом Рунге.
Таким образом, увеличение количества узлов не всегда приводит к повышению точности интерполяции.
Избежать этого явления можно кусочно-полиномиальной интерполяции, например кубических сплайнов.
