# Домашнее задание Итерационный метод Якоби для решения СЛАУ

Функции из лекции


```python
import numpy as np
import matplotlib.pyplot as plt


def jacobi(A, b, x0=None, eps=1e-10, max_iter=1000, verbose=False):
    """
    Метод Якоби для решения Ax = b.

    Возвращает: (x, journal, status)
        x — найденное приближение
        journal — список записей {iter, residual, step}
        status — 'ok' | 'max_iter' | 'diverged'
    """

    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(b)
    if x0 is None:
        x = np.zeros(n)
    else:
        x = np.array(x0, dtype=float)
    
    diag = np.diag(A)
    if np.any(np.abs(diag) < 1e-15):
        raise ValueError("На диагонали есть нули — метод Якоби неприменим")

    journal = []
    prev_residual = None

    for k in range(1, max_iter + 1):
        # ── Итерация Якоби ──────────────────────────────────
        x_new = (b - A @ x + diag * x) / diag

        # ── Контрольные величины ────────────────────────────
        residual = np.linalg.norm(A @ x_new - b)
        step = np.linalg.norm(x_new - x)

        journal.append({
        "iter": k,
        "residual": residual,
        "step": step,
        })

        if verbose:
            print(f"iter {k:3d}: residual = {residual:.3e}, step = {step:.3e}")

        # ── Проверка расходимости ───────────────────────────
        if prev_residual is not None and residual > 1e6 * prev_residual:
            return x_new, journal, "diverged"
        prev_residual = residual

        # ── Условия остановки ───────────────────────────────
        if step < eps or residual < eps:
            return x_new, journal, "ok"

        x = x_new

    return x, journal, "max_iter"
```

## Задача 1. Уравнение Пуассона на сетке (модель теплопроводности)

![](screens/01_task1_1.png)


```python
def make_matrix(n):
    A = np.zeros((n, n), np.float64)
    h2_inv = (n + 1.0)**2
    for i in range(n):
        A[i,i] = 2.0*h2_inv
        if i < n - 1:
            A[i+1, i] = -1.0*h2_inv
        if i > 0:
            A[i-1, i] = -1.0*h2_inv
    return A

def diag_check(A):
    print("Проверка диагонального преобладания:")
    for i in range(len(A)):
        diag = abs(A[i, i])
        off = np.sum(np.abs(A[i])) - diag
        print(f" строка {i+1}: |{A[i,i]:+.1f}| = {diag:.1f}, сумма остальных = {off:.1f},  {'OK' if diag >= off else 'ПЛОХО'}")


n = 20
A = make_matrix(n)
b = np.ones((n,), np.float64)
diag_check(A)

```

    Проверка диагонального преобладания:
     строка 1: |+882.0| = 882.0, сумма остальных = 441.0,  OK
     строка 2: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 3: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 4: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 5: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 6: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 7: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 8: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 9: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 10: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 11: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 12: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 13: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 14: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 15: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 16: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 17: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 18: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 19: |+882.0| = 882.0, сумма остальных = 882.0,  OK
     строка 20: |+882.0| = 882.0, сумма остальных = 441.0,  OK
    

![](screens/02_task1_2.png)


```python
u1, journal1, status1 = jacobi(A, b, eps=1e-8, max_iter=10000)


print(f"Статус: {status1}")
print(f"Итераций: {len(journal1)}")
print(f"Решение: {np.round(u1, 10)}")
```

    Статус: ok
    Итераций: 1164
    Решение: [0.0226757  0.04308382 0.06122437 0.07709735 0.09070276 0.1020406
     0.11111088 0.11791358 0.12244872 0.12471628 0.12471628 0.12244872
     0.11791358 0.11111088 0.1020406  0.09070276 0.07709735 0.06122437
     0.04308382 0.0226757 ]
    

![](screens/03_task1_3.png)


```python
h = 1.0 / (n + 1)

# Координаты только внутренних узлов (от h до 1-h)
x = np.linspace(h, 1.0 - h, n)

u_exact = x * (1.0 - x) / 2.0
err = np.abs(u_exact - u1)
max_error = np.max(err)

print(f"Максимальная ошибка: {max_error:.2e}")

```

    Максимальная ошибка: 2.70e-07
    

![](screens/04_task1_4.png)


```python
A = make_matrix(n)
b = np.ones((n,), np.float64)


iters1 = [r["iter"] for r in journal1]
residuals1 = [r["residual"] for r in journal1]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(x, err, 'b-s', markersize=4)
axes[0].set_title('Абсолютная ошибка')
axes[0].set_xlabel('Координата x')
axes[0].set_ylabel('Ошибка')
axes[0].grid(True, linestyle='--', alpha=0.3)



axes[1].semilogy(iters1, residuals1, color='steelblue', lw=2, label='A1')
axes[1].set_xlabel("Итерация")
axes[1].set_ylabel(r"$\|Ax^{(k)} - b\|$")
axes[1].set_title("Невязка")
axes[1].grid(True, alpha=0.3)
# axes[1].legend()

plt.tight_layout()
plt.show()
```


    
![png](report_files/report_9_0.png)
    


![](screens/05_task1_5.png)


```python
n = 50
A = make_matrix(n)
b = np.ones((n,), np.float64)

u1, journal1, status1 = jacobi(A, b, eps=1e-8, max_iter=10000)


print(f"Статус: {status1}")
print(f"Итераций: {len(journal1)}")
print(f"Решение: {np.round(u1, 10)}")

h = 1.0 / (n + 1)

# Координаты только внутренних узлов (от h до 1-h)
x = np.linspace(h, 1.0 - h, n)

u_exact = x * (1.0 - x) / 2.0
err = np.abs(u_exact - u1)
max_error = np.max(err)

print(f"Максимальная ошибка: {max_error:.2e}")

A = make_matrix(n)
b = np.ones((n,), np.float64)


iters1 = [r["iter"] for r in journal1]
residuals1 = [r["residual"] for r in journal1]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(x, err, 'b-s', markersize=4)
axes[0].set_title('Абсолютная ошибка')
axes[0].set_xlabel('Координата x')
axes[0].set_ylabel('Ошибка')
axes[0].grid(True, linestyle='--', alpha=0.3)



axes[1].semilogy(iters1, residuals1, color='steelblue', lw=2, label='A1')
axes[1].set_xlabel("Итерация")
axes[1].set_ylabel(r"$\|Ax^{(k)} - b\|$")
axes[1].set_title("Невязка")
axes[1].grid(True, alpha=0.3)
# axes[1].legend()

plt.tight_layout()
plt.show()

```

    Статус: ok
    Итераций: 6177
    Решение: [0.00961162 0.01883878 0.02768147 0.03613969 0.04421345 0.05190274
     0.05920756 0.06612792 0.07266381 0.07881524 0.0845822  0.0899647
     0.09496273 0.09957629 0.1038054  0.10765004 0.11111021 0.11418592
     0.11687716 0.11918395 0.12110626 0.12264412 0.12379751 0.12456644
     0.1249509  0.1249509  0.12456644 0.12379751 0.12264412 0.12110626
     0.11918395 0.11687716 0.11418592 0.11111021 0.10765004 0.1038054
     0.09957629 0.09496273 0.0899647  0.0845822  0.07881524 0.07266381
     0.06612792 0.05920756 0.05190274 0.04421345 0.03613969 0.02768147
     0.01883878 0.00961162]
    Максимальная ошибка: 1.04e-06
    


    
![png](report_files/report_11_1.png)
    


С ростом числа узлов количество итераций метода Якоби растёт квадратично $(O(n^2))$, потому что информация от границ «перетекает» в центр сетки всего на один узел за шаг, а коэффициент затухания ошибки стремится к единице. При увеличении сетки с n = 20 до n = 50 число узлов выросло в 2.5 раза, а число итераций должно вырасти в $2.5^2 = 6.25$ раза это подтверждается экспериментом.
Спектральный радиус $\rho$	Приближается к 1.


| n | число итераций | максимальная ошибка |
|---|---|---|
| 20 | 1164 | 2.70e-07 |
| 50 | 6177 | 1.04e-06 |


## Задача 2. Влияние начального приближения и перестановки строк


![](screens/01_task2_1.png)


```python
A = np.array([
    [1, 2, -3, 1],
    [4, -1, 1, 2],
    [2, 3, 1, -1],
    [1, -2, 3, 5]
], dtype=np.float64)
b = np.array([5, 0, 10, 3], dtype=np.float64)
diag_check(A)
```

    Проверка диагонального преобладания:
     строка 1: |+1.0| = 1.0, сумма остальных = 6.0,  ПЛОХО
     строка 2: |-1.0| = 1.0, сумма остальных = 7.0,  ПЛОХО
     строка 3: |+1.0| = 1.0, сумма остальных = 6.0,  ПЛОХО
     строка 4: |+5.0| = 5.0, сумма остальных = 6.0,  ПЛОХО
    

Все строки не доминируют. Но утверждать что метод Якоби не сойдется нельзя, потому что диаганальное доминирование является достаточным условием, но не необходимым.

![](screens/02_task2_2.png)


```python
x1, journal1, status1 = jacobi(A, b, eps=1e-10, max_iter=500)

print(f"Статус: {status1}")
print(f"Итераций: {len(journal1)}")
print(f"Решение: {np.round(x1, 10)}")

fig, axes = plt.subplots(1, 1, figsize=(13, 5))

iters1 = [r["iter"] for r in journal1]
residuals1 = [r["residual"] for r in journal1]

axes.semilogy(iters1, residuals1, color='steelblue', lw=2, label='A1')
axes.set_xlabel("Итерация")
axes.set_ylabel(r"$\|Ax^{(k)} - b\|$")
axes.set_title("Невязка")
axes.grid(True, alpha=0.3)
# axes[1].legend()

plt.tight_layout()
plt.show()

```

    Статус: diverged
    Итераций: 239
    Решение: [-1.25906453e+153  1.30738484e+153 -2.34885030e+153  1.89559411e+152]
    


    
![png](report_files/report_16_1.png)
    


Расходимость, по графику видно что невязка быстро растет, а не падает.

![](screens/03_task2_3.png)


Я поменял так, что бы на диагонале были самые большие по модулю числа.


```python
A1 = A[(1,2,0,3),]
b1 = b[(1,2,0,3),]

print(A1)
print(b1)
diag_check(A1)


x1, journal1, status1 = jacobi(A1, b1, eps=1e-10, max_iter=500)

print(f"Статус: {status1}")
print(f"Итераций: {len(journal1)}")
print(f"Решение: {np.round(x1, 10)}")

fig, axes = plt.subplots(1, 1, figsize=(13, 5))

iters1 = [r["iter"] for r in journal1]
residuals1 = [r["residual"] for r in journal1]

axes.semilogy(iters1, residuals1, color='steelblue', lw=2, label='A1')
axes.set_xlabel("Итерация")
axes.set_ylabel(r"$\|Ax^{(k)} - b\|$")
axes.set_title("Невязка")
axes.grid(True, alpha=0.3)
# axes[1].legend()

plt.tight_layout()
plt.show()

```

    [[ 4. -1.  1.  2.]
     [ 2.  3.  1. -1.]
     [ 1.  2. -3.  1.]
     [ 1. -2.  3.  5.]]
    [ 0. 10.  5.  3.]
    Проверка диагонального преобладания:
     строка 1: |+4.0| = 4.0, сумма остальных = 4.0,  OK
     строка 2: |+3.0| = 3.0, сумма остальных = 4.0,  ПЛОХО
     строка 3: |-3.0| = 3.0, сумма остальных = 4.0,  ПЛОХО
     строка 4: |+5.0| = 5.0, сумма остальных = 6.0,  ПЛОХО
    Статус: ok
    Итераций: 68
    Решение: [-0.08  3.48  1.08  1.36]
    


    
![png](report_files/report_18_1.png)
    


Сходится, итераций 68. По графику видно, что он не совсем прямой потому что матрица не идеально доминирует.

![](screens/04_task2_4.png)


```python
x2, journal2, status2 = jacobi(A1, b1, x0=np.ones(4), eps=1e-10, max_iter=500)

print(f"Статус: {status2}")
print(f"Итераций: {len(journal2)}")
print(f"Решение: {np.round(x2, 10)}")

x0 = np.random.default_rng(0).normal(size=4)
x3, journal3, status3 = jacobi(A1, b1, x0=x0, eps=1e-10, max_iter=500)

print(f"Статус: {status3}")
print(f"Итераций: {len(journal3)}")
print(f"Решение: {np.round(x3, 10)}")


iters1 = [r["iter"] for r in journal1]
residuals1 = [r["residual"] for r in journal1]
steps1 = [r["step"] for r in journal1]

iters2 = [r["iter"] for r in journal2]
residuals2 = [r["residual"] for r in journal2]
steps2 = [r["step"] for r in journal2]

iters3 = [r["iter"] for r in journal3]
residuals3 = [r["residual"] for r in journal3]
steps3 = [r["step"] for r in journal3]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].semilogy(iters1, residuals1, 'o-', color='steelblue', lw=1,  label='x0= [0...]')
axes[0].semilogy(iters2, residuals2, color='darkorange', lw=2, label='x0= [1...]')
axes[0].semilogy(iters3, residuals3, color='forestgreen', lw=2,label='x0 случ.')
axes[0].set_xlabel("Итерация")
axes[0].set_ylabel(r"$\|Ax^{(k)} - b\|$")
axes[0].set_title("Невязка")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].semilogy(iters1, steps1, 'o-', color='crimson', lw=1, label='x0= [0...]')
axes[1].semilogy(iters2, steps2, color='royalblue', lw=2, label='x0= [1...]')
axes[1].semilogy(iters3, steps3, color='seagreen', lw=2, label='x0 случ.')
axes[1].set_xlabel("Итерация")
axes[1].set_ylabel(r"$\|x^{(k+1)} - x^{(k)}\|$")
axes[1].set_title("Шаг")
axes[1].grid(True, alpha=0.3)
axes[1].legend()
plt.tight_layout()
plt.show()


```

    Статус: ok
    Итераций: 67
    Решение: [-0.08  3.48  1.08  1.36]
    Статус: ok
    Итераций: 68
    Решение: [-0.08  3.48  1.08  1.36]
    


    
![png](report_files/report_21_1.png)
    


| $x^{(0)}$ | число итераций |
|---|---|
| Все 0 | 68 |
| Все 1 | 67 |
| Случайные | 68 |

Математически перестановка строк не меняет саму систему и её точное решение, но кардинально меняет итерационный оператор $B = I - D^{-1}A$.
После перестановки: На диагональ попали самые крупные элементы ([4, 3, -3, 5]). Теперь каждая строка делится на большое число, что «сжимает» внедиагональные элементы матрицы B.

Скорость сходимости определяется исключительно матрицей B, а именно её максимальным по модулю собственным значением $\rho(B)$ . Оно задаёт, во сколько раз уменьшается ошибка за одну итерацию.
Начальное приближение $x^{(0)}$ задаёт только стартовую ошибку

