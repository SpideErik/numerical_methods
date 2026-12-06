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

![](screens/01-task1_1.png)


```python
def diag_check(A):
    print("\nПроверка диагонального преобладания:")
    for i in range(len(A)):
        diag = abs(A[i, i])
        off = np.sum(np.abs(A[i])) - diag
        print(f" строка {i+1}: |{A[i,i]:+.1f}| = {diag:.1f}, сумма остальных = {off:.1f},  {'OK' if diag > off else 'ПЛОХО'}")


A1 = np.array([
    [10, -1, 2],
    [-1, 11, -1],
    [2, -1, 10]
])

A2 = np.array([
    [5, -1, 2],
    [-1, 6, -1],
    [2, -1, 5]
])

A3 = np.array([
    [3, -1, 2],
    [-1, 4, -1],
    [2, -1, 3]
])

print("Матрица А1")
diag_check(A1)
print("Матрица А2")
diag_check(A2)
print("Матрица А3")
diag_check(A3)

```

    Матрица А1
    
    Проверка диагонального преобладания:
     строка 1: |+10.0| = 10.0, сумма остальных = 3.0,  OK
     строка 2: |+11.0| = 11.0, сумма остальных = 2.0,  OK
     строка 3: |+10.0| = 10.0, сумма остальных = 3.0,  OK
    Матрица А2
    
    Проверка диагонального преобладания:
     строка 1: |+5.0| = 5.0, сумма остальных = 3.0,  OK
     строка 2: |+6.0| = 6.0, сумма остальных = 2.0,  OK
     строка 3: |+5.0| = 5.0, сумма остальных = 3.0,  OK
    Матрица А3
    
    Проверка диагонального преобладания:
     строка 1: |+3.0| = 3.0, сумма остальных = 3.0,  ПЛОХО
     строка 2: |+4.0| = 4.0, сумма остальных = 2.0,  OK
     строка 3: |+3.0| = 3.0, сумма остальных = 3.0,  ПЛОХО
    

![](screens/02-task1_2.png)


```python
b = np.array([6, 25, -11])

x1, journal1, status1 = jacobi(A1, b, eps=1e-10, max_iter=1000)
x2, journal2, status2 = jacobi(A2, b, eps=1e-10, max_iter=1000)
x3, journal3, status3 = jacobi(A3, b, eps=1e-10, max_iter=1000)


print(f"nСтатус: {status1}, {status2}, {status3}")
print(f"Итераций: {len(journal1)}, {len(journal2)}, {len(journal3)}")
print(f"Решение: {np.round(x1, 10)}, {np.round(x2, 10)}, {np.round(x3, 10)}")


```

    nСтатус: ok, ok, ok
    Итераций: 19, 39, 164
    Решение: [ 1.04326923  2.26923077 -1.08173077], [ 3.08333333  4.25       -2.58333333], [ 9.33333333  6.66666667 -7.66666667]
    

![](screens/03-task1_3.png)


```python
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

axes[0].semilogy(iters1, residuals1, 'o-', color='steelblue', lw=2, label='A1')
axes[0].semilogy(iters2, residuals2, 'o-', color='darkorange', lw=2, label='A2')
axes[0].semilogy(iters3, residuals3, 'o-', color='forestgreen', lw=2, label='A3')
axes[0].set_xlabel("Итерация")
axes[0].set_ylabel(r"$\|Ax^{(k)} - b\|$")
axes[0].set_title("Невязка")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].semilogy(iters1, steps1, 's-', color='crimson', lw=2, label='A1')
axes[1].semilogy(iters2, steps2, 's-', color='royalblue', lw=2, label='A2')
axes[1].semilogy(iters3, steps3, 's-', color='seagreen', lw=2, label='A3')
axes[1].set_xlabel("Итерация")
axes[1].set_ylabel(r"$\|x^{(k+1)} - x^{(k)}\|$")
axes[1].set_title("Шаг")
axes[1].grid(True, alpha=0.3)
axes[1].legend()
plt.tight_layout()
plt.show()

```


    
![png](report_files/report_7_0.png)
    


![](screens/04-task1_4.png)


```python
def check_jacobi(A):
    # Выделяем диагональные элементы (вектор)
    d = np.diag(A)
    # Строим D^(-1) и единичную матрицу I
    D_inv = np.diag(1.0 / d)
    I = np.eye(A.shape[0])
    # Вычисляем матрицу итераций B_J = I - D^(-1) * A
    B_J = I - D_inv @ A
    # Находим собственные значения и спектральный радиус rho(B_J)
    eigvals = np.linalg.eigvals(B_J)
    rho = np.max(np.abs(eigvals))
    
    return B_J, rho

B_J, rho1 = check_jacobi(A1)
print(f"Матрица A1: rho(B_J) = {rho1:.6f} -> {'Сходится' if rho1 < 1 else 'Расходится'}")

B_J, rho2 = check_jacobi(A2)
print(f"Матрица A2: rho(B_J) = {rho2:.6f} -> {'Сходится' if rho2 < 1 else 'Расходится'}")

B_J, rho3 = check_jacobi(A3)
print(f"Матрица A3: rho(B_J) = {rho3:.6f} -> {'Сходится' if rho3 < 1 else 'Расходится'}")

```

    Матрица A1: rho(B_J) = 0.267874 -> Сходится
    Матрица A2: rho(B_J) = 0.526599 -> Сходится
    Матрица A3: rho(B_J) = 0.860380 -> Сходится
    

![](screens/05-task1_5.png)


```python
k1 = np.log(1e-10) / np.log(rho1)
k2 = np.log(1e-10) / np.log(rho2)
k3 = np.log(1e-10) / np.log(rho3)

len(journal1)
print(f'Матрица A1, итераций {len(journal1)},  теор. оценка {k1}')
print(f'Матрица A2, итераций {len(journal2)},  теор. оценка {k2}')
print(f'Матрица A3, итераций {len(journal3)},  теор. оценка {k3}')

```

    Матрица A1, итераций 19,  теор. оценка 17.48041587935983
    Матрица A2, итераций 39,  теор. оценка 35.90402913031782
    Матрица A3, итераций 164,  теор. оценка 153.1161656373312
    
