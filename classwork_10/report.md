# Численное дифференцирование по табличным данным

## Задача 1. Сравнить схемы на функции с известной производной

![](screens/01-task1_1.png)


```python
import numpy as np
import matplotlib.pyplot as plt


# ── 1. Таблица значений ───────────────────────────────────
t = np.arange(0.0, np.pi, 0.1)
h = t[1] - t[0] # шаг сетки

f = lambda t: np.sin(t)
s = f(t)
v_true = np.cos(t) # истинная производная

# ── 2. Скорость тремя схемами ──────────────────────────────
def forward_diff(y, h):
    """Правая разность: (y[i+1] - y[i]) / h."""
    res = np.full_like(y, np.nan)
    res[:-1] = (y[1:] - y[:-1]) / h
    return res


def backward_diff(y, h):
    """Левая разность: (y[i] - y[i-1]) / h."""
    res = np.full_like(y, np.nan)
    res[1:] = (y[1:] - y[:-1]) / h
    return res


def central_diff(y, h):
    """Центральная разность: (y[i+1] - y[i-1]) / (2h)."""
    res = np.full_like(y, np.nan)
    res[1:-1] = (y[2:] - y[:-2]) / (2 * h)
    return res

v_fwd = forward_diff(s, h)
v_bwd = backward_diff(s, h)
v_cen = central_diff(s, h)

v_np = np.gradient(s, t) # NumPy: центральная внутри + 2-й порядок на кра

# ── 5. Ошибки внутри диапазона (без краёв) ─────────────────
mask = ~np.isnan(v_cen)
err_fwd = np.abs(v_fwd[mask] - v_true[mask])
err_bwd = np.abs(v_bwd[mask] - v_true[mask])
err_cen = np.abs(v_cen[mask] - v_true[mask])

print("Средняя ошибка производной (внутренние точки):")
print(f"правая разность: {err_fwd.mean():.4f}")
print(f"левая разность: {err_bwd.mean():.4f}")
print(f"центральная разность: {err_cen.mean():.4f}")
print(f"np.gradient: {np.abs(v_np[mask] - v_true[mask]).mean():.4f}")

```

    Средняя ошибка производной (внутренние точки):
    правая разность: 0.0333
    левая разность: 0.0332
    центральная разность: 0.0010
    np.gradient: 0.0010


![](screens/01-task1_2.png)


```python
# Шаги сетки
steps = [0.2, 0.1, 0.05, 0.025]

err_fwd = []
err_bwd = []
err_cen = []

for h in steps:
    t = np.arange(0.0, np.pi, h)

    f = lambda t: np.sin(t)
    s = f(t)
    v_np = np.gradient(s, t) # NumPy: центральная внутри + 2-й порядок на кра
    v_true = np.cos(t)

    v_fwd = forward_diff(s, h)
    v_bwd = backward_diff(s, h)
    v_cen = central_diff(s, h)

    # Средняя абсолютная ошибка без краёв
    mask = ~np.isnan(v_cen)
    err_fwd.append(np.mean(np.abs(v_fwd[mask] - v_true[mask])))
    err_bwd.append(np.mean(np.abs(v_bwd[mask] - v_true[mask])))
    err_cen.append(np.mean(np.abs(v_cen[mask] - v_true[mask])))
    if h == 0.05:
        print('При шаге 0.05')
        print("Средняя ошибка производной (внутренние точки):")
        print(f"правая разность: {err_fwd[2].mean():.4f}")
        print(f"левая разность: {err_bwd[2].mean():.4f}")
        print(f"центральная разность: {err_cen[2].mean():.4f}")
        print(f"np.gradient: {np.abs(v_np[mask] - v_true[mask]).mean():.4f}")





# Построение графика
plt.figure(figsize=(9, 6))

plt.loglog(steps, err_fwd, 'o-', label='Правая разность')
plt.loglog(steps, err_bwd, 's-', label='Левая разность')
plt.loglog(steps, err_cen, '^-', label='Центральная разность')

plt.xlabel('Шаг сетки h')
plt.ylabel('Средняя абсолютная ошибка')
plt.title('Зависимость ошибки от шага сетки')
plt.grid(True, which='both', linestyle='--', alpha=0.6)
plt.legend()

plt.show()

```

    При шаге 0.05
    Средняя ошибка производной (внутренние точки):
    правая разность: 0.0164
    левая разность: 0.0164
    центральная разность: 0.0003
    np.gradient: 0.0003



    
![png](report_files/report_4_1.png)
    


Наиболее точной оказалась центральная разностная схема. При шаге сетки \(h=0.1\) её средняя ошибка составила 0.0010, тогда как у правой и левой разностных схем — около 0.033, то есть центральная схема точнее примерно в 33 раза. При уменьшении шага до 0.05 преимущество центральной схемы становится ещё заметнее. Это объясняется тем, что при вычислении центральной разности погрешности первого порядка взаимно компенсируются, поэтому основная погрешность имеет второй порядок относительно шага сетки. Таким образом, центральная разность обеспечивает более высокую точность при одинаковом шаге сетки.

## Задача 2. Положение → скорость → ускорение для равноускоренного движения

![](screens/02-task2_1.png)

5. Сгладьте шум: примените скользящее среднее (окно 3) или savgol_filter к зашумлённым положениям. Повторите п. 2–3. Улучшилась ли оценка ускорения?


```python
from scipy.signal import savgol_filter


def second_central(y, h):
    """Вторая производная: (y[i+1] - 2y[i] + y[i-1]) / h²."""
    res = np.full_like(y, np.nan)
    res[1:-1] = (y[2:] - 2 * y[1:-1] + y[:-2]) / h**2
    return res

h = 0.25 # шаг сетки
t = np.arange(0.0, 4.01, h)
f = lambda t: 3*t**2 -2*t + 5

rng = np.random.default_rng(1)

s = [f(t)]
s.append(s[0] + rng.normal(0, 0.05, len(s[0])))
s.append(savgol_filter(s[1], window_length=3, polyorder=1))


v_true = 6*t - 2 # истинная производная

v_fwd = [None, None, None]
v_bwd = [None, None, None]
v_cen = [None, None, None]
v_np = [None, None, None]

a_cen = [None, None, None]
a_np = [None, None, None]

err_fwd = [None, None, None]
err_bwd = [None, None, None]
err_cen = [None, None, None]


for i in range(3):
    v_fwd[i] = forward_diff(s[i], h)
    v_bwd[i] = backward_diff(s[i], h)
    v_cen[i] = central_diff(s[i], h)

    v_np[i]= np.gradient(s[i], t) # NumPy: центральная внутри + 2-й порядок на кра
    a_cen[i] = second_central(s[i], h)
    a_np[i] = np.gradient(v_np[i], t) # ускорение = производная скорости

    # Ошибки внутри диапазона (без краёв) ─────────────────
    mask = ~np.isnan(v_cen[i])
    err_fwd[i] = np.abs(v_fwd[i][mask] - v_true[mask])
    err_bwd[i] = np.abs(v_bwd[i][mask] - v_true[mask])
    err_cen[i] = np.abs(v_cen[i][mask] - v_true[mask])

    print("\nСредняя ошибка скорости (внутренние точки):")
    print(f"правая разность: {err_fwd[i].mean():.4f}")
    print(f"левая разность: {err_bwd[i].mean():.4f}")
    print(f"центральная разность: {err_cen[i].mean():.4f}")
    print(f"np.gradient: {np.abs(v_np[i][mask] - v_true[mask]).mean():.4f}")

mask_a = ~np.isnan(a_cen[0])
print()
for i, name in enumerate(['Без шума', 'С шумом', 'После сглаживания']):
    error = np.abs(a_cen[i][mask_a] - 6.0)
    print(f'{name}: средняя ошибка ускорения = {error.mean():.4f}')


```

    
    Средняя ошибка скорости (внутренние точки):
    правая разность: 0.7500
    левая разность: 0.7500
    центральная разность: 0.0000
    np.gradient: 0.0000
    
    Средняя ошибка скорости (внутренние точки):
    правая разность: 0.7396
    левая разность: 0.7466
    центральная разность: 0.0722
    np.gradient: 0.0722
    
    Средняя ошибка скорости (внутренние точки):
    правая разность: 0.6975
    левая разность: 0.7061
    центральная разность: 0.0664
    np.gradient: 0.0664
    
    Без шума: средняя ошибка ускорения = 0.0000
    С шумом: средняя ошибка ускорения = 1.1358
    После сглаживания: средняя ошибка ускорения = 0.6526


6. Постройте графики: положение (чистое и шумное), скорость (истина / без шума / с шумом / после сглаживания), ускорение (аналогично).


```python
fig, axes = plt.subplots(3, 1, figsize=(11, 14))

# ── 1. Положение ─────────────────────────────────────
axes[0].plot(t, s[0], label='Без шума', linewidth=2)
axes[0].scatter(t, s[1], label='С шумом', s=20, alpha=0.6)
axes[0].plot(t, s[2], '--', label='После сглаживания')

axes[0].set_title('Зависимость положения от времени')
axes[0].set_xlabel('Время t')
axes[0].set_ylabel('Положение s(t)')
axes[0].grid(True, alpha=0.4)
axes[0].legend()

# ── 2. Скорость ──────────────────────────────────────
axes[1].plot(t, v_true, label='Истинная скорость', linewidth=2)
axes[1].plot(t, v_cen[0], '--', label='Без шума')
axes[1].plot(t, v_cen[1], label='С шумом', alpha=0.7)
axes[1].plot(t, v_cen[2], label='После сглаживания')

axes[1].set_title('Зависимость скорости от времени')
axes[1].set_xlabel('Время t')
axes[1].set_ylabel('Скорость v(t)')
axes[1].grid(True, alpha=0.4)
axes[1].legend()

# ── 3. Ускорение ─────────────────────────────────────
a_true = np.full_like(t, 6.0)

axes[2].plot(t, a_true, label='Истинное ускорение', linewidth=2)
axes[2].plot(t, a_cen[0], '--', label='Без шума')
axes[2].plot(t, a_cen[1], label='С шумом', alpha=0.7)
axes[2].plot(t, a_cen[2], label='После сглаживания')

axes[2].set_title('Зависимость ускорения от времени')
axes[2].set_xlabel('Время t')
axes[2].set_ylabel('Ускорение a(t)')
axes[2].grid(True, alpha=0.4)
axes[2].legend()

plt.tight_layout()
plt.show()
```


    
![png](report_files/report_10_0.png)
    


Добавление случайного шума практически не влияет на исходное положение, однако заметно ухудшает точность вычисления скорости и особенно ускорения. Это связано с тем, что при численном дифференцировании небольшие колебания исходных данных усиливаются, а при вычислении второй производной эффект становится ещё более выраженным. Применение фильтра Савицкого — Голея позволило уменьшить среднюю ошибку ускорения с 1.1358 до 0.6526. Для оценки ускорения необходимо подбирать оптимальный шаг сетки: слишком большой шаг увеличивает погрешность аппроксимации, а слишком маленький усиливает влияние шума. Поэтому оптимальный шаг следует определять экспериментально, сравнивая ошибки при разных значениях h.
