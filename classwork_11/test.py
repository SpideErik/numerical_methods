import numpy as np
import matplotlib.pyplot as plt

# ── 1. Таблица скорости ────────────────────────────────────
t = np.arange(0.0, 5.01, 0.5)      # 0, 0.5, ..., 5.0
h = t[1] - t[0]
v = 2 * t + 1                       # скорость (м/с)

S_true = 30.0                       # точный путь

print("Таблица скорости:")
print("t:", t)
print("v:", v)


# ── 2. Методы интегрирования ───────────────────────────────
def rect_left(y, h):
    """Левые прямоугольники: h * sum(y[:-1])."""
    return h * np.sum(y[:-1])


def rect_right(y, h):
    """Правые прямоугольники: h * sum(y[1:])."""
    return h * np.sum(y[1:])


def rect_middle(y, h):
    """
    Средние прямоугольники.
    Для табличных данных без истинной функции приближаем f(x_i + h/2) как (y[i]+y[i+1])/2.
    Это эквивалентно трапециям — упрощённый вариант.
    """
    mids = 0.5 * (y[:-1] + y[1:])
    return h * np.sum(mids)


def trapezoid(y, h):
    """Метод трапеций."""
    return h * (0.5 * y[0] + np.sum(y[1:-1]) + 0.5 * y[-1])


S_left  = rect_left(v, h)
S_right = rect_right(v, h)
S_mid   = rect_middle(v, h)
S_trap  = trapezoid(v, h)

print("\nПройденный путь (точный: 30.0):")
print(f"левые прямоугольники:  {S_left:.4f}   ошибка = {abs(S_left - S_true):.4f}")
print(f"правые прямоугольники: {S_right:.4f}   ошибка = {abs(S_right - S_true):.4f}")
print(f"средние прямоугольники:{S_mid:.4f}   ошибка = {abs(S_mid - S_true):.4f}")
print(f"трапеции:              {S_trap:.4f}   ошибка = {abs(S_trap - S_true):.4f}")


# ── 3. Проверка через numpy.trapezoid (или trapz) ─────────
# В новых версиях NumPy: np.trapezoid; в старых: np.trapz
try:
    S_np = np.trapezoid(v, t)
except AttributeError:
    S_np = np.trapz(v, t)

print(f"\nNumPy trapezoid: {S_np:.4f}")


# ── 4. Сходимость при уменьшении шага ──────────────────────
print("\nСходимость (ошибка vs h):")
print(f"{'h':>8} | {'левые':>10} | {'правые':>10} | {'трапеции':>10}")
print("-" * 50)

for h_test in [1.0, 0.5, 0.25, 0.125, 0.0625]:
    t_test = np.arange(0.0, 5.0 + h_test / 2, h_test)
    v_test = 2 * t_test + 1
    e_l = abs(rect_left(v_test, h_test) - S_true)
    e_r = abs(rect_right(v_test, h_test) - S_true)
    e_t = abs(trapezoid(v_test, h_test) - S_true)
    print(f"{h_test:>8.4f} | {e_l:>10.5f} | {e_r:>10.5f} | {e_t:>10.5f}")


# ── 5. Визуализация ────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
t_fine = np.linspace(0, 5, 200)
v_fine = 2 * t_fine + 1

def draw_rects(ax, t, v, mode, title, color):
    ax.plot(t_fine, v_fine, 'k-', lw=1, label='истина')
    for i in range(len(t) - 1):
        if mode == 'left':
            ax.fill_between([t[i], t[i+1]], 0, [v[i], v[i]],
                            color=color, alpha=0.4, edgecolor='k')
        elif mode == 'right':
            ax.fill_between([t[i], t[i+1]], 0, [v[i+1], v[i+1]],
                            color=color, alpha=0.4, edgecolor='k')
        elif mode == 'mid':
            mid_h = 0.5 * (v[i] + v[i+1])
            ax.fill_between([t[i], t[i+1]], 0, [mid_h, mid_h],
                            color=color, alpha=0.4, edgecolor='k')
    ax.set_title(title)
    ax.set_xlabel('t, с')
    ax.set_ylabel('v(t), м/с')
    ax.grid(True, alpha=0.3)

draw_rects(axes[0, 0],t,v,'left', f'Левые прямоугольники,S = {S_left:.3f}','steelblue')
draw_rects(axes[0, 1],t,v,'right',f'Правые прямоугольники,S = {S_right:.3f}','coral')

# трапеции
ax = axes[1, 0]
ax.plot(t_fine, v_fine, 'k-', lw=1, label='истина')
for i in range(len(t) - 1):
    ax.fill_between([t[i], t[i+1]], [0, 0], [v[i], v[i+1]],
                    color='seagreen', alpha=0.4, edgecolor='k')
ax.set_title(f'Трапеции, S = {S_trap:.3f}')
ax.set_xlabel('t, с'); ax.set_ylabel('v(t), м/с'); ax.grid(True, alpha=0.3)

# сравнение сходимости
ax = axes[1, 1]
hs = [1.0, 0.5, 0.25, 0.125, 0.0625]
errs_l, errs_r, errs_t = [], [], []
for h_test in hs:
    t_test = np.arange(0.0, 5.0 + h_test / 2, h_test)
    v_test = 2 * t_test + 1
    errs_l.append(abs(rect_left(v_test, h_test) - S_true))
    errs_r.append(abs(rect_right(v_test, h_test) - S_true))
    errs_t.append(abs(trapezoid(v_test, h_test) - S_true))

ax.loglog(hs, errs_l, 'o-', label='левые (O(h))')
ax.loglog(hs, errs_r, 's-', label='правые (O(h))')
ax.loglog(hs, errs_t, '^-', label='трапеции (O(h²))')
ax.set_xlabel('шаг h')
ax.set_ylabel('ошибка')
ax.set_title('Сходимость методов')
ax.legend()
ax.grid(True, which='both', alpha=0.3)

plt.tight_layout()
plt.show()
