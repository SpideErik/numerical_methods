import numpy as np
import matplotlib.pyplot as plt


# ── 1. Таблица положений ───────────────────────────────────
t = np.arange(0.0, 5.01, 0.5) # 0, 0.5, 1.0, ..., 5.0
h = t[1] - t[0] # шаг сетки

s = 2 * t**2 + 3 * t + 1 # положение
v_true = 4 * t + 3 # истинная скорость
a_true = np.full_like(t, 4.0) # истинное ускорение

print("Таблица положений:")
print("t:", t)
print("s:", s)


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


def second_central(y, h):
    """Вторая производная: (y[i+1] - 2y[i] + y[i-1]) / h²."""
    res = np.full_like(y, np.nan)
    res[1:-1] = (y[2:] - 2 * y[1:-1] + y[:-2]) / h**2
    return res


v_fwd = forward_diff(s, h)
v_bwd = backward_diff(s, h)
v_cen = central_diff(s, h)

v_np = np.gradient(s, t) # NumPy: центральная внутри + 2-й порядок на кра
a_cen = second_central(s, h)
a_np = np.gradient(v_np, t) # ускорение = производная скорости

# ── 3. Сравнение скоростей ─────────────────────────────────
print("\nСкорость: сравнение схем")
print(f"{'t':>5} | {'v_true':>8} | {'правая':>10} | {'левая':>10} | {'центр.':>10} | {'np.gradient':>12}")
print("-" * 70)
for i in range(len(t)):
    def fmt(x):
        return " — " if np.isnan(x) else f"{x:8.3f}"
    print(f"{t[i]:>5.1f} | {v_true[i]:>8.3f} | {fmt(v_fwd[i]):>10} | {fmt(v_bwd[i]):>10} | {fmt(v_cen[i]):>10} | {fmt(v_np[i]):>12}")

# ── 4. Сравнение ускорений ─────────────────────────────────
print("\nУскорение: сравнение схем")
print(f"{'t':>5} | {'a_true':>8} | {'вторая разн.':>14} | {'np.gradient':>12}")
print("-" * 55)

for i in range(len(t)):
    def fmt(x):
        return " — " if np.isnan(x) else f"{x:8.3f}"
    print(f"{t[i]:>5.1f} | {a_true[i]:>8.3f} | {fmt(a_cen[i]):>14} | {fmt(a_np[i]):>12}")

# ── 5. Ошибки внутри диапазона (без краёв) ─────────────────
mask = ~np.isnan(v_cen)
err_fwd = np.abs(v_fwd[mask] - v_true[mask])
err_bwd = np.abs(v_bwd[mask] - v_true[mask])
err_cen = np.abs(v_cen[mask] - v_true[mask])

print("\nСредняя ошибка скорости (внутренние точки):")
print(f"правая разность: {err_fwd.mean():.4f}")
print(f"левая разность: {err_bwd.mean():.4f}")
print(f"центральная разность: {err_cen.mean():.4f}")
print(f"np.gradient: {np.abs(v_np[mask] - v_true[mask]).mean():.4f}")

# ── 6. Графики ─────────────────────────────────────────────
fig, axes = plt.subplots(3, 1, figsize=(10, 11))
# положение
axes[0].plot(t, s, 'o-', color='steelblue', lw=2)
axes[0].set_ylabel('s(t), положение')
axes[0].set_title('Положение → скорость → ускорение')
axes[0].grid(True, alpha=0.3)
# скорость
axes[1].plot(t, v_true, 'k--', lw=1, label='истина 4t + 3')
axes[1].plot(t, v_fwd, 'g^', ms=7, label='правая разность')
axes[1].plot(t, v_bwd, 'bv', ms=7, label='левая разность')
axes[1].plot(t, v_cen, 'ro', ms=5, label='центральная')
axes[1].set_ylabel('v(t), скорость')
axes[1].legend(fontsize=9)
axes[1].grid(True, alpha=0.3)# ускорение
axes[2].plot(t, a_true, 'k--', lw=1, label='истина a = 4')
axes[2].plot(t, a_cen, 'ro', ms=6, label='вторая разность')
axes[2].plot(t, a_np, 's', color='purple', ms=4, label='np.gradient(v, t)')
axes[2].set_xlabel('t')
axes[2].set_ylabel('a(t), ускорение')
axes[2].legend(fontsize=9)
axes[2].grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
