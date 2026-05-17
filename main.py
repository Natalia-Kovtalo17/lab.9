import numpy as np
import matplotlib.pyplot as plt

# =========================
# 1. СИСТЕМА РІВНЯНЬ
# =========================
def f1(x):
    return x[0]**2 + x[1]**2 - 4

def f2(x):
    return x[0] - x[1] - 1

def phi(x):
    return f1(x)**2 + f2(x)**2


# =========================
# 1. ГРАФІКИ
# =========================
def plot_system():
    print("\n--- ПУНКТ 1: Графіки рівнянь ---")

    x = np.linspace(-3, 3, 400)
    y = np.linspace(-3, 3, 400)
    X, Y = np.meshgrid(x, y)

    Z1 = X**2 + Y**2 - 4
    Z2 = X - Y - 1

    plt.contour(X, Y, Z1, levels=[0])
    plt.contour(X, Y, Z2, levels=[0])

    plt.title("Система рівнянь")
    plt.grid()
    plt.show()


# =========================
# ДОСЛІДЖУЮЧИЙ ПОШУК
# =========================
def exploratory_search(x, step, func):
    x_new = x.copy()

    for i in range(len(x)):
        f0 = func(x_new)

        x_new[i] += step[i]
        if func(x_new) > f0:
            x_new[i] -= 2 * step[i]
            if func(x_new) > f0:
                x_new[i] += step[i]

    return x_new


# =========================
# ХУК-ДЖИВС
# =========================
def hooke_jeeves(x0, step, func, alpha=0.5, eps=1e-6, max_iter=500):
    print(f"x0 = {x0}, Δx = {step}, ε = {eps}")

    x_base = np.array(x0, dtype=float)
    trajectory = [x_base.copy()]
    k = 0

    while np.linalg.norm(step) > eps and k < max_iter:
        x_new = exploratory_search(x_base, step, func)

        if func(x_new) < func(x_base):
            print(f"Ітерація {k}: покращення → x = {np.round(x_new, 6)}, Φ = {round(func(x_new), 6)}")

            while True:
                x_pattern = x_new + (x_new - x_base)
                x_base = x_new
                x_new = exploratory_search(x_pattern, step, func)

                trajectory.append(x_base.copy())

                if func(x_new) >= func(x_base):
                    break
        else:
            step = step * alpha
            print(f"Ітерація {k}: зменшення кроку → Δx = {np.round(step, 6)}")

        k += 1

    print("\nРезультат:")
    print(f"x* = {np.round(x_base, 6)}")
    print(f"Φ = {round(func(x_base), 6)}")

    return x_base, trajectory


# =========================
# 3. ТЕСТ (РОЗЕНБРОК)
# =========================
def test_function():
    print("\n--- ПУНКТ 3: Тест (Розенброк) ---")

    def rosenbrock(x):
        return (1 - x[0])**2 + 100*(x[1] - x[0]**2)**2

    x0 = [0, 0]
    step = np.array([0.5, 0.5])

    result, _ = hooke_jeeves(x0, step, rosenbrock)

    print(f"Результат тесту: x = {np.round(result, 6)}")


# =========================
# 4. РОЗВ’ЯЗОК СИСТЕМИ
# =========================
def solve_system():
    print("\n--- ПУНКТ 4: Розв’язок системи ---")
    print("Старт пошуку...")

    x0 = [1, 1]
    step = np.array([0.5, 0.5])

    solution, trajectory = hooke_jeeves(x0, step, phi)

    print("Перевірка:")
    print(f"f1 ≈ {round(f1(solution), 6)}")
    print(f"f2 ≈ {round(f2(solution), 6)}")

    return trajectory


# =========================
# 5. ЗАПИС У ФАЙЛ
# =========================
def save_trajectory(trajectory):
    print("\n--- ПУНКТ 5: Запис у файл ---")

    with open("trajectory.txt", "w") as f:
        for i, point in enumerate(trajectory):
            f.write(f"{i}: {point}\n")

    print(f"Кількість кроків: {len(trajectory)}")
    print("Файл trajectory.txt створено")


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    plot_system()
    test_function()
    traj = solve_system()
    save_trajectory(traj)