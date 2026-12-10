import numpy as np


# ==============================================================================
# 1. SISTEMAS LINEALES (APARTADO 1)
# ==============================================================================
def gauss_eliminacion(A, b):
    A_m = np.asarray(A, dtype=float).copy()
    b_v = np.asarray(b, dtype=float).copy()

    piv0 = int(np.argmax(np.abs(A_m[:, 0])))
    A_m[[0, piv0]] = A_m[[piv0, 0]]
    b_v[[0, piv0]] = b_v[[piv0, 0]]
    fact0 = A_m[1:, 0] / A_m[0, 0]
    A_m[1:, :] -= fact0[:, None] * A_m[0, :]
    b_v[1:] -= fact0 * b_v[0]

    piv1 = int(np.argmax(np.abs(A_m[1:, 1]))) + 1
    A_m[[1, piv1]] = A_m[[piv1, 1]]
    b_v[[1, piv1]] = b_v[[piv1, 1]]
    fact1 = A_m[2, 1] / A_m[1, 1]
    A_m[2, 1:] -= fact1 * A_m[1, 1:]
    b_v[2] -= fact1 * b_v[1]

    x2 = b_v[2] / A_m[2, 2]
    x1 = (b_v[1] - A_m[1, 2] * x2) / A_m[1, 1]
    x0 = (b_v[0] - A_m[0, 1] * x1 - A_m[0, 2] * x2) / A_m[0, 0]
    return np.array([x0, x1, x2], dtype=float)


def descomposicion_lu(A, b):
    A_m = np.asarray(A, dtype=float)
    b_v = np.asarray(b, dtype=float)

    L = np.eye(3, dtype=float)
    U = A_m.copy()

    L[1:, 0] = U[1:, 0] / U[0, 0]
    U[1:, :] -= L[1:, [0]] * U[[0], :]

    L[2:, 1] = U[2:, 1] / U[1, 1]
    U[2:, 1:] -= L[2:, [1]] * U[[1], 1:]

    y0 = b_v[0]
    y1 = b_v[1] - L[1, 0] * y0
    y2 = b_v[2] - L[2, 0] * y0 - L[2, 1] * y1

    x2 = y2 / U[2, 2]
    x1 = (y1 - U[1, 2] * x2) / U[1, 1]
    x0 = (y0 - U[0, 1] * x1 - U[0, 2] * x2) / U[0, 0]
    return np.array([x0, x1, x2], dtype=float)


def jacobi(A, b, tol=1e-10, n_iter=200):
    A_m = np.asarray(A, dtype=float)
    b_v = np.asarray(b, dtype=float)
    diag = np.diag(A_m)
    R = A_m - np.diagflat(diag)

    T_j = -R / diag[:, None]
    c_j = b_v / diag

    I = np.eye(3, dtype=float)
    T_pow = np.linalg.matrix_power(T_j, n_iter)
    x_sol = T_pow @ np.zeros(3, dtype=float) + np.linalg.solve(I - T_j, (I - T_pow) @ c_j)
    return x_sol


def gauss_seidel(A, b, n_iter=200):
    A_m = np.asarray(A, dtype=float)
    b_v = np.asarray(b, dtype=float)

    DL = np.tril(A_m)
    U = np.triu(A_m, k=1)

    T_gs = -np.linalg.solve(DL, U)
    c_gs = np.linalg.solve(DL, b_v)

    I = np.eye(3, dtype=float)
    T_pow = np.linalg.matrix_power(T_gs, n_iter)
    x_sol = T_pow @ np.zeros(3, dtype=float) + np.linalg.solve(I - T_gs, (I - T_pow) @ c_gs)
    return x_sol


# ==============================================================================
# 2. REGRESIÓN LINEAL (APARTADO 2)
# ==============================================================================
def ajuste_lineal(V, F):
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=float)
    N = V.size

    A = np.array([[np.dot(V, V), np.sum(V)],
                  [np.sum(V),    N        ]])
    b = np.array([np.dot(V, F), np.sum(F)])

    m, c = np.linalg.solve(A, b)

    F_pred = m * V + c
    ss_res = np.sum((F - F_pred) ** 2)
    ss_tot = np.sum((F - np.mean(F)) ** 2)
    r2 = 1.0 - ss_res / ss_tot
    mse = np.mean((F - F_pred) ** 2)

    return m, c, r2, mse
    
def my_regresion(x, y):
    n = len(x)
    if n != len(y):
        raise ValueError("x e y deben tener la misma longitud")
    if n < 2:
        raise ValueError("Se necesitan al menos 2 puntos")

    # ---- Sumas del sistema de ecuaciones normales ----
    Sx  = sum(x)
    Sy  = sum(y)
    Sxx = sum(xi * xi for xi in x)
    Sxy = sum(xi * yi for xi, yi in zip(x, y))


    denom = n * Sxx - Sx * Sx
    if abs(denom) < 1e-12:
        raise ValueError("Sistema singular: todos los x son iguales")

    a1 = (n * Sxy - Sx * Sy) / denom       # pendiente
    a0 = (Sy - a1 * Sx) / n                 # ordenada en el origen

    # ---- Bondad del ajuste ----
    y_pred = [a0 + a1 * xi for xi in x]
    y_mean = Sy / n
    ss_res = sum((yi - pi) ** 2 for yi, pi in zip(y, y_pred))
    ss_tot = sum((yi - y_mean) ** 2 for yi in y)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    mse = ss_res / n
    return a0, a1, r2, mse

def predecir_empuje(m, c, V):
    return m * np.asarray(V, dtype=float) + c

def my_predecirempuje(a0, a1, V):
    """Evalúa F = a0 + a1·V para un valor o lista de voltajes."""
    if isinstance(V, (list, tuple)):
        return [a0 + a1 * v for v in V]
    return a0 + a1 * V

# ==============================================================================
# 3. INTERPOLACIÓN 1D (APARTADO 3)
# ==============================================================================
ESCALA = 1000.0  # [m] se trabaja en km para acondicionar Vandermonde


def ajustar_a_rango(h, h_nodos):
    return np.clip(h, np.min(h_nodos), np.max(h_nodos))


def matriz_vandermonde(x_nodos):
    x_n = np.asarray(x_nodos, dtype=float) / ESCALA
    return x_n[:, None] ** np.arange(x_n.size)


def numero_condicion_vandermonde(x_nodos):
    return np.linalg.cond(matriz_vandermonde(x_nodos))


def my_interpolation_vandermonde(x_nodos, y_nodos, x_eval):
    x_e = np.atleast_1d(np.asarray(x_eval, dtype=float)) / ESCALA
    potencias = np.arange(np.size(x_nodos))
    coef = np.linalg.solve(
        matriz_vandermonde(x_nodos), np.asarray(y_nodos, dtype=float)
    )
    return (x_e[:, None] ** potencias) @ coef


def my_interpolation_lagrange(x_nodos, y_nodos, x_eval):
    x_n = np.asarray(x_nodos, dtype=float) / ESCALA
    x_e = np.atleast_1d(np.asarray(x_eval, dtype=float)) / ESCALA
    diagonal = np.eye(x_n.size, dtype=bool)
    num = np.where(diagonal, 1.0, x_e[:, None, None] - x_n[None, None, :])
    den = np.where(diagonal, 1.0, x_n[:, None] - x_n[None, :])
    base = np.prod(num, axis=2) / np.prod(den, axis=1)
    return base @ np.asarray(y_nodos, dtype=float)


# ==============================================================================
# 4. CEROS DE FUNCIONES: BISECCIÓN, NEWTON Y NUMPY (APARTADO 4)
# ==============================================================================
def intervalos_cambio_signo(x, f):
    idx = np.where(np.diff(np.sign(f)) != 0)[0]
    if idx.size == 0:
        return np.empty(0), np.empty(0)
    return x[idx], x[idx + 1]


def my_biseccion(func, a, b, n_sub=2000):
    a = np.atleast_1d(np.asarray(a, dtype=float))
    b = np.atleast_1d(np.asarray(b, dtype=float))
    if a.size == 0:
        return np.empty(0)

    t_grid = np.linspace(a, b, n_sub, axis=1)
    f_grid = func(t_grid)

    signo_cambio = np.diff(np.sign(f_grid), axis=1) != 0
    idx_col = np.argmax(signo_cambio, axis=1)
    filas = np.arange(a.size)

    x_izq = t_grid[filas, idx_col]
    x_der = t_grid[filas, idx_col + 1]
    return 0.5 * (x_izq + x_der)


def my_newton(func, x0, eps=1e-6):
    x = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
    if x.size == 0:
        return np.empty(0)

    df = (func(x + eps) - func(x - eps)) / (2.0 * eps)
    x -= np.where(np.abs(df) > 1e-14, func(x) / df, 0.0)

    df = (func(x + eps) - func(x - eps)) / (2.0 * eps)
    x -= np.where(np.abs(df) > 1e-14, func(x) / df, 0.0)

    df = (func(x + eps) - func(x - eps)) / (2.0 * eps)
    x -= np.where(np.abs(df) > 1e-14, func(x) / df, 0.0)

    df = (func(x + eps) - func(x - eps)) / (2.0 * eps)
    x -= np.where(np.abs(df) > 1e-14, func(x) / df, 0.0)

    return x


def cero_numpy(x, f):
    idx = np.where(np.diff(np.sign(f)) != 0)[0]
    if idx.size == 0:
        return np.empty(0)
    return x[idx] - f[idx] * (x[idx + 1] - x[idx]) / (f[idx + 1] - f[idx])


def raiz_cambio_signo(x, f):
    raices = cero_numpy(x, f)
    return float(raices[0]) if raices.size > 0 else None


# ==============================================================================
# 5. DERIVACIÓN NUMÉRICA: 3 PUNTOS (ADELANTADA, CENTRADA, RETRASADA) Y NUMPY
# ==============================================================================
def my_derivada_3_puntos(x, y):
    """
    Calcula dy/dx de segundo orden en toda la malla uniforme sin bucles:
    - Borde inicial (i = 0): diferencias finitas adelantadas de 3 puntos.
    - Interior (1 <= i <= N-2): diferencias finitas centradas de 2º orden.
    - Borde final (i = N-1): diferencias finitas retrasadas de 3 puntos.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dt = float(x[1] - x[0])

    dy = np.empty_like(y)

    # Adelantada de 3 puntos en t_0: (-3*y_0 + 4*y_1 - y_2) / (2*dt)
    dy[0] = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2.0 * dt)

    # Centrada de 2º orden en el interior: (y_{i+1} - y_{i-1}) / (2*dt)
    dy[1:-1] = (y[2:] - y[:-2]) / (2.0 * dt)

    # Retrasada de 3 puntos en t_{N-1}: (3*y_{N-1} - 4*y_{N-2} + y_{N-3}) / (2*dt)
    dy[-1] = (3.0 * y[-1] - 4.0 * y[-2] + y[-3]) / (2.0 * dt)

    return dy


def derivada_numpy(x, y):
    """Derivada numérica nativa de NumPy de segundo orden."""
    return np.gradient(np.asarray(y, dtype=float), np.asarray(x, dtype=float))


# ==============================================================================
# 6. INTEGRACIÓN NUMÉRICA: TRAPECIO, SIMPSON Y NUMPY (APARTADO 6)
# ==============================================================================
def integrar_trapecio(x, y):
    dx = x[1:] - x[:-1]
    y_media = 0.5 * (y[:-1] + y[1:])
    return float(np.sum(y_media * dx))


def integrar_simpson(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size - 1
    h = (x[-1] - x[0]) / n

    if n % 2 == 0:
        return float((h / 3.0) * (
            y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-2:2])
        ))
    simpson_par = (h / 3.0) * (
        y[0] + y[-2] + 4.0 * np.sum(y[1:-2:2]) + 2.0 * np.sum(y[2:-3:2])
    )
    trapecio_final = 0.5 * (y[-2] + y[-1]) * (x[-1] - x[-2])
    return float(simpson_par + trapecio_final)
