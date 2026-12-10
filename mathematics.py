from math import prod
from operator import mul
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


def predecir_empuje(m, c, V):
    return m * np.asarray(V, dtype=float) + c


# ==============================================================================
# 3. INTERPOLACIÓN 1D SIN NUMPY NI BUCLES (APARTADO 3)
# ==============================================================================
ESCALA = 1000.0  # [m] se trabaja en km para acondicionar Vandermonde


def _a_km(valores):
    """Convierte una secuencia de alturas [m] a una lista de floats [km]."""
    return list(map(lambda v: float(v) / ESCALA, valores))


def _gauss_sin_numpy(A, b):
    """Resuelve A x = b por eliminación gaussiana recursiva con pivoteo parcial."""
    n = len(b)
    p = max(range(n), key=lambda i: abs(A[i][0]))
    fila_p, b_p = A[p], b[p]
    if n == 1:
        return [b_p / fila_p[0]]
    resto_A = A[:p] + A[p + 1:]
    resto_b = b[:p] + b[p + 1:]
    factores = list(map(lambda fila: fila[0] / fila_p[0], resto_A))
    sub_A = list(map(
        lambda fila, f: list(map(lambda a, pa: a - f * pa,
                                 fila[1:], fila_p[1:])),
        resto_A, factores,
    ))
    sub_b = list(map(lambda bi, f: bi - f * b_p, resto_b, factores))
    x_resto = _gauss_sin_numpy(sub_A, sub_b)
    x_0 = (b_p - sum(map(mul, fila_p[1:], x_resto))) / fila_p[0]
    return [x_0] + x_resto


def matriz_vandermonde(x_nodos):
    """Matriz de Vandermonde V[i][j] = x_i^j (x en km), lista de listas."""
    x_n = _a_km(x_nodos)
    potencias = range(len(x_n))
    return list(map(
        lambda x: list(map(lambda j: x ** j, potencias)), x_n
    ))


def my_interpolation_vandermonde(x_nodos, y_nodos, x_eval):
    """Interpolación polinómica por matriz de Vandermonde (sin numpy)."""
    coef = _gauss_sin_numpy(
        matriz_vandermonde(x_nodos), list(map(float, y_nodos))
    )
    potencias = range(len(coef))

    def polinomio(x):
        return sum(map(lambda c, j: c * x ** j, coef, potencias))

    return list(map(polinomio, _a_km(x_eval)))


def _base_lagrange(x, i, x_n):
    """Polinomio base L_i(x) = prod_{j!=i} (x - x_j) / (x_i - x_j)."""
    otros = x_n[:i] + x_n[i + 1:]
    return prod(map(lambda x_j: (x - x_j) / (x_n[i] - x_j), otros))


def my_interpolation_lagrange(x_nodos, y_nodos, x_eval):
    """Interpolación de Lagrange (sin numpy): p(x) = sum_i y_i * L_i(x)."""
    x_n = _a_km(x_nodos)
    y_n = list(map(float, y_nodos))

    def polinomio(x):
        return sum(map(
            lambda i: y_n[i] * _base_lagrange(x, i, x_n), range(len(x_n))
        ))

    return list(map(polinomio, _a_km(x_eval)))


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
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    dt = float(x[1] - x[0])

    dy = np.empty_like(y)
    dy[0] = (-3.0 * y[0] + 4.0 * y[1] - y[2]) / (2.0 * dt)
    dy[1:-1] = (y[2:] - y[:-2]) / (2.0 * dt)
    dy[-1] = (3.0 * y[-1] - 4.0 * y[-2] + y[-3]) / (2.0 * dt)
    return dy


def derivada_numpy(x, y):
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
