import numpy as np

def raiz_cambio_signo(x, f): 
    idx = np.where(np.diff(np.sign(f)) != 0)[0] #-->Esta linea transforma los valores de f en +1 y -1 , resta cada elemento del posterior y los que son distintos de 0 se añaden a idx
    if idx.size == 0:
        return None
    i = idx[0]
    return x[i] - f[i] * (x[i+1] - x[i]) / (f[i+1] - f[i])
#-->Como nuestros valores estan separados por 0,05s, cogemos los que mas se acercan por encima y por debajo de 0.
#Restando las componentes del 2 sobre las del primero, obtenemos la pendiente de la recta entre esos dos puntos
#Aproximando la curva a esa recta en el punto 0, su ecuacion es f(x) = f_i + m(x - x_i), al cual es precisa en el instante en el que la curva llega a 0.
#S imponemos que f(x)=0, podemos calcular t_c con precision, y eso es lo que aparece en la linea de codigo.

def integrar_trapecio(x, y):
    # Calcula la integral definida mediante la regla del trapecio compuesta vectorizada.
    # Restamos cada elemento al siguiente para obtener los intervalos dx_i = x_{i+1} - x_i
    dx = x[1:] - x[:-1]
    # Calculamos la altura media de cada trapecio: (y_i + y_{i+1}) / 2
    y_media = 0.5 * (y[:-1] + y[1:])
    # Sumamos el área de todos los trapecios sin usar bucles
    return float(np.sum(y_media * dx))

import numpy as np


def gauss_eliminacion(A, b):
    # Eliminación hacia adelante y sustitución hacia atrás para 3x3 sin bucles
    A_m = np.asarray(A, dtype=float).copy()
    b_v = np.asarray(b, dtype=float).copy()

    # Columna 0: pivoteo parcial y eliminación en filas 1 y 2
    piv0 = int(np.argmax(np.abs(A_m[:, 0])))
    A_m[[0, piv0]] = A_m[[piv0, 0]]
    b_v[[0, piv0]] = b_v[[piv0, 0]]
    fact0 = A_m[1:, 0] / A_m[0, 0]
    A_m[1:, :] -= fact0[:, None] * A_m[0, :]
    b_v[1:] -= fact0 * b_v[0]

    # Columna 1: pivoteo parcial en filas 1..2 y eliminación en fila 2
    piv1 = int(np.argmax(np.abs(A_m[1:, 1]))) + 1
    A_m[[1, piv1]] = A_m[[piv1, 1]]
    b_v[[1, piv1]] = b_v[[piv1, 1]]
    fact1 = A_m[2, 1] / A_m[1, 1]
    A_m[2, 1:] -= fact1 * A_m[1, 1:]
    b_v[2] -= fact1 * b_v[1]

    # Sustitución hacia atrás (3x3)
    x2 = b_v[2] / A_m[2, 2]
    x1 = (b_v[1] - A_m[1, 2] * x2) / A_m[1, 1]
    x0 = (b_v[0] - A_m[0, 1] * x1 - A_m[0, 2] * x2) / A_m[0, 0]
    return np.array([x0, x1, x2], dtype=float)


def descomposicion_lu(A, b):
    # Factorización A = L @ U para 3x3 y resolución de L @ y = b y U @ x = y sin bucles
    A_m = np.asarray(A, dtype=float)
    b_v = np.asarray(b, dtype=float)

    L = np.eye(3, dtype=float)
    U = A_m.copy()

    # Paso 0
    L[1:, 0] = U[1:, 0] / U[0, 0]
    U[1:, :] -= L[1:, [0]] * U[[0], :]

    # Paso 1
    L[2:, 1] = U[2:, 1] / U[1, 1]
    U[2:, 1:] -= L[2:, [1]] * U[[1], 1:]

    # Sustitución hacia adelante: L @ y = b
    y0 = b_v[0]
    y1 = b_v[1] - L[1, 0] * y0
    y2 = b_v[2] - L[2, 0] * y0 - L[2, 1] * y1

    # Sustitución hacia atrás: U @ x = y
    x2 = y2 / U[2, 2]
    x1 = (y1 - U[1, 2] * x2) / U[1, 1]
    x0 = (y0 - U[0, 1] * x1 - U[0, 2] * x2) / U[0, 0]
    return np.array([x0, x1, x2], dtype=float)


def jacobi(A, b, tol=1e-10, n_iter=200):
    # Forma matricial estacionaria x^(k+1) = D^(-1) (b - (L + U) x^(k)) sin bucles
    A_m = np.asarray(A, dtype=float)
    b_v = np.asarray(b, dtype=float)
    diag = np.diag(A_m)
    R = A_m - np.diagflat(diag)

    # Matriz de iteración T_J = -D^(-1) R y término independiente c_J = D^(-1) b
    T_j = -R / diag[:, None]
    c_j = b_v / diag

    # Potencia matricial vectorizada: x^(k) = T_j^k x^(0) + (I - T_j^k)(I - T_j)^(-1) c_j
    I = np.eye(3, dtype=float)
    T_pow = np.linalg.matrix_power(T_j, n_iter)
    x_sol = T_pow @ np.zeros(3, dtype=float) + np.linalg.solve(I - T_j, (I - T_pow) @ c_j)
    return x_sol


def gauss_seidel(A, b, n_iter=200):
    # Forma matricial estacionaria (D + L) x^(k+1) = b - U x^(k) sin bucles
    A_m = np.asarray(A, dtype=float)
    b_v = np.asarray(b, dtype=float)

    DL = np.tril(A_m)      # D + L (triangular inferior)
    U = np.triu(A_m, k=1)  # Estrictamente triangular superior

    # x^(k+1) = T_GS x^(k) + c_GS, con T_GS = -(D + L)^(-1) U y c_GS = (D + L)^(-1) b
    T_gs = -np.linalg.solve(DL, U)
    c_gs = np.linalg.solve(DL, b_v)

    I = np.eye(3, dtype=float)
    T_pow = np.linalg.matrix_power(T_gs, n_iter)
    x_sol = T_pow @ np.zeros(3, dtype=float) + np.linalg.solve(I - T_gs, (I - T_pow) @ c_gs)
    return x_sol

import numpy as np

def ajuste_lineal(V, F):
    V = np.asarray(V, dtype=float)
    F = np.asarray(F, dtype=float)
    N = V.size
      
    A = np.array([[np.dot(V, V), np.sum(V)],
                  [np.sum(V),    N        ]])
    b = np.array([np.dot(V, F), np.sum(F)])

    m, c = np.linalg.solve(A, b)

    # Métricas de bondad del ajuste (vectorizadas)
    F_pred = m * V + c
    ss_res = np.sum((F - F_pred) ** 2)
    ss_tot = np.sum((F - np.mean(F)) ** 2)
    r2  = 1.0 - ss_res / ss_tot
    mse = np.mean((F - F_pred) ** 2)

    return m, c, r2, mse


def predecir_empuje(m, c, V):
    """Evalúa el modelo F = m·V + c (vectorizado)."""
    return m * np.asarray(V, dtype=float) + c

#regresion lineal sin numpy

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


def my_predecirempuje(a0, a1, V):
    """Evalúa F = a0 + a1·V para un valor o lista de voltajes."""
    if isinstance(V, (list, tuple)):
        return [a0 + a1 * v for v in V]
    return a0 + a1 * V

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
