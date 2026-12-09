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

def gauss_eliminacion(A, b):
    A_m = np.asarray(A, dtype=float).copy()
    b_v = np.asarray(b, dtype=float).copy()
    n = len(b_v)

    for k in range(n - 1):
        pivote = np.argmax(np.abs(A_m[k:, k])) + k
        if pivote != k:
            A_m[[k, pivote]] = A_m[[pivote, k]]
            b_v[[k, pivote]] = b_v[[pivote, k]]
        factores = A_m[k + 1 :, k] / A_m[k, k]
        A_m[k + 1 :, k:] -= factores[:, None] * A_m[k, k:]
        b_v[k + 1 :] -= factores * b_v[k]

    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = (b_v[i] - np.dot(A_m[i, i + 1 :], x[i + 1 :])) / A_m[i, i]
    return x


def descomposicion_lu(A, b):
    A_m = np.asarray(A, dtype=float)
    b_v = np.asarray(b, dtype=float)
    n = len(b_v)
    L = np.eye(n, dtype=float)
    U = A_m.copy()

    for k in range(n - 1):
        factores = U[k + 1 :, k] / U[k, k]
        L[k + 1 :, k] = factores
        U[k + 1 :, k:] -= factores[:, None] * U[k, k:]

    y = np.zeros(n, dtype=float)
    for i in range(n):
        y[i] = b_v[i] - np.dot(L[i, :i], y[:i])

    x = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i + 1 :], x[i + 1 :])) / U[i, i]
    return x


def jacobi(A, b, tol=1e-10, max_iter=500):
    A_m = np.asarray(A, dtype=float)
    b_v = np.asarray(b, dtype=float)
    diag = np.diag(A_m)
    R = A_m - np.diagflat(diag)
    x = np.zeros_like(b_v, dtype=float)

    for _ in range(max_iter):
        x_nuevo = (b_v - R @ x) / diag
        if np.linalg.norm(x_nuevo - x, ord=np.inf) < tol:
            return x_nuevo
        x = x_nuevo
    return x


def gauss_seidel(A, b, tol=1e-10, max_iter=500):
    A_m = np.asarray(A, dtype=float)
    b_v = np.asarray(b, dtype=float)
    n = len(b_v)
    x = np.zeros_like(b_v, dtype=float)

    for _ in range(max_iter):
        x_ant = x.copy()
        for i in range(n):
            suma = np.dot(A_m[i, :i], x[:i]) + np.dot(A_m[i, i + 1 :], x_ant[i + 1 :])
            x[i] = (b_v[i] - suma) / A_m[i, i]
        if np.linalg.norm(x - x_ant, ord=np.inf) < tol:
            return x
    return x
```[cite: 25, 27]
