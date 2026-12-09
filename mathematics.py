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

def resolver_sistema_lineal(A, b):
    # Resuelve el sistema lineal A @ x = b mediante descomposición LU vectorizada
    return np.linalg.solve(np.asarray(A, dtype=float), np.asarray(b, dtype=float))
