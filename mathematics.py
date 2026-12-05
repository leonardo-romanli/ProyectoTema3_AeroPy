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

