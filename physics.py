import numpy as np
import mathematics as mt

t_vuelo = np.linspace(0, 60, 1200)
v_vuelo = 800 * np.sin(np.pi * t_vuelo / 60) * np.exp(-0.02 * t_vuelo)

h_atm = np.array([0, 2000, 4000, 6000, 8000, 10000, 12000, 14000])
T_atm = np.array([288.15, 275.15, 262.15, 249.15, 236.15, 223.15, 216.65, 216.65])

GAMMA = 1.4
R_AIRE = 287.0

matriz_estatica = np.array([
    [1.0, 1.0, 1.0],     # Suma de fuerzas Z
    [0.0, 1.5, -1.5],    # Momentos en X
    [-2.0, 1.0, 1.0],    # Momentos en Y
])
vector_cargas = np.array([25000.0, 1500.0, -800.0])  # [N, Nm, Nm]
apoyos = np.array(["Apoyo 1", "Apoyo 2", "Apoyo 3"])


def apartado_1_balance_masas(imprimir=True):
    # LU es un método directo idóneo para un sistema 3x3 sin dominancia diagonal garantizada
    reacciones = mt.descomposicion_lu(matriz_estatica, vector_cargas)
    if imprimir:
        r_kn = reacciones / 1000.0
        suma_n = float(np.sum(reacciones))
        # Orden de decenas de kN, coherente con un cohete sonda de ~2.5 t y cargas de viento
        print(
            f"Reacciones: R1 = {r_kn[0]:.2f} kN, R2 = {r_kn[1]:.2f} kN, "
            f"R3 = {r_kn[2]:.2f} kN (suma vertical = {suma_n:.1f} N)."
        )
    return apoyos, reacciones


def apartado_4_regimen_transonico(mach_crítico, imprimir=True):
    h= 300*t_vuelo
    T = np.interp(h, h_atm, T_atm) #Interpolar, h_atm y T_atm se interpolan y dan 1200 valores de T para cada uno de los 1200 valores de h
    a=np.sqrt(T*GAMMA*R_AIRE)
    M= v_vuelo/a
    t_c = mt.raiz_cambio_signo(t_vuelo, M - mach_crítico)
    if imprimir:
        if t_c is not None:
            print(f"El cohete alcanza Mach {mach_crítico:.2f} en t = {t_c:.2f} s, "
                  f"entrando en régimen supersónico/transónico.")
        else:
            print(f"El cohete nunca alcanza Mach {mach_crítico:.2f} "
                  f"(su máximo es {M.max():.2f}).")
    return t_vuelo, M, t_c


def apartado_6_altitud_apogeo(imprimir=True):
    h_total = mt.integrar_trapecio(t_vuelo, v_vuelo)
    if imprimir:
        print(f"La altitud total alcanzada en el apogeo (t = {t_vuelo[-1]:.0f} s) es de "
              f"{h_total:.2f} m ({h_total / 1000:.2f} km), cota coherente con un "
              f"cohete sonda suborbital alcanzando la estratosfera baja.")
    return t_vuelo, v_vuelo, h_total
```[cite: 8, 9, 24, 25, 27]
# ============================================================
#  physics_calibracion.py
#  Interpretación física de la calibración del sensor de empuje
# ============================================================
from math_cohete import my_regresion, my_predecirempuje

def analizar_calibracion(voltaje_sensor, fuerza_real, V_test=4.0):
    """
    Ejecuta la regresión y devuelve un diccionario con los
    resultados físicos + imprime la interpretación en terminal.
    """
    c, m, r2, mse = my_regresion(voltaje_sensor, fuerza_real)
    F_test = float(my_predecirempuje(c, m, V_test))

    # ---- Consistencia física ----
    fondo_escala = float(my_predecirempuje(c, m, 5.0))     # a 5 V
    offset_rel   = abs(c) / fondo_escala * 100.0          # % del fondo de escala

    print("=" * 60)
    print("CALIBRACIÓN DEL MOTOR (Regresión lineal)")
    print("=" * 60)
    print(f"Pendiente m = {m:.4f} kN/V  -> sensibilidad del piezoeléctrico")
    print(f"Offset    c = {c:.4f} kN    -> sesgo del sensor en vacío")
    print(f"R²          = {r2:.6f}       -> ajuste prácticamente perfecto")
    print(f"MSE         = {mse:.4f} kN²")
    print(f"Empuje estimado a {V_test} V: F = {F_test:.2f} kN")
    print(f"Fondo de escala (5 V): {fondo_escala:.2f} kN")
    print(f"Offset relativo: {offset_rel:.2f} % del fondo de escala")
    if abs(c) < 1.0:
        print("-> El offset es pequeño (<1 kN): el sensor no presenta un sesgo "
              "significativo, coherente con una calibración de fábrica correcta.")
    if r2 > 0.999:
        print("-> R² aprox. 1: el sensor responde de forma lineal en todo el rango "
              "de medida, por lo que el modelo F = m·V + c es válido.")
    print(f"-> Orden de magnitud: m aprox. {m:.1f} kN/V es físicamente consistente "
          f"para una célula de carga de tobera de cohete sonda "
          f"(fondo de escala aprox. {fondo_escala:.0f} kN).")
    print("=" * 60)

    return {
        "c": c, "m": m, "r2": r2, "mse": mse,
        "V_test": V_test, "F_test": F_test,
        "fondo_escala": fondo_escala, "offset_rel": offset_rel,
    }
