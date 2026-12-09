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
