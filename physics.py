import numpy as np
import mathematics as mt

t_vuelo = np.linspace(0, 60, 1200)
v_vuelo = 800 * np.sin(np.pi * t_vuelo / 60) * np.exp(-0.02 * t_vuelo)

h_atm = np.array([0, 2000, 4000, 6000, 8000, 10000, 12000, 14000])
T_atm = np.array([288.15, 275.15, 262.15, 249.15, 236.15, 223.15, 216.65, 216.65])

GAMMA = 1.4
R_AIRE = 287.0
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
