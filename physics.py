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

V_sensor = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])  # [V]
F_real = np.array([2.4, 5.1, 7.6, 9.9, 12.6, 15.0, 17.4, 20.1, 22.5, 25.1])  # [kN]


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


def apartado_2_calibracion_motor(V_test=4.0, imprimir=True):
    m, c, r2, mse = mt.ajuste_lineal(V_sensor, F_real)
    F_test = float(mt.predecir_empuje(m, c, V_test))
    if imprimir:
        fondo_escala = float(mt.predecir_empuje(m, c, 5.0))
        offset_rel = abs(c) / fondo_escala * 100.0
        print(
            f"Calibración: m = {m:.4f} kN/V, c = {c:.4f} kN | "
            f"R² = {r2:.6f}, MSE = {mse:.4f} kN²."
        )
        print(
            f"Empuje estimado a V* = {V_test:.2f} V -> F* = {F_test:.2f} kN "
            f"(offset relativo: {offset_rel:.2f}% del fondo de escala, "
            f"coherente con célula de carga de ~{fondo_escala:.0f} kN)."
        )
    return V_sensor, F_real, m, c, r2, mse, F_test


def apartado_4_regimen_transonico(mach_critico, imprimir=True):
    h = 300 * t_vuelo
    T = np.interp(h, h_atm, T_atm)
    a = np.sqrt(T * GAMMA * R_AIRE)
    M = v_vuelo / a
    t_c = mt.raiz_cambio_signo(t_vuelo, M - mach_critico)
    if imprimir:
        if t_c is not None:
            print(f"El cohete alcanza Mach {mach_critico:.2f} en t = {t_c:.2f} s, "
                  f"entrando en régimen supersónico/transónico.")
        else:
            print(f"El cohete nunca alcanza Mach {mach_critico:.2f} "
                  f"(su máximo es {M.max():.2f}).")
    return t_vuelo, M, t_c


def apartado_6_altitud_apogeo(imprimir=True):
    h_total = mt.integrar_trapecio(t_vuelo, v_vuelo)
    if imprimir:
        print(f"La altitud total alcanzada en el apogeo (t = {t_vuelo[-1]:.0f} s) es de "
              f"{h_total:.2f} m ({h_total / 1000:.2f} km), cota coherente con un "
              f"cohete sonda suborbital alcanzando la estratosfera baja.")
    return t_vuelo, v_vuelo, h_total
