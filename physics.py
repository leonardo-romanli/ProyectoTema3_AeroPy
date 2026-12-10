import numpy as np
import mathematics as mt

t_vuelo = np.linspace(0, 60, 1200)
v_vuelo = 800 * np.sin(np.pi * t_vuelo / 60) * np.exp(-0.02 * t_vuelo)

h_atm = np.array([0, 2000, 4000, 6000, 8000, 10000, 12000, 14000])
T_atm = np.array([288.15, 275.15, 262.15, 249.15, 236.15, 223.15, 216.65, 216.65])

GAMMA = 1.4
R_AIRE = 287.0
G0 = 9.80665
VELOCIDAD_ASCENSO = 300.0  # [m/s] modelo h(t) = 300 * t

matriz_estatica = np.array([
    [1.0, 1.0, 1.0],     # Suma de fuerzas Z
    [0.0, 1.5, -1.5],    # Momentos en X
    [-2.0, 1.0, 1.0],    # Momentos en Y
])
vector_cargas = np.array([25000.0, 1500.0, -800.0])  # [N, Nm, Nm]
apoyos = np.array(["Apoyo 1", "Apoyo 2", "Apoyo 3"])

V_sensor = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0])      # [V]
F_real = np.array([2.4, 5.1, 7.6, 9.9, 12.6, 15.0, 17.4, 20.1, 22.5, 25.1])  # [kN]


def apartado_1_balance_masas(imprimir=True):
    reacciones = mt.descomposicion_lu(matriz_estatica, vector_cargas)
    if imprimir:
        r_kn = reacciones / 1000.0
        suma_n = float(np.sum(reacciones))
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


# ==============================================================================
# APARTADO 3: PERFIL ATMOSFÉRICO (INTERPOLACIÓN 1D: VANDERMONDE, LAGRANGE Y NUMPY)
# ==============================================================================
def altitud_modelo(t):
    return VELOCIDAD_ASCENSO * np.asarray(t)


def ajustar_a_rango(h, h_nodos):
    return np.clip(h, np.min(h_nodos), np.max(h_nodos))


def apartado_3_perfil_atmosferico(imprimir=True):
    h_cohete = altitud_modelo(t_vuelo)
    h_eval = ajustar_a_rango(h_cohete, h_atm)

    T_np = np.interp(h_cohete, h_atm, T_atm)
    T_vd = np.asarray(mt.my_interpolation_vandermonde(h_atm, T_atm, h_eval), dtype=float)
    T_lg = np.asarray(mt.my_interpolation_lagrange(h_atm, T_atm, h_eval), dtype=float)

    if imprimir:
        cond = np.linalg.cond(np.asarray(mt.matriz_vandermonde(h_atm), dtype=float))
        dif_vd_lg = np.max(np.abs(T_vd - T_lg))
        dif_pol_np = np.max(np.abs(T_vd - T_np))
        t_fuera = h_atm[-1] / VELOCIDAD_ASCENSO
        print("--- APARTADO 3: PERFIL ATMOSFÉRICO (INTERPOLACIÓN 1D) ---")
        print(f"T(0) = {T_np[0]:.2f} K -> T(final) = {T_np[-1]:.2f} K (meseta isoterma a 12 km)")
        print(
            f"Polinomio grado {h_atm.size - 1}: cond(V) = {cond:.2e} | "
            f"Máx |Vd - Lg| = {dif_vd_lg:.2e} K | Máx |Pol - np.interp| = {dif_pol_np:.2f} K (Runge)."
        )
        if np.any(h_cohete > h_atm[-1]):
            print(
                f"Aviso: desde t = {t_fuera:.1f} s el cohete supera la tabla ISA "
                f"({h_atm[-1]:.0f} m); se mantiene T = 216.65 K constante."
            )

    return t_vuelo, h_cohete, {"Numpy": T_np, "Vandermonde": T_vd, "Lagrange": T_lg}


def temperatura_en_instante(t, metodo="Numpy"):
    h = float(ajustar_a_rango(altitud_modelo(t), h_atm))
    if metodo == "Vandermonde":
        return float(mt.my_interpolation_vandermonde(h_atm, T_atm, [h])[0])
    if metodo == "Lagrange":
        return float(mt.my_interpolation_lagrange(h_atm, T_atm, [h])[0])
    return float(np.interp(h, h_atm, T_atm))


# ==============================================================================
# APARTADO 4: CEROS DE FUNCIONES (BISECCIÓN, NEWTON Y NUMPY)
# ==============================================================================
def _evaluar_mach(t):
    t_arr = np.asarray(t, dtype=float)
    v = 800.0 * np.sin(np.pi * t_arr / 60.0) * np.exp(-0.02 * t_arr)
    h = altitud_modelo(t_arr)
    T = np.interp(h, h_atm, T_atm)
    a = np.sqrt(T * GAMMA * R_AIRE)
    return v / a


def apartado_4_regimen_transonico(mach_critico=1.2, imprimir=True):
    M = _evaluar_mach(t_vuelo)
    f_discreta = M - mach_critico
    f_objetivo = lambda t: _evaluar_mach(t) - mach_critico

    a_int, b_int = mt.intervalos_cambio_signo(t_vuelo, f_discreta)

    t_biseccion = mt.my_biseccion(f_objetivo, a_int, b_int)
    t_newton = mt.my_newton(f_objetivo, 0.5 * (a_int + b_int))
    t_numpy = mt.cero_numpy(t_vuelo, f_discreta)
    t_raices = t_newton

    if imprimir:
        print("--- APARTADO 4: RÉGIMEN TRANSÓNICO / SUPERSÓNICO ---")
        if t_raices.size > 0:
            regimen = "supersónico" if mach_critico >= 1.2 else "transónico"
            print(
                f"Para M_crít = {mach_critico:.2f}, el cohete entra en régimen {regimen} "
                f"en t1 = {t_raices[0]:.4f} s"
                + (f" y sale en t2 = {t_raices[1]:.4f} s (duración: {t_raices[1] - t_raices[0]:.2f} s)."
                   if t_raices.size > 1 else ".")
            )
            print(
                f"Comparativa métodos (entrada t1): "
                f"Newton = {t_newton[0]:.5f} s | "
                f"Bisección = {t_biseccion[0]:.5f} s | "
                f"NumPy = {t_numpy[0]:.5f} s."
            )
        else:
            print(
                f"El cohete nunca alcanza Mach {mach_critico:.2f} "
                f"(su pico máximo es M_máx = {M.max():.2f} en t = {t_vuelo[np.argmax(M)]:.2f} s)."
            )

    resultados = {
        "raices": t_raices,
        "biseccion": t_biseccion,
        "newton": t_newton,
        "numpy": t_numpy,
        "m_max": float(M.max()),
    }
    return t_vuelo, M, resultados


# ==============================================================================
# APARTADO 5: ACELERÓMETRO VIRTUAL (DERIVACIÓN NUMÉRICA DE 2º ORDEN)
# ==============================================================================
def apartado_5_acelerometro(t_eval=None, imprimir=True):
    a_3pts = mt.my_derivada_3_puntos(t_vuelo, v_vuelo)
    a_np = mt.derivada_numpy(t_vuelo, v_vuelo)

    idx_max = int(np.argmax(a_3pts))
    idx_min = int(np.argmin(a_3pts))
    t_vmax = mt.raiz_cambio_signo(t_vuelo, a_3pts)
    dif_max = float(np.max(np.abs(a_3pts - a_np)))

    a_inst = float(np.interp(t_eval, t_vuelo, a_3pts)) if t_eval is not None else float(a_3pts[0])

    if imprimir:
        print("--- APARTADO 5: ACELERÓMETRO VIRTUAL (DERIVACIÓN 3 PUNTOS) ---")
        print(
            f"Aceleración máxima: a_máx = {a_3pts[idx_max]:.2f} m/s² "
            f"({a_3pts[idx_max] / G0:.2f} g) en t = {t_vuelo[idx_max]:.2f} s (ignición)."
        )
        print(
            f"Deceleración máxima: a_mín = {a_3pts[idx_min]:.2f} m/s² "
            f"({a_3pts[idx_min] / G0:.2f} g) en t = {t_vuelo[idx_min]:.2f} s "
            f"(resistencia aerodinámica y gravedad tras el apagado del motor)."
        )
        if t_vmax is not None:
            print(
                f"Cruce por a = 0 m/s² en t = {t_vmax:.2f} s (instante de velocidad máxima v_máx = {v_vuelo.max():.1f} m/s) | "
                f"Diferencia máx |my_3pts - np.gradient| = {dif_max:.2e} m/s²."
            )

    resumen = {
        "a_3pts": a_3pts,
        "a_np": a_np,
        "a_max": float(a_3pts[idx_max]),
        "t_amax": float(t_vuelo[idx_max]),
        "a_min": float(a_3pts[idx_min]),
        "t_amin": float(t_vuelo[idx_min]),
        "t_vmax": t_vmax,
        "dif_max": dif_max,
        "a_inst": a_inst,
    }
    return t_vuelo, resumen


# ==============================================================================
# APARTADO 6: ALTITUD DE APOGEO (INTEGRACIÓN NUMÉRICA)
# ==============================================================================
def apartado_6_altitud_apogeo(imprimir=True):
    h_trap = mt.integrar_trapecio(t_vuelo, v_vuelo)
    h_simp = mt.integrar_simpson(t_vuelo, v_vuelo)
    h_np = float(np.trapezoid(v_vuelo, t_vuelo))

    if imprimir:
        print(
            f"Altitud apogeo (t = {t_vuelo[-1]:.0f} s): "
            f"Trapecio = {h_trap:.2f} m | Simpson = {h_simp:.2f} m | "
            f"NumPy = {h_np:.2f} m ({h_trap / 1000:.2f} km)."
        )
    return t_vuelo, v_vuelo, h_trap
