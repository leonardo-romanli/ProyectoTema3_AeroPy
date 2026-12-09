import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider
import numpy as np
import physics as ph


def crear_interfaz_grafica():
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
    plt.rcParams["font.size"] = 10

    COLOR_FONDO = "#4495ff"      # ventana
    COLOR_PANEL = "#0e56b3"      # paneles
    COLOR_GRAFICA = "#d6e8ff"    # gráfica
    COLOR_TEXTO = "#000000"
    COLOR_ACENTO = "#ff4800"     # naranja cohete

    fig = plt.figure(figsize=(10, 5.5))
    ax = fig.add_axes([0.35, 0.25, 0.6, 0.65])          # eje principal
    ax_radio = fig.add_axes([0.03, 0.4, 0.2, 0.4])      # panel izquierdo
    ax_slider_v = fig.add_axes([0.35, 0.08, 0.6, 0.04])  # slider Apartado 2
    ax_slider_t = fig.add_axes([0.35, 0.08, 0.6, 0.04])  # slider Apartado 3
    ax_slider_m = fig.add_axes([0.35, 0.08, 0.6, 0.04])  # slider Apartado 4

    fig.patch.set_facecolor(COLOR_FONDO)
    ax.set_facecolor(COLOR_GRAFICA)
    ax_slider_v.set_facecolor(COLOR_PANEL)
    ax_slider_t.set_facecolor(COLOR_PANEL)
    ax_slider_m.set_facecolor(COLOR_PANEL)
    ax_radio.set_facecolor(COLOR_PANEL)

    # ---------- Dibujos: cada función solo dibuja ----------
    def dibujo1(imprimir=False):
        apoyos, reacciones = ph.apartado_1_balance_masas(imprimir)
        r_kn = reacciones / 1000.0
        ax.bar(apoyos, r_kn, color=COLOR_ACENTO, edgecolor="black", label="Reacción [kN]")
        ax.margins(y=0.35)
        txt = (
            f"R1 = {r_kn[0]:.2f} kN | R2 = {r_kn[1]:.2f} kN | R3 = {r_kn[2]:.2f} kN\n"
            f"Suma = {np.sum(reacciones):.1f} N"
        )
        ax.text(0.02, 0.95, txt, transform=ax.transAxes, va="top")
        ax.set_xlabel("Apoyo de la plataforma")
        ax.set_ylabel("Fuerza de reacción [kN]")
        ax.set_title("Apartado 1: balance de masas en plataforma")
        ax.grid(True, axis="y", alpha=0.4)
        ax.legend(loc="upper right")

    def dibujo2(imprimir=False):
        V_star = slider_v.val
        V, F, m, c, r2, mse, F_star = ph.apartado_2_calibracion_motor(V_star, imprimir)
        V_line = np.linspace(V.min() - 0.2, V.max() + 0.2, 200)

        ax.scatter(V, F, color="crimson", zorder=3, s=55, label="Datos de calibración")
        ax.plot(V_line, m * V_line + c, color="navy", lw=2,
                label=f"F = {m:.2f}·V + {c:.2f}")
        ax.plot([V_star], [F_star], "go", ms=9, zorder=5,
                label=f"Consigna: {V_star:.2f} V → {F_star:.2f} kN")

        ax.text(0.56, 0.14,
                f"m = {m:.3f} kN/V\nc = {c:.3f} kN\n"
                f"R² = {r2:.5f}\nMSE = {mse:.4f} kN²",
                transform=ax.transAxes,
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
        ax.set_xlabel("Voltaje del sensor [V]")
        ax.set_ylabel("Empuje real [kN]")
        ax.set_title("Apartado 2: calibración del motor (regresión lineal)")
        ax.grid(True, alpha=0.4)
        ax.legend(loc="upper left")

    def dibujo3(imprimir=False):
        t_marca = slider_t.val
        t, _, T_dict = ph.apartado_3_perfil_atmosferico(imprimir)
        ax.plot(t, T_dict["Numpy"], "b-", lw=2, label="Numpy (np.interp)")
        ax.plot(t, T_dict["Vandermonde"], "r--", label="Vandermonde")
        ax.plot(t, T_dict["Lagrange"], "g:", lw=2, label="Lagrange")
        ax.axvline(t_marca, color="gray", ls="-.", lw=1)

        T_np = ph.temperatura_en_instante(t_marca, "Numpy")
        T_vd = ph.temperatura_en_instante(t_marca, "Vandermonde")
        T_lg = ph.temperatura_en_instante(t_marca, "Lagrange")
        ax.plot(t_marca, T_np, "bo")
        ax.plot(t_marca, T_vd, "rs")
        ax.plot(t_marca, T_lg, "g^")

        txt = (
            f"t = {t_marca:.1f} s | h = {float(ph.altitud_modelo(t_marca)):.0f} m\n"
            f"Numpy:       {T_np:.2f} K\n"
            f"Vandermonde: {T_vd:.2f} K\n"
            f"Lagrange:    {T_lg:.2f} K"
        )
        ax.text(0.97, 0.95, txt, transform=ax.transAxes, ha="right", va="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))
        ax.set_xlabel("Tiempo [s]")
        ax.set_ylabel("Temperatura [K]")
        ax.set_title("Apartado 3: temperatura ambiente durante el vuelo")
        ax.grid(True, alpha=0.4)
        ax.legend(loc="lower left")

    def dibujo4(imprimir=False):
        Mc = slider_m.val
        t, M, tc = ph.apartado_4_regimen_transonico(Mc, imprimir)
        ax.plot(t, M, label="M(t)")
        ax.axhline(Mc, color="r", ls="--", label=f"M = {Mc:.2f}")
        if tc is not None:
            ax.axvline(tc, color="g", ls=":", label=f"t_c = {tc:.2f} s")
        txt = f"t_c = {tc:.2f} s" if tc is not None else "Sin solución"
        ax.text(0.02, 0.95, txt, transform=ax.transAxes, va="top")
        ax.set_xlabel("t [s]")
        ax.set_ylabel("Mach")
        ax.set_title("Apartado 4: régimen transónico")
        ax.legend(loc="lower right")

    def dibujo6(imprimir=False):
        t, v, h_total = ph.apartado_6_altitud_apogeo(imprimir)
        ax.plot(t, v, color="navy", label="v(t) [m/s]")
        ax.fill_between(t, v, color="skyblue", alpha=0.45, label="Área = h_total")
        ax.set_ylim(0, v.max() * 1.18)
        ax.text(0.02, 0.95, f"h_total = {h_total:.2f} m ({h_total/1000:.2f} km)",
                transform=ax.transAxes, va="top")
        ax.set_xlabel("t [s]")
        ax.set_ylabel("Velocidad [m/s]")
        ax.set_title("Apartado 6: altitud de apogeo (regla del trapecio)")
        ax.grid(True, alpha=0.4)
        ax.legend(loc="upper right")

    def dibujo_pendiente(n):
        ax.text(0.5, 0.5, f"Apartado {n}: pendiente",
                ha="center", va="center", transform=ax.transAxes)

    # ---------- Registro: aquí se añaden los apartados ----------
    apartados = {
        1: dibujo1,
        2: dibujo2,
        3: dibujo3,
        4: dibujo4,
        6: dibujo6,
    }

    # ---------- Widgets ----------
    etiquetas = ["Apartado 1", "Apartado 2", "Apartado 3",
                 "Apartado 4", "Apartado 5", "Apartado 6"]
    radio = RadioButtons(ax_radio, etiquetas)
    plt.setp(radio.labels, color=COLOR_TEXTO, fontsize=11)

    slider_v = Slider(ax_slider_v, "Voltaje V* [V]", 0.0, 5.0, valinit=4.0,
                      color=COLOR_ACENTO)
    slider_v.label.set_color(COLOR_TEXTO)
    slider_v.valtext.set_color(COLOR_TEXTO)

    slider_t = Slider(ax_slider_t, "Tiempo t [s]", 0.0, 60.0, valinit=30.0,
                      color=COLOR_ACENTO)
    slider_t.label.set_color(COLOR_TEXTO)
    slider_t.valtext.set_color(COLOR_TEXTO)

    slider_m = Slider(ax_slider_m, "Mach crítico", 0.8, 2.5, valinit=1.2,
                      color=COLOR_ACENTO)
    slider_m.label.set_color(COLOR_TEXTO)
    slider_m.valtext.set_color(COLOR_TEXTO)

    # ---------- Un único sitio que redibuja ----------
    def mostrar(n, imprimir):
        ax.clear()
        ax_slider_v.set_visible(n == 2)
        ax_slider_t.set_visible(n == 3)
        ax_slider_m.set_visible(n == 4)
        if n in apartados:
            apartados[n](imprimir)
        else:
            dibujo_pendiente(n)
        fig.canvas.draw_idle()

    def actualizar_radio(etiqueta):
        n = int(etiqueta.split()[-1])
        mostrar(n, imprimir=True)

    def actualizar_slider_v(valor):
        mostrar(2, imprimir=False)

    def actualizar_slider_t(valor):
        mostrar(3, imprimir=False)

    def actualizar_slider_m(valor):
        mostrar(4, imprimir=False)

    radio.on_clicked(actualizar_radio)
    slider_v.on_changed(actualizar_slider_v)
    slider_t.on_changed(actualizar_slider_t)
    slider_m.on_changed(actualizar_slider_m)

    actualizar_radio(radio.value_selected)
    plt.show()
