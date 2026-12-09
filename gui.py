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
    ax = fig.add_axes([0.35, 0.25, 0.6, 0.65])       # eje principal
    ax_radio = fig.add_axes([0.03, 0.4, 0.2, 0.4])   # panel izquierdo
    ax_slider = fig.add_axes([0.35, 0.08, 0.6, 0.04])

    fig.patch.set_facecolor(COLOR_FONDO)
    ax.set_facecolor(COLOR_GRAFICA)
    ax_slider.set_facecolor(COLOR_PANEL)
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

    def dibujo4(imprimir=False):
        Mc = slider.val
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
        4: dibujo4,
        6: dibujo6,
        # 2: dibujo2,
    }

    # ---------- Widgets ----------
    etiquetas = ["Apartado 1", "Apartado 2", "Apartado 3",
                 "Apartado 4", "Apartado 5", "Apartado 6"]
    radio = RadioButtons(ax_radio, etiquetas)
    plt.setp(radio.labels, color=COLOR_TEXTO, fontsize=11)

    slider = Slider(ax_slider, "Mach crítico", 0.8, 2.5, valinit=1.2,
                    color=COLOR_ACENTO)
    slider.label.set_color(COLOR_TEXTO)
    slider.valtext.set_color(COLOR_TEXTO)

    # ---------- Un único sitio que redibuja ----------
    def mostrar(n, imprimir):
        ax.clear()
        ax_slider.set_visible(n == 4)      # el slider solo se ve en el 4
        if n in apartados:
            apartados[n](imprimir)
        else:
            dibujo_pendiente(n)
        fig.canvas.draw_idle()

    def actualizar_radio(etiqueta):
        n = int(etiqueta.split()[-1])      # "Apartado 4" -> 4
        mostrar(n, imprimir=True)          # al elegir apartado: imprime

    def actualizar_slider(valor):
        mostrar(4, imprimir=False)         # al arrastrar: no imprime

    radio.on_clicked(actualizar_radio)
    slider.on_changed(actualizar_slider)

    actualizar_radio(radio.value_selected)  # dibuja lo que haya en el botón marcado
    plt.show()

# ============================================================
#  gui_calibracion.py
#  Panel matplotlib para el apartado 2 + Slider interactivo.
# ============================================================
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from mathematics import my_regresion, my_predecirempuje

def dibujar_calibracion(ax, voltaje_sensor, fuerza_real, res):
    """Dibuja la gráfica estática del ajuste en un Axes dado."""
    m, c = res["m"], res["c"]

    ax.clear()
    V_line = np.linspace(voltaje_sensor.min() - 0.2,
                         voltaje_sensor.max() + 0.2, 200)

    ax.scatter(voltaje_sensor, fuerza_real,
               color='tab:red', zorder=3, s=60,
               label='Datos de calibración')
    ax.plot(V_line, my_predecirempuje(c, m, V_line),
            'b-', lw=2, label=f'F = {m:.2f}·V + {c:.2f}')

    ax.set_xlabel('Voltaje del sensor [V]')
    ax.set_ylabel('Empuje real [kN]')
    ax.set_title('2. Calibración del motor — Regresión lineal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left')

    # Reporte numérico superpuesto (requisito GUI)
    ax.text(0.55, 0.15,
            f"m = {m:.3f} kN/V\n"
            f"c = {c:.3f} kN\n"
            f"R² = {res['r2']:.5f}\n"
            f"MSE = {res['mse']:.3f} kN²",
            transform=ax.transAxes, fontsize=11,
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.85))

    return ax


def crear_panel_interactivo(fig, ax_graf, ax_slider,
                            voltaje_sensor, fuerza_real, res):
    """
    Añade un Slider que varía el voltaje de consigna V* y muestra
    en tiempo real el empuje estimado F* = m·V* + c.
    """
    m, c = res["m"], res["c"]

    # Texto dinámico sobre la gráfica
    txt = ax_graf.text(0.55, 0.55, "", transform=ax_graf.transAxes,
                       fontsize=11, color='darkgreen',
                       bbox=dict(boxstyle='round', facecolor='honeydew', alpha=0.9))

    # Slider: voltaje de consigna entre 0 y 5 V
    slider = Slider(ax_slider, 'V* [V]', 0.0, 5.0,
                    valinit=res["V_test"], valstep=0.01)

    # Punto móvil sobre la recta de ajuste
    punto, = ax_graf.plot([res["V_test"]], [res["F_test"]],
                          'go', ms=10, zorder=5)

    def _update(val):
        F_est = float(my_predecirempuje(c,m, val))
        punto.set_data([val], [F_est])
        txt.set_text(f"V* = {val:.2f} V  →  F* = {F_est:.2f} kN")
        fig.canvas.draw_idle()

    slider.on_changed(_update)
    _update(res["V_test"])   # estado inicial

    return slider
