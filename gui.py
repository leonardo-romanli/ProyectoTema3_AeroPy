import matplotlib.pyplot as plt
from matplotlib.widgets import RadioButtons, Slider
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

    def dibujo_pendiente(n):
        ax.text(0.5, 0.5, f"Apartado {n}: pendiente",
                ha="center", va="center", transform=ax.transAxes)

    # ---------- Registro: aquí se añaden los apartados ----------
    apartados = {
        4: dibujo4,
        # 1: dibujo1,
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