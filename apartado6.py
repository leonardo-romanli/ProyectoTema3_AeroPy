import numpy as np
import matplotlib.pyplot as plt

# Datos de partida del Tema 3
t_vuelo = np.linspace(0, 60, 1200)  # Tiempo [s] (muestreo a 20 Hz)
v_vuelo = 800 * np.sin(np.pi * t_vuelo / 60) * np.exp(-0.02 * t_vuelo)  # Velocidad [m/s]


def calcular_altitud_apogeo(t: np.ndarray, v: np.ndarray) -> float:
    """
    Calcula la altitud total (apogeo) integrando v(t) mediante la regla
    del trapecio compuesta de forma puramente vectorizada.
    """
    dt = t[1:] - t[:-1]
    v_media = 0.5 * (v[:-1] + v[1:])
    h_total = float(np.sum(v_media * dt))

    print(
        f"[Apartado 6] Altitud de apogeo a t = {t[-1]:.1f} s: {h_total:.2f} m "
        f"({h_total / 1000:.2f} km). Orden de magnitud coherente con un cohete "
        "sonda suborbital que alcanza la estratosfera baja al anularse su velocidad."
    )
    return h_total


def graficar_apartado_6(ax, t: np.ndarray, v: np.ndarray) -> None:
    """
    Dibuja la curva de velocidad y el área integrada en el eje (ax)
    que le pase la interfaz gráfica principal del grupo.
    """
    h_apogeo = calcular_altitud_apogeo(t, v)

    ax.clear()
    ax.plot(t, v, color="navy", linewidth=2, label="Velocidad $v(t)$")
    ax.fill_between(t, v, color="skyblue", alpha=0.35, label="Área = Altitud $h_{total}$")

    ax.set_title("Apartado 6: Integración de Velocidad y Altitud de Apogeo", fontweight="bold")
    ax.set_xlabel("Tiempo de vuelo [s]")
    ax.set_ylabel("Velocidad vertical [m/s]")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="upper right")

    # Texto con el resultado numérico dentro de la gráfica (obligatorio en rúbrica)
    ax.text(
        0.04, 0.85,
        f"Altitud de apogeo:\n$h_{{total}} = {h_apogeo:.2f}$ m ({h_apogeo/1000:.2f} km)",
        transform=ax.transAxes,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.9, edgecolor="navy")
    )


# Bloque de prueba: solo se ejecuta si lanzas ESTE archivo directamente en VS Code
if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(8, 5))
    graficar_apartado_6(ax, t_vuelo, v_vuelo)
    plt.tight_layout()
    plt.show()