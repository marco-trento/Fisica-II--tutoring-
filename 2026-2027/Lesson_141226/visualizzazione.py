"""Grafica PyVista per il dipolo oscillante. Le coordinate del disegno sono in unità di lambda."""

import numpy as np
import pyvista as pv

miao = 42
ROSSO = "#b83737"
BLU = "#17385d"
LIVELLI = [-1.45, -0.82, -0.48, -0.27, -0.18, 0.18, 0.27, 0.48, 0.82, 1.45]
FRECCIA = pv.Arrow(start=(-0.5, 0, 0), direction=(1, 0, 0),
                   tip_radius=0.22, tip_length=0.53)


def crea_griglia(limite):
    """Una griglia quadrata nel piano x-z. Lasciamo un piccolo foro alla sorgente."""
    n = 251
    passo = 2 * limite / (n - 1)
    griglia = pv.ImageData(dimensions=(n, 1, n), spacing=(passo, 1, passo),
                           origin=(-limite, 0, -limite))
    x, y, z = griglia.points.T
    return griglia.extract_points(np.hypot(x, z) > 1.5 * passo, adjacent_cells=False)


def prepara_vista(plotter, limite):
    """x verso destra e z verso l'alto, con la stessa scala sui due assi."""
    plotter.set_background("white")
    plotter.camera_position = [(0, -6 * limite, 0), (0, 0, 0), (0, 0, 1)]
    plotter.enable_parallel_projection()
    plotter.camera.parallel_scale = 1.16 * limite
    plotter.add_mesh(pv.Sphere(radius=0.019 * limite), color=BLU, lighting=False)
    # Un segmento lungo mezza lunghezza d'onda dà la scala anche nella vista a 2T.
    inizio = -0.9 * limite
    quota = -0.90 * limite
    scala = pv.Line((inizio, 0, quota), (inizio + 0.5, 0, quota))
    plotter.add_mesh(scala, color="#536377", line_width=2)
    plotter.add_point_labels([[inizio, 0, quota + 0.05 * limite]], ["lambda / 2"],
                             font_size=13, text_color="#536377", shape=None,
                             show_points=False, always_visible=True)


def disegna(plotter, griglia, flusso, t, lunghezza_onda, p_relativo, limite):
    # La funzione fisica riceve le coordinate in metri.
    x, y, z = griglia.points.T
    griglia["flusso"] = flusso(x * lunghezza_onda, z * lunghezza_onda, t)
    linee = griglia.contour(LIVELLI, scalars="flusso")
    plotter.add_mesh(linee.strip(), name="linee", color=ROSSO, line_width=2,
                     reset_camera=False, render=False)

    # Mettiamo qualche freccia dove le linee attraversano l'equatore (z = 0).
    # Qui E punta verso +z se il flusso cresce andando verso l'esterno.
    taglio = linee.slice(normal="z", origin=(0, 0, 0))
    punti = taglio.points[np.isclose(abs(taglio["flusso"]), 0.48)]
    plotter.renderer.remove_actor("frecce", reset_camera=False, render=False)
    if len(punti):
        r = abs(punti[:, 0]) * lunghezza_onda
        h = 0.0001 * lunghezza_onda
        verso = np.sign(flusso(r + h, 0, t) - flusso(r - h, 0, t))
        direzioni = np.zeros_like(punti)
        direzioni[:, 2] = verso
        semi = pv.PolyData(punti)
        semi["verso"] = direzioni
        frecce = semi.glyph(orient="verso", scale=False, geom=FRECCIA, factor=0.082 * limite)
        plotter.add_mesh(frecce, name="frecce", color=ROSSO, lighting=False,
                         reset_camera=False, render=False)

    # Al centro il punto blu resta visibile anche quando il momento è zero.
    plotter.renderer.remove_actor("momento", reset_camera=False, render=False)
    if abs(p_relativo) > 0.05:
        h = 0.11 * limite * p_relativo
        freccia = pv.Arrow(start=(0, -0.01 * limite, -h), direction=(0, 0, 2 * h),
                           scale="auto", shaft_radius=0.055, tip_radius=0.16)
        plotter.add_mesh(freccia, name="momento", color=BLU, lighting=False,
                         reset_camera=False, render=False)






def anima_dipolo(flusso, momento, p0, T, lunghezza_onda):
    plotter = pv.Plotter(window_size=(780, 760), title="Dipolo oscillante")
    limite = 2.1
    griglia = crea_griglia(limite)
    prepara_vista(plotter, limite)
    plotter.add_text("Piano x-z   |   Spazio per pausa o ripresa", position="lower_right",
                     font_size=10, color=BLU)
    fotogramma = 0
    in_pausa = False

    def mostra_fotogramma():
        t = fotogramma * T / 60       # 60 fotogrammi per periodo
        p = momento(t) / p0
        disegna(plotter, griglia, flusso, t, lunghezza_onda, p, limite)
        p_testo = 0 if abs(p) < 0.005 else p
        plotter.add_text(f"t/T = {t/T:.2f}     p/p0 = {p_testo:.2f}", name="tempo",
                         position="upper_left", font_size=14, color=BLU)
        plotter.render()

    def avanza(interactor, evento):
        nonlocal fotogramma
        if not in_pausa:
            fotogramma = (fotogramma + 1) % 121   # dopo 2T ricomincia
            mostra_fotogramma()

    def cambia_pausa():
        nonlocal in_pausa
        in_pausa = not in_pausa

    mostra_fotogramma()
    plotter.add_key_event("space", cambia_pausa)
    plotter.iren.initialize()
    plotter.iren.add_observer("TimerEvent", avanza)
    plotter.iren.create_timer(80)     # millisecondi tra due fotogrammi
    plotter.show()
