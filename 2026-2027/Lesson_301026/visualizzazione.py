"""
visualizzazione.py  --  parte grafica

Funzioni da usare:

    mostra_frecce(campo_biot_savart, filo, L)
        finestra con il filo (dei coni indicano il verso della corrente)
        e il campo magnetico come frecce: direzione di B, colore = |B|

    mostra_linee(traccia_linea, filo, L, semi)
        finestra con il filo e le linee di campo.
        semi è un array con i punti da cui far partire le linee,
        uno per riga.

    Chiamate una dopo l'altra, le due finestre si aprono in sequenza:
    la seconda compare quando chiudete la prima.

campo_biot_savart e traccia_linea sono funzioni scritte da voi:
    B = campo_biot_savart(r, filo)      r = [x, y, z] in metri,
                                        B = [Bx, By, Bz] in tesla
    linea = traccia_linea(filo, partenza, L)
                                        punti della linea di campo che passa
                                        per partenza, uno per riga

filo è un array di punti (uno per riga) che descrive la forma del filo:
la corrente scorre dal primo punto verso l'ultimo.

La regione disegnata è il cubo  -L < x, y, z < +L.

ATTENZIONE: le linee di campo richiedono decine di migliaia di valutazioni
del campo: se Biot-Savart usa un ciclo for sui pezzetti del filo, ci vuole
molto tempo.
"""
import numpy as np
import pyvista as pv

# freccia di lunghezza 1 CENTRATA nell'origine (quella standard di pyvista parte
# dall'origine: la coda sarebbe nel punto e la freccia sembrerebbe spostata)
FRECCIA_CENTRATA = pv.Arrow(start=(-0.5, 0, 0), direction=(1, 0, 0))


# ---------------------------------------------------------------------------
# Un po' di geometria sul filo
# ---------------------------------------------------------------------------
def distanza_dal_filo(punti, filo):
    """Distanza minima di ogni punto dal filo (spezzata di segmenti)."""
    A = filo[:-1]                    # inizio di ogni segmento
    S = filo[1:] - filo[:-1]         # vettore di ogni segmento
    lung2 = np.maximum(np.sum(S**2, axis=1), 1e-30)
    distanze = np.empty(len(punti))
    for i, p in enumerate(punti):
        # proiezione del punto su ogni segmento, limitata agli estremi
        s = np.clip(np.sum((p - A) * S, axis=1) / lung2, 0, 1)
        piede = A + s[:, None] * S
        distanze[i] = np.sqrt(np.min(np.sum((p - piede)**2, axis=1)))
    return distanze


def dentro_la_regione(punti, L, margine=1.0):
    return np.all(np.abs(punti) <= margine * L, axis=-1)


def tratti_dentro(filo, L):
    """Divide il filo nei pezzi contigui che stanno dentro la regione
    (serve per disegnare un filo molto lungo senza farlo uscire dalla scena)."""
    dentro = dentro_la_regione(filo, L, margine=1.05)
    tratti, corrente = [], []
    for p, d in zip(filo, dentro):
        if d:
            corrente.append(p)
        elif len(corrente) > 1:
            tratti.append(np.array(corrente))
            corrente = []
        else:
            corrente = []
    if len(corrente) > 1:
        tratti.append(np.array(corrente))
    return tratti


# ---------------------------------------------------------------------------
# Pezzi della scena
# ---------------------------------------------------------------------------
def nuova_finestra(filo, L):
    """Finestra con sfondo bianco, il filo, il contorno della regione e gli assi."""
    plotter = pv.Plotter(window_size=(1200, 800))
    plotter.set_background("white")
    contorno = pv.Box(bounds=(-L, L, -L, L, -L, L)).outline()
    plotter.add_mesh(contorno, color="lightgray")
    disegna_filo(plotter, filo, L)
    plotter.add_axes()
    plotter.camera_position = [(3.2*L, -3.6*L, 2.4*L), (0, 0, 0), (0, 0, 1)]
    return plotter


def disegna_filo(plotter, filo, L):
    """Il filo come un tubo color rame; dei coni scuri indicano il verso di I."""
    raggio = 0.012 * L                    # raggio del tubo: solo per vederlo
    for tratto in tratti_dentro(filo, L):
        if np.sum(np.linalg.norm(np.diff(tratto, axis=0), axis=1)) == 0:
            continue                      # filo ancora vuoto (tutti i punti uguali)
        tubo = pv.MultipleLines(tratto).tube(radius=raggio, n_sides=24)
        plotter.add_mesh(tubo, color="#c87533", smooth_shading=True)

        # coni equispaziati lungo il tratto (in lunghezza d'arco)
        passi = np.linalg.norm(np.diff(tratto, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(passi)])
        n_coni = max(1, int(s[-1] / (0.5 * L)))
        for s_cono in (np.arange(n_coni) + 0.5) * s[-1] / n_coni:
            j = min(np.searchsorted(s, s_cono), len(tratto) - 1)
            j = max(j, 1)
            direzione = tratto[j] - tratto[j - 1]
            cono = pv.Cone(center=tratto[j], direction=direzione,
                           height=0.07 * L, radius=0.03 * L, resolution=24)
            plotter.add_mesh(cono, color="#3b1f0e")


def disegna_frecce(plotter, campo_biot_savart, filo, L, n=7):
    """Una freccia in ogni punto di una griglia n x n x n: la direzione è
    quella di B, il colore indica il modulo |B| (scala logaritmica)."""
    # questi valori sono arbitrari, potete giocare con la visualizzazione
    lato = 0.85          # le frecce vanno da -lato*L a +lato*L
    vicino = 0.08 * L    # niente frecce più vicine di così al filo

    asse = np.linspace(-lato * L, lato * L, n)
    X, Y, Z = np.meshgrid(asse, asse, asse, indexing="ij")
    punti = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    punti = punti[distanza_dal_filo(punti, filo) > vicino]

    B = np.array([campo_biot_savart(p, filo) for p in punti])
    modulo = np.linalg.norm(B, axis=1)
    punti, B, modulo = punti[modulo > 0], B[modulo > 0], modulo[modulo > 0]
    if len(punti) == 0:
        return

    nuvola = pv.PolyData(punti)
    nuvola["direzione"] = B / modulo[:, None]      # vettore unitario
    nuvola["|B| [T]"] = modulo
    frecce = nuvola.glyph(orient="direzione", scale=False, geom=FRECCIA_CENTRATA,
                          factor=0.16 * L)
    plotter.add_mesh(frecce, scalars="|B| [T]", cmap="viridis", log_scale=True,
                     clim=[modulo.min(), modulo.max()],
                     scalar_bar_args={"vertical": True, "fmt": "%.1e",
                                      "color": "black"})


def disegna_linee(plotter, traccia_linea, filo, L, semi):
    for seme in semi:
        linea = np.asarray(traccia_linea(filo, seme, L))
        if len(linea) > 2:
            plotter.add_mesh(pv.lines_from_points(linea), color="#1f4e9c",
                             line_width=3)
        plotter.add_mesh(pv.Sphere(radius=0.008 * L, center=seme), color="#1f4e9c")


# ---------------------------------------------------------------------------
# Funzioni da usare
# ---------------------------------------------------------------------------
def mostra_frecce(campo_biot_savart, filo, L, n_frecce=7):
    """Il filo e il campo magnetico come frecce (direzione di B, colore = |B|)."""
    filo = np.asarray(filo, dtype=float)
    plotter = nuova_finestra(filo, L)
    disegna_frecce(plotter, campo_biot_savart, filo, L, n=n_frecce)
    plotter.add_text("Campo magnetico: frecce (colore = modulo di B)", color="black",
                     font_size=14)
    plotter.show()


def mostra_linee(traccia_linea, filo, L, semi):
    """Il filo e le linee di campo, calcolate con la vostra traccia_linea.
    I pallini indicano i punti di partenza (semi) delle linee."""
    filo = np.asarray(filo, dtype=float)
    print("Calcolo le linee di campo...")
    plotter = nuova_finestra(filo, L)
    disegna_linee(plotter, traccia_linea, filo, L, semi)
    plotter.add_text("Linee di campo di B", color="black", font_size=14)
    plotter.show()
