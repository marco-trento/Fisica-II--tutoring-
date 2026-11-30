"""
Campo magnetico di un filo percorso da corrente

La grafica è già pronta in visualizzazione.py.
Voi scrivete la fisica: le parti segnate con  TODO.


  1. solenoide             -> la forma del filo
  2. campo_biot_savart     -> il campo magnetico: provate con mostra_frecce
  3. traccia_linea,        -> le linee di campo: si risolve con solve_ivp,
     indice_fine              come la traiettoria dell'elettrone;
                              provate con mostra_linee
  4. filo_dritto,          -> le altre forme del filo
     spira_circolare,
     forma_libera
"""
import numpy as np
from scipy.integrate import solve_ivp

from visualizzazione import mostra_frecce, mostra_linee

# ---------------------------------------------------------------------------
# Costanti fisiche (unità SI)
# ---------------------------------------------------------------------------
mu0 = 4 * np.pi * 1e-7    # T m / A


# ---------------------------------------------------------------------------
# PARAMETRI
# Questi parametri sono arbitrari, potete modificarli e giocarci
# ---------------------------------------------------------------------------
I = 10.0                  # corrente [A]
L = 0.10                  # la regione disegnata è il cubo -L < x, y, z < L  [m]
a = 0.001                 # "raggio" del filo [m]: evita di dividere per zero


# ---------------------------------------------------------------------------
# 1) Forme del filo: array di punti, uno per riga. La corrente va dal primo
#    punto all'ultimo. Per un circuito chiuso il primo e l'ultimo coincidono.
# ---------------------------------------------------------------------------
def filo_dritto(lunghezza, n):
    """Filo lungo l'asse z, da -lunghezza/2 a +lunghezza/2, diviso in n pezzi.
    Deve restituire n + 1 punti."""
    # TODO
    return np.zeros((n + 1, 3))


def spira_circolare(R, n):
    """Spira di raggio R nel piano z = 0, centrata nell'origine,
    percorsa in senso antiorario visto dall'alto (B al centro verso +z).
    Deve restituire n + 1 punti, con il primo uguale all'ultimo (spira chiusa).
    Suggerimento: phi = np.linspace(0, 2 * np.pi, n + 1)."""
    # TODO
    return np.zeros((n + 1, 3))


def solenoide(R, lunghezza, n_spire, n):
    """Elica di raggio R lungo l'asse z, da -lunghezza/2 a +lunghezza/2,
    divisa in n pezzi: deve restituire n + 1 punti, uno per riga.
    L'angolo phi fa n_spire giri e intanto z cresce:
        x = R cos(phi),   y = R sin(phi),   z da -lunghezza/2 a +lunghezza/2
    Suggerimento: np.linspace per phi e per z, poi
    np.column_stack([x, y, z]) mette insieme le tre colonne."""
    # TODO
    return np.zeros((n + 1, 3))


def forma_libera(R, n):
    """Una forma inventata da voi, di dimensione circa R, divisa in n pezzi.
    Se non avete idee, un nodo a trifoglio: con t da 0 a 2 pi
        x = sin(t) + 2 sin(2t),   y = cos(t) - 2 cos(2t),   z = -sin(3t)
    (moltiplicate per R/3 per avere la dimensione giusta)."""
    # TODO
    return np.zeros((n + 1, 3))


# ---------------------------------------------------------------------------
# 2) Legge di Biot-Savart
#    dB = mu0 I / (4 pi) * dl x (r - r') / |r - r'|^3
# ---------------------------------------------------------------------------
def campo_biot_savart(r, filo):
    """Somma dei contributi di tutti i pezzetti del filo.
    Il pezzetto j va da filo[j] a filo[j+1]: dl = filo[j+1] - filo[j],
    e lo pensiamo concentrato nel suo punto medio r'.
    Il prodotto vettoriale si fa con np.cross(u, v).
    Per non dividere per zero:  |r - r'| = sqrt( (r - r')·(r - r') + a**2 )
    Scegliete voi come farlo: con un ciclo for sui pezzetti, oppure con gli
    array di numpy su tutti i pezzetti insieme (molto più veloce: conta
    per le linee di campo, che chiedono il campo moltissime volte)."""
    B = np.zeros(3)
    # TODO
    return B


# ---------------------------------------------------------------------------
# 3) Linee di campo
#    Una linea di campo è una curva sempre tangente a B. Se s è la lunghezza
#    percorsa lungo la linea, la curva r(s) risolve
#        dr/ds = B(r) / |B(r)|
#    con condizione iniziale r(0) = partenza: è come una traiettoria, con s al
#    posto del tempo e la direzione di B al posto della velocità.
# ---------------------------------------------------------------------------
def traccia_linea(filo, partenza, L, lunghezza=10):
    """Restituisce i punti della linea di campo che parte da 'partenza',
    come array con una riga [x, y, z] per ogni punto.
    Come per l'elettrone nel condensatore:
      - scrivete la funzione direzione(s, r) da dare a solve_ivp
        (il campo nel punto r è campo_biot_savart(r, filo))
      - risolvete per s da 0 a lunghezza * L, chiedendo 2000 punti con t_eval
        (usate max_step=0.02 * L, rtol=1e-8, atol=1e-10)
      - tagliate la linea all'indice dato da indice_fine
    Suggerimento: np.column_stack([x, y, z]) mette insieme le tre colonne."""
    # TODO
    return np.array([partenza])


def indice_fine(x, y, z, partenza, L):
    """Indice del punto in cui fermare la linea:
    - quando esce dal cubo  -L < x, y, z < L
    - oppure quando, dopo essersi allontanata (più di 0.02 L), torna nel punto
      di partenza (a meno di 0.01 L): la linea si è chiusa.
    Se non succede nessuna delle due cose restituisce l'ultimo indice."""
    # TODO
    return len(x) - 1


# ---------------------------------------------------------------------------
# 4) Il solenoide e la visualizzazione
# ---------------------------------------------------------------------------
R_sol = 0.3 * L                       # raggio del solenoide
passo_spire = 1.4 * L / 8             # distanza tra una spira e la successiva
filo = solenoide(R_sol, 1.4 * L, 8, 1600)

# punti di partenza delle linee di campo
# (il filo passa per (R_sol, 0, 0) e per (R_sol, 0, 2 * passo_spire))
#semi = []
#for x in np.linspace(-0.2 * L, 0.2 * L, 5):          # dentro il solenoide
#    semi.append([x, 0, 0])
#for x in [-0.7 * L, -0.5 * L, 0.5 * L, 0.7 * L]:     # fuori dal solenoide
#    semi.append([x, 0, 0])
#for z in [0, 2 * passo_spire]:                       # vicino al filo
#    for d in [-0.06 * L, -0.03 * L, 0.03 * L, 0.06 * L]:
#        semi.append([R_sol + d, 0, z])
#semi = np.array(semi)

# due finestre in sequenza: la seconda si apre quando chiudete la prima
mostra_frecce(campo_biot_savart, filo, L)
# mostra_linee(traccia_linea, filo, L, semi)   # dopo aver scritto traccia_linea
