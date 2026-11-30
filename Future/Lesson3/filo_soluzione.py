"""
Campo magnetico di un filo percorso da corrente  --  SOLUZIONE

La grafica è in visualizzazione.py.

  1. forme del filo             -> il filo è una lista di punti
  2. campo_biot_savart          -> il filo diviso in tanti pezzetti dl
  3. traccia_linea              -> le linee di campo (come una traiettoria)
  4. scelta del caso e visualizzazione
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
    """Filo lungo l'asse z, da -lunghezza/2 a +lunghezza/2, diviso in n pezzi."""
    z = np.linspace(-lunghezza / 2, lunghezza / 2, n + 1)
    return np.column_stack([np.zeros_like(z), np.zeros_like(z), z])


def spira_circolare(R, n):
    """Spira di raggio R nel piano z = 0, centrata nell'origine,
    percorsa in senso antiorario visto dall'alto (B al centro verso +z)."""
    phi = np.linspace(0, 2 * np.pi, n + 1)
    return np.column_stack([R * np.cos(phi), R * np.sin(phi), np.zeros_like(phi)])


def solenoide(R, lunghezza, n_spire, n):
    """Elica di raggio R lungo l'asse z, da -lunghezza/2 a +lunghezza/2."""
    phi = np.linspace(0, 2 * np.pi * n_spire, n + 1)
    z = np.linspace(-lunghezza / 2, lunghezza / 2, n + 1)
    return np.column_stack([R * np.cos(phi), R * np.sin(phi), z])


def forma_libera(R, n):
    """Nodo a trifoglio, di dimensione circa R."""
    t = np.linspace(0, 2 * np.pi, n + 1)
    x = np.sin(t) + 2 * np.sin(2 * t)
    y = np.cos(t) - 2 * np.cos(2 * t)
    z = -np.sin(3 * t)
    return R / 3 * np.column_stack([x, y, z])


# ---------------------------------------------------------------------------
# 2) Legge di Biot-Savart
#    dB = mu0 I / (4 pi) * dl x (r - r') / |r - r'|^3
# ---------------------------------------------------------------------------
def campo_biot_savart(r, filo): #versione ottimizzata in numpy
    """Somma dei contributi di tutti i pezzetti del filo.
    Il pezzetto j va da filo[j] a filo[j+1]: dl = filo[j+1] - filo[j],
    e lo pensiamo concentrato nel suo punto medio r'.
    Qui numpy fa i conti su tutti i pezzetti insieme: ogni riga degli array
    è un pezzetto."""
    dl = filo[1:] - filo[:-1]                    # tutti i dl
    r_primo = (filo[1:] + filo[:-1]) / 2         # tutti i punti medi
    R = r - r_primo                              # tutti i vettori r - r'
    distanza = np.sqrt(np.sum(R**2, axis=1) + a**2)
    dB = mu0 * I / (4 * np.pi) * np.cross(dl, R) / distanza[:, None]**3
    return dB.sum(axis=0)

def campo_biot_savart(r, filo): # versione base lenta con ciclo for
    """Somma dei contributi di tutti i pezzetti del filo (ciclo for).
    Il pezzetto j va da filo[j] a filo[j+1]: dl = filo[j+1] - filo[j],
    e lo pensiamo concentrato nel suo punto medio r'."""
    B = np.zeros(3)
    for j in range(len(filo) - 1):
        dl = filo[j + 1] - filo[j]
        r_primo = (filo[j + 1] + filo[j]) / 2
        R = r - r_primo
        distanza = np.sqrt(R @ R + a**2)
        B += mu0 * I / (4 * np.pi) * np.cross(dl, R) / distanza**3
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
    come array con una riga [x, y, z] per ogni punto."""
    def direzione(s, r):
        B = campo_biot_savart(r, filo)
        return B / np.linalg.norm(B)

    s_max = lunghezza * L                    # quanto lunga al massimo [m]
    valori_s = np.linspace(0, s_max, 2000)   # dove voglio i punti della linea
    sol = solve_ivp(direzione, [0, s_max], partenza, t_eval=valori_s,
                    max_step=0.02 * L, rtol=1e-8, atol=1e-10)
    x, y, z = sol.y[0], sol.y[1], sol.y[2]

    n = indice_fine(x, y, z, partenza, L) + 1
    return np.column_stack([x[:n], y[:n], z[:n]])


def indice_fine(x, y, z, partenza, L):
    """Indice del punto in cui fermare la linea:
    - quando esce dal cubo  -L < x, y, z < L
    - oppure quando, dopo essersi allontanata, torna nel punto di partenza
      (la linea si è chiusa).
    Se non succede nessuna delle due cose restituisce l'ultimo indice."""
    x0, y0, z0 = partenza
    allontanata = False
    for i in range(1, len(x)):
        if abs(x[i]) > L or abs(y[i]) > L or abs(z[i]) > L:
            return i
        distanza = np.sqrt((x[i] - x0)**2 + (y[i] - y0)**2 + (z[i] - z0)**2)
        if distanza > 0.02 * L:
            allontanata = True
        if allontanata and distanza < 0.01 * L:
            return i
    return len(x) - 1


# ---------------------------------------------------------------------------
# 4) Scelta del caso e visualizzazione
# ---------------------------------------------------------------------------
caso = "solenoide"     # "lungo", "dritto", "spira", "solenoide", "libera"

if caso == "lungo":
    filo = filo_dritto(10 * L, 1000)      # molto più lungo della regione disegnata
    # punti di partenza delle linee di campo: tre distanze dal filo, a tre altezze
    semi = []
    for z in [-0.5 * L, 0, 0.5 * L]:
        for d in [0.1 * L, 0.25 * L, 0.5 * L]:
            semi.append([d, 0, z])
    semi = np.array(semi)
elif caso == "dritto":
    filo = filo_dritto(1.0 * L, 200)
    # come per il filo lungo; l'ultima altezza è oltre la fine del filo (z = L/2)
    semi = []
    for z in [-0.3 * L, 0, 0.3 * L, 0.7 * L]:
        for d in [0.1 * L, 0.25 * L, 0.5 * L]:
            semi.append([d, 0, z])
    semi = np.array(semi)
elif caso == "spira":
    R_spira = 0.4 * L                     # raggio della spira
    filo = spira_circolare(R_spira, 200)
    # punti di partenza nel piano della spira, sull'asse x: dentro e fuori
    # dall'anello, da una parte e dall'altra (il filo passa per x = +-R_spira)
    semi = []
    for d in [0.3 * R_spira, 0.7 * R_spira, 0.9 * R_spira, 1.1 * R_spira, 1.4 * R_spira]:
        semi.append([d, 0, 0])
        semi.append([-d, 0, 0])
    semi = np.array(semi)
elif caso == "solenoide":
    R_sol = 0.3 * L                       # raggio del solenoide
    passo_spire = 1.4 * L / 8             # distanza tra una spira e la successiva
    filo = solenoide(R_sol, 1.4 * L, 8, 1600)
    # punti di partenza delle linee di campo
    # (il filo passa per (R_sol, 0, 0) e per (R_sol, 0, 2 * passo_spire))
    semi = []
    for x in np.linspace(-0.2 * L, 0.2 * L, 5):          # dentro il solenoide
        semi.append([x, 0, 0])
    for x in [-0.7 * L, -0.5 * L, 0.5 * L, 0.7 * L]:     # fuori dal solenoide
        semi.append([x, 0, 0])
    for z in [0, 2 * passo_spire]:                       # vicino al filo
        for d in [-0.06 * L, -0.03 * L, 0.03 * L, 0.06 * L]:
            semi.append([R_sol + d, 0, z])
    semi = np.array(semi)
elif caso == "libera":
    filo = forma_libera(0.6 * L, 600)
    # punti di partenza: il centro del nodo, e appena sopra e sotto
    # 6 punti del filo
    semi = [[0, 0, 0]]
    for j in range(0, 600, 100):
        for dz in [-0.05 * L, 0.05 * L]:
            semi.append(filo[j] + [0, 0, dz])
    semi = np.array(semi)


# due finestre in sequenza: la seconda si apre quando chiudete la prima
mostra_frecce(campo_biot_savart, filo, L)
mostra_linee(traccia_linea, filo, L, semi)
