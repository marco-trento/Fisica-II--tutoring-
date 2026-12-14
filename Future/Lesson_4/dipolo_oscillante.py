"""Dipolo elettrico oscillante lungo l'asse z.

Eseguite questo file con Python. Dopo le sei istantanee, chiudete la
prima finestra per avviare l'animazione. La barra spaziatrice la mette in pausa.
Librerie richieste: NumPy e PyVista. Installazione: python -m pip install numpy pyvista
"""

import numpy as np

from visualizzazione import anima_dipolo


# 1. Parametri del dipolo (unità SI)
c = 3.0e8                 # velocità della luce [m/s]
frequenza = 1.0e8         # frequenza di oscillazione [Hz]
p0 = 1.0e-9               # momento di dipolo massimo [C m]
T = 1 / frequenza         # periodo [s]
omega = 2 * np.pi / T     # pulsazione [rad/s]
lunghezza_onda = c * T    # distanza percorsa in un periodo [m]


# 2. La sorgente è ferma fino a t = 0, poi comincia a oscillare.
def momento(t):
    """Momento di dipolo lungo z, in C m."""
    fase = omega * np.maximum(t, 0)
    return p0 * np.cos(fase)


def derivata_momento(t):
    """Derivata del momento rispetto al tempo, in C m/s."""
    fase = omega * np.maximum(t, 0)
    return -omega * p0 * np.sin(fase)


# 3. Il campo a distanza r risente della sorgente con un ritardo r/c.
def funzione_di_flusso(x, z, t):
    """Le curve su cui questa funzione è costante sono linee di campo elettrico.

    La funzione misura, a meno di un fattore costante, il flusso elettrico
    attraverso la calotta sferica tra l'asse +z e il punto (x, z).
    Per simmetria, seguendo una linea di campo questo flusso resta costante.
    """
    r = np.hypot(x, z)
    r = np.where(r == 0, np.nan, r)  # il campo del dipolo puntiforme è singolare qui
    t_rit = t - r / c
    sin2_theta = (x / r)**2          # theta è l'angolo rispetto all'asse z

    flusso = sin2_theta * (momento(t_rit) / r + derivata_momento(t_rit) / c)
    return flusso / (p0 * omega / c)  # scala comune a tutte le istantanee


anima_dipolo(funzione_di_flusso, momento, p0, T, lunghezza_onda)
