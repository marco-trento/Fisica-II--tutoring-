"""Dipolo elettrico oscillante lungo l'asse z - Esercizio in aula.

Salvate questo file accanto a visualizzazione.py ed eseguitelo con Python.
All'inizio vedrete il campo di un dipolo statico. Completate i tre TODO
in ordine e rieseguite il programma dopo ogni passaggio.
Usate la barra spaziatrice per mettere in pausa o riprendere l'animazione.
"""

import numpy as np

from visualizzazione import anima_dipolo


# Parametri del dipolo (unità SI)
c = 3.0e8                 # velocità della luce [m/s]
frequenza = 1.0e8         # frequenza di oscillazione [Hz]
p0 = 1.0e-9               # momento di dipolo massimo [C m]
T = 1 / frequenza         # periodo [s]
omega = 2 * np.pi / T     # pulsazione [rad/s]
lunghezza_onda = c * T    # distanza percorsa in un periodo [m]


def momento(t):
    """Restituisce la componente lungo z del momento di dipolo [C m]."""
    # TODO 1 - Fate oscillare la freccia blu.
    # Prima di t = 0 il momento vale p0. Da t = 0 segue un coseno
    # di ampiezza p0 e pulsazione omega.
    # Usate np.maximum(t, 0) per calcolare la fase anche se t è un array.
    # Sostituite il return provvisorio con il vostro calcolo.
    return np.full_like(t, p0, dtype=float)


def derivata_momento(t):
    """Restituisce la derivata temporale del momento di dipolo [C m/s]."""
    # TODO 2 - Derivate su carta la funzione del punto 1.
    # Prima dell'avvio la derivata è nulla. Per t > 0 usate np.sin
    # e ricordate di derivare anche l'argomento del coseno.
    # Sostituite il return provvisorio e controllate il segno a T/4.
    return np.zeros_like(t, dtype=float)


def funzione_di_flusso(x, z, t):
    """Restituisce il flusso normalizzato nei punti (x, z) al tempo t.

    A tempo fissato, le curve a flusso costante sono linee di campo.
    Le coordinate sono in metri e il tempo in secondi.
    """
    r = np.hypot(x, z)
    r = np.where(r == 0, np.nan, r)  # escludiamo la singolarità nell'origine
    sin2_theta = (x / r)**2          # theta è misurato rispetto all'asse z

    # TODO 3 - Fate propagare la variazione del campo.
    # a) Calcolate t_rit sottraendo a t il tempo impiegato dalla luce
    #    per percorrere la distanza r.
    # b) Valutate momento e derivata_momento in t_rit per ogni punto.
    # c) Sostituite la formula statica qui sotto con quella della lavagna.
    #    Moltiplicate sin²(theta) per la somma di p(t_rit)/r e p'(t_rit)/c.
    flusso = sin2_theta * p0 / r

    return flusso / (p0 * omega / c)  # normalizzazione già pronta


# Per verificare i primi due passaggi, togliete il simbolo # dalle tre righe.
# tempi = np.array([-T/4, 0, T/4, T/2])
# print(np.round(momento(tempi) / p0, 3))                     # [1, 1, 0, -1]
# print(np.round(derivata_momento(tempi) / (omega * p0), 3))  # [0, 0, -1, 0]

# Dopo il terzo passaggio, confrontate t = 0 e t = T.
# Il momento è di nuovo p0. Perché le linee rosse sono diverse?
anima_dipolo(funzione_di_flusso, momento, p0, T, lunghezza_onda)
