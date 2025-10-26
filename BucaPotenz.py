import numpy as np 
from scipy import integrate as q
from scipy.constants import hbar
import scipy.constants as const
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter, FFMpegWriter

# Parametri fisici e della simulazione 
m_e = const.m_e     # massa elettrone
a = 1.0  # Lunghezza della buca di potenziale (in metri)
N_x = 1000 # Numero di punti nella griglia spaziale
N_max = 50 # Numero di autofunzioni per la somma (aumentato per migliore approssimazione)

# Griglia nello spazio
x_vals = np.linspace(0, a, N_x)

# Funzioni 
def f (x) :  # Funzione iniziale ( Psi(x, t= 0))
    return np.sin(5.2*np.pi*x/a) 
    # Esempio: una gaussiana centrata con deviazione standard per mostrare l'evoluzione
    # return np.exp(-((x - a/2)**2) / (2 * (a/10)**2))

def Phi_n (x, n, a): # Autofunzioni della buca di potenziale infinita
    return np.sqrt(2/a)*np.sin(n*np.pi*x/a)

def E_n (n, a): # Autovalori dell'energia
    return np.pow(n, 2)* (np.pow(np.pi, 2)* np.pow(hbar, 2)) / (2 * m_e * np.pow(a, 2))


# Calcolo dei coefficienti c_n (sviluppo in serie di Fourier) 
# effettuando integrali numerici

# # Funzione integranda: Phi_n(x)* f(x) per calcolare c_n
def integrand_cn(x, n, a, func_initial):
    # Phi è reale => coniugato = Phi
    return Phi_n(x, n, a) * func_initial(x)

def calcola_c_n (estremo1, estremo2, n, a):
    result, error = q.quad(integrand_cn, 0, a, args=(n, a))
    return result, error

def calcola_c_n(n, a, func_initial):
    # Integrazione numerica da 0 ad 'a'
    result, error = q.quad(integrand_cn, 0, a, args=(n, a, func_initial))
    return result

# Calcolo tutti i coefficienti c_n una sola volta

c_n_list = np.array([calcola_c_n(n, a, f) for n in range(1, N_max + 1)])
#print("Coefficienti c_n calcolati.")

# Sezione di debug/verifica (opzionale)
# Ricostruzione della funzione iniziale con i coefficienti calcolati
f_stima = np.zeros(N_x)
for i in range(1, N_max + 1):
    f_stima += c_n_list[i-1] * Phi_n(x_vals, i, a)
plt.plot(x_vals, f(x_vals), label="f(x) originale")
plt.plot(x_vals, f_stima, label="f(x) ricostruita")
plt.legend()
plt.title("Ricostruzione funzione iniziale")
plt.show()


# --- ANIMAZIONE ---

# Setup della figura
fig, ax = plt.subplots(figsize=(10, 6))
line, = ax.plot([], [], lw=2, color='blue')
ax.set_xlim(0, a)
ax.set_ylim(0, 3) # Potrebbe essere necessario aggiustare questo limite
ax.set_xlabel("x [m]")
ax.set_ylabel("|ψ(x,t)|^2 [1/m]")
ax.set_title("Evoluzione temporale della densità di probabilità |ψ(x,t)|^2")
ax.grid(True)

time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, color='red', fontsize=12) # Per mostrare il tempo

# Funzione di inizializzazione per l'animazione
def init():
    line.set_data([], [])
    time_text.set_text('')
    return (line, time_text)

# Funzione di aggiornamento per ogni frame dell'animazione
def animate(t_idx):
    # t_idx è l'indice del frame, usalo per ottenere il tempo reale dall'array t_vals
    current_time = t_vals[t_idx]
    psi_t = np.zeros_like(x_vals, dtype=complex)

    for n in range(1, N_max + 1):
        energy_term = E_n(n, a) # Calcola E_n una volta per n
        # Somma di tutte le autofunzioni pesate e fatte evolvere nel tempo
        psi_t += c_n_list[n-1] * Phi_n(x_vals, n, a) * np.exp(-1j * energy_term * current_time / hbar)

    prob_density = np.abs(psi_t)**2
    line.set_data(x_vals, prob_density)
    time_text.set_text(f'Tempo: {current_time:.2e} s') # Formatta il tempo in notazione scientifica
    return (line, time_text)

# Intervallo temporale per l'animazione
# La scala temporale è cruciale. Con hbar e m_e reali, le energie sono piccole,
# quindi le variazioni sono molto lente. Ho scelto un intervallo molto piccolo
# per vedere il movimento. 
num_frames = 200
# Un esempio di intervallo di tempo
# Calcola un periodo tipico T = 2*pi*hbar / E_1 per avere un'idea.
E1 = E_n(1, a)
period_fundamental = 2 * np.pi * hbar / E1
# Andiamo per un piccolo frammento di quel periodo per vedere il movimento
t_vals = np.linspace(0, period_fundamental / 10, num_frames) # Esempio: 1/10 del periodo fondamentale

# Crea l'oggetto animazione
print(f"Creazione animazione con {num_frames} frames...")
ani = FuncAnimation(fig, animate, frames=len(t_vals), init_func=init, blit=True, interval=50) # blit=True per performance

# --- SALVATAGGIO DELL'ANIMAZIONE ---
print("Salvataggio animazione come GIF...")
try:
    writer_gif = PillowWriter(fps=30) # 30 frame al secondo
    ani.save("onda_quantistica.gif", writer=writer_gif)
    print("GIF salvata con successo come 'onda_quantistica.gif'")
except Exception as e:
    print(f"Errore durante il salvataggio della GIF: {e}")
    print("Assicurati che Pillow sia installato ('pip install Pillow').")

plt.show() # Mostra l'animazione se non viene salvata o per un'anteprima