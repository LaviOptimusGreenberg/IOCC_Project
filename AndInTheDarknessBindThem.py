import os
import numpy as np
from iqcc_cloud_client import IQCC_Cloud
import matplotlib.pyplot as plt
from importlib import reload
from qm.qua import *
from qualang_tools.loops import from_array
from config_arbel import config # Change According to the current configuration
from scipy.optimize import curve_fit
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from scipy.stats import chi2  



# --- פונקציית עזר לחישוב מדדי טיב התאמה ---
def compute_goodness_of_fit(x, y, model, popt, sigma):

    y_fit = model(x, *popt)
    residuals = y - y_fit
    
    n_data = len(y)
    n_param = len(popt)
    dof = n_data - n_param 
    
    #אם השגיאה ממש קטנה אז שלא נחלק באפס
    sigma = np.where(sigma == 0, 1e-15, sigma)
    
    chi_sq = np.sum((residuals / sigma) ** 2)
    reduced_chi_sq = chi_sq / dof
    p_value = 1.0 - chi2.cdf(chi_sq, dof)
    
    return reduced_chi_sq, p_value

# ----פונקציית  עזר להערכת שגיאות----
def calculate_amplitude_sigma(I, Q, I_var, Q_var, n_avg):
    """
    מחשבת את סטיית התקן של הממוצע עבור האמפליטודה על בסיס השונויות מ-QUA וחוק העברת שגיאות.
    """
    amp = np.sqrt(I**2 + Q**2)
    # סטיית התקן של הממוצע עבור הרכיבים הבודדים
    sigma_I_mean = np.sqrt(I_var / n_avg)
    sigma_Q_mean = np.sqrt(Q_var / n_avg)
    
    # העברת שגיאות לאמפליטודה: sigma_A = sqrt((I/A)^2 * sigma_I^2 + (Q/A)^2 * sigma_Q^2)
    # נמנע מחלוקה באפס באמפליטודה אפסית
    amp_safe = np.where(amp == 0, 1e-15, amp)
    sigma_amp = np.sqrt(((I / amp_safe) * sigma_I_mean)**2 + ((Q / amp_safe) * sigma_Q_mean)**2)
    return sigma_amp


# ---- שמירת התוצאות -----
try:
    base_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    base_dir = os.path.abspath(os.getcwd())

OUTPUT_DIR = os.path.join(base_dir, 'experimental_results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

experiment_results = {}

#section2 part1
#----סריקה רחבה -----

qubit = "qC1" 
xy_element  = f"{qubit}.xy"
res_element = f"{qubit}.resonator"
z_element   = f"{qubit}.z"


res_freq_sweep = np.arange(-350e6, 350e6, 1e6, dtype=int) # טווח התדרים שנסרוק
n_avg = 1000

with program() as res_spectroscopy:
    n = declare(int)
    I = declare(fixed)
    Q = declare(fixed)
    f = declare(int)
    I_st = declare_stream()
    Q_st = declare_stream()


    with for_(n,0,n<n_avg,n+1):
        with for_(*from_array(f, res_freq_sweep)):
            update_frequency(res_element, f)
            measure("readout", res_element, None, 
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            wait(2000, res_element)
            save(I, I_st)
            save(Q, Q_st)

    with stream_processing():
        I_st.buffer(len(res_freq_sweep)).average().save("I")
        Q_st.buffer(len(res_freq_sweep)).average().save("Q")

qc = IQCC_Cloud(
    quantum_computer_backend="arbel", api_token=token
)
run_data = qc.execute(res_spectroscopy, config, False)
results = run_data

I_data = np.array(results['result']['I'])
Q_data = np.array(results['result']['Q'])

# חישוב האמפליטודה: 
amplitude = np.sqrt(I_data**2 + Q_data**2)

#פלוטינג
plt.figure(figsize=(10, 6))
plt.plot(res_freq_sweep / 1e6, amplitude, 'o-')
plt.title("Resonator Spectroscopy (Wide)")
plt.xlabel("Frequency (MHz)")
plt.ylabel("Amplitude (a.u.)")
plt.grid(True)
plt.savefig(os.path.join(OUTPUT_DIR, '01_res_spectroscopy_wide.png'))
plt.close()

experiment_results["s2p1_res_wide"] = {"res_freq_sweep": res_freq_sweep, "amplitude": amplitude}


#section2 part2
#----- סריקה צרה עבור qC1 -------

res_if = -227587000  #מהקונפיגורציה
res_freq_sweep = np.arange(res_if -10e6, res_if + 10e6, 1e5, dtype=int) # טווח התדרים שנסרוק
n_avg = 1000

with program() as res_spectroscopy_nar:
    n = declare(int)
    I = declare(fixed)
    Q = declare(fixed)
    f = declare(int)
    I_st = declare_stream()
    Q_st = declare_stream()

    with for_( n, 0, n < n_avg, n+1):
        with for_(*from_array(f, res_freq_sweep)):
            update_frequency(res_element, f)
            measure("readout", res_element, None, 
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            wait(2000, res_element)
            save(I, I_st)
            save(Q, Q_st)

    with stream_processing():
        I_st.buffer(len(res_freq_sweep)).average().save("I")
        Q_st.buffer(len(res_freq_sweep)).average().save("Q")

qc = IQCC_Cloud(
    quantum_computer_backend="arbel", api_token=token
)
run_data = qc.execute(res_spectroscopy_nar, config, False)
results = run_data

I_data = np.array(results['result']['I'])
Q_data = np.array(results['result']['Q'])

# חישוב האמפליטודה:
amplitude = np.sqrt(I_data**2 + Q_data**2)

#מציאת הרזוננס
extremum_index = np.argmin(amplitude)
resonance_if_freq = res_freq_sweep[extremum_index]

print(f"Found Resonance IF: {resonance_if_freq / 1e6} MHz")

#פלוטינג
plt.figure(figsize=(10, 6))
plt.plot(res_freq_sweep / 1e6, amplitude, 'o-', label='Amplitude Data') 
plt.plot(resonance_if_freq / 1e6, amplitude[extremum_index], 'ro', markersize=10, label=f'Extremum: {resonance_if_freq / 1e6} MHz')
plt.title("Resonator Spectroscopy (Narrow for qC1)")
plt.xlabel("Frequency (MHz)")
plt.ylabel("Amplitude (a.u.)")
plt.legend() 
plt.grid(True)
plt.savefig(os.path.join(OUTPUT_DIR, '02_res_spectroscopy_narrow.png'))
plt.close()
  		
experiment_results["s2p2_res_narrow"] = {"res_freq_sweep": res_freq_sweep, "amplitude": amplitude, "resonance_if_freq": resonance_if_freq}


#section2 part3
#---- סריקה עבור תדר הקיוביט ------

res_if = resonance_if_freq
qubit_if = 181366035 #מהקונפיגורציה
n_avg = 1000


qubit_freq_sweep = np.arange(qubit_if - 20e6, qubit_if + 20e6, 1e5, dtype=int)

with program() as qubit_spectroscopy:
    update_frequency(res_element, res_if)
    n = declare(int)
    I = declare(fixed)
    Q = declare(fixed)
    f = declare(int)
    I_st = declare_stream()
    Q_st = declare_stream()

    with for_(n, 0, n < n_avg, n+1):
        with for_(*from_array(f, qubit_freq_sweep)):
            update_frequency(xy_element, f)
            play("saturation", xy_element) 
            align(xy_element, res_element)
            measure("readout", res_element, None, 
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            wait(5000, res_element)
            save(I, I_st)
            save(Q, Q_st)

    with stream_processing():
        I_st.buffer(len(qubit_freq_sweep)).average().save("I")
        Q_st.buffer(len(qubit_freq_sweep)).average().save("Q")

qc = IQCC_Cloud(
    quantum_computer_backend="arbel", api_token=token
)
run_data = qc.execute(qubit_spectroscopy, config, False)
results = run_data

I_data = np.array(results['result']['I'])
Q_data = np.array(results['result']['Q'])

# חישוב האמפליטודה: 
amplitude = np.sqrt(I_data**2 + Q_data**2)
#מציאת התדר
extremum_index = np.argmax(amplitude)
resonance_qubit_freq = qubit_freq_sweep[extremum_index]

print(f"Found Resonance Qubit: {resonance_qubit_freq / 1e6} MHz")

#פלוטינג
plt.figure(figsize=(10, 6))
plt.plot(qubit_freq_sweep / 1e6, amplitude, 'o-', label='Measured Amplitude') 
plt.plot(resonance_qubit_freq / 1e6, amplitude[extremum_index], 'ro', markersize=10, label=f'Qubit Resonance: {resonance_qubit_freq / 1e6} MHz')
plt.title("Qubit Spectroscopy")
plt.xlabel("Frequency (MHz)")
plt.ylabel("Amplitude (a.u.)")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(OUTPUT_DIR, '03_qubit_spectroscopy.png'))
plt.close()

experiment_results["s2p3_qubit_spectroscopy"] = {"qubit_freq_sweep": qubit_freq_sweep, "amplitude": amplitude, "resonance_qubit_freq": resonance_qubit_freq}


#section3 part1
# ------ תדירות רביי ודעיכת רביי --------

durations_cc = np.arange(4, 750, 1, dtype=int) #המחשב מוגבל לכפולות שלמות של 4 ננו שניות
durations_ns = durations_cc * 4 
calibrated_qubit_freq = resonance_qubit_freq

with program() as rabi_prog:
    I = declare(fixed)
    Q = declare(fixed)
    t = declare(int)
    n = declare(int)
    I_st = declare_stream()
    Q_st = declare_stream()

    update_frequency(xy_element, calibrated_qubit_freq)

    with for_(n, 0, n < 1000, n + 1): 
        with for_(*from_array(t, durations_cc)): 
            play("x180_Square" * amp(1.0), xy_element, duration=t)
            align(xy_element, res_element)
            measure("readout", res_element, None,
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            wait(50000, xy_element, res_element) 
            save(I, I_st)
            save(Q, Q_st)

    with stream_processing():
        I_st.buffer(len(durations_ns)).save_all("I_raw")
        Q_st.buffer(len(durations_ns)).save_all("Q_raw")
        

qc = IQCC_Cloud(
    quantum_computer_backend="arbel", api_token=token
)
run_data = qc.execute(rabi_prog, config, False)

points_per_iteration = len(durations_ns)

I_raw = np.array(run_data['result']['I_raw']).reshape(-1, points_per_iteration)
Q_raw = np.array(run_data['result']['Q_raw']).reshape(-1, points_per_iteration)

actual_iterations = min(I_raw.shape[0], Q_raw.shape[0])

I_raw = I_raw[:actual_iterations, :]
Q_raw = Q_raw[:actual_iterations, :]

I_data = np.mean(I_raw, axis=0)
Q_data = np.mean(Q_raw, axis=0)
I_var = np.var(I_raw, axis=0)
Q_var = np.var(Q_raw, axis=0)

amplitude = np.sqrt(I_data**2 + Q_data**2)
sigma_amplitude = calculate_amplitude_sigma(I_data, Q_data, I_var, Q_var, actual_iterations)


# פיט לפונקציית האוסילטור הדועך של ראבי
def rabi_model(t, A, omega, phi, tau_rabi, offset):
    return A * np.sin(omega * t + phi) * np.exp(-t / tau_rabi) + offset

popt, pcov = curve_fit(rabi_model, durations_ns, amplitude, p0 = [np.ptp(amplitude)/2, 2*np.pi/100, 0, 500, np.mean(amplitude)], sigma=sigma_amplitude, absolute_sigma=True)
perr = np.sqrt(np.diag(pcov)) 


# מדדי טיב התאמה
rabi_red_chi, rabi_p = compute_goodness_of_fit(durations_ns, amplitude, rabi_model, popt, sigma_amplitude)
print(f"\n[Rabi Fit Metrics]  Reduced Chi-Square: {rabi_red_chi:.4f}, p-value: {rabi_p:.4f}")


#פלוטינג
plt.figure(figsize=(8, 5))
plt.errorbar(durations_ns, amplitude, yerr=sigma_amplitude, fmt='o', capsize=3, label='Data')
plt.plot(durations_ns, rabi_model(durations_ns, *popt), 'r-', label='Fit')
plt.title("Rabi Oscillations")
plt.xlabel("Pulse duration [ns]")
plt.ylabel("Amplitude [a.u.]")
plt.legend()
plt.xlim(0, 1000) # מציג רק את 1000 הננו-שניות הראשונות
plt.savefig(os.path.join(OUTPUT_DIR, '04_rabi_oscillations.png'))
plt.close()

# מציאת הפאי פולס
rabi_freq = popt[1] / (2 * np.pi)
rabi_freq_err = perr[1] / (2 * np.pi)
pi_pulse_duration_exact = 1.0 / (2 * rabi_freq)
# עיגול לכפולה הקרובה ביותר של 4
pi_pulse_duration = int(round(pi_pulse_duration_exact / 4.0)) * 4

print(f"Calibrated Pi Pulse Duration: {pi_pulse_duration} ns")
print(f"Calibrated Rabi Frequency: {rabi_freq:.5f} \u00B1 {rabi_freq_err:.5f} GHz")
print(f"Calibrated Rabi decay time: {popt[3]:.1f} \u00B1 {perr[3]:.1f} ns ")

experiment_results["s3p1_rabi"] = {"durations_ns": durations_ns, "amplitude": amplitude, "rabi_freq": rabi_freq, "pi_pulse_duration": pi_pulse_duration, "popt": popt, "perr": perr}


#section3 part1b
# ------ DRAG calibration -----

amps_sweep = np.arange(0.0, 2.0, 0.02)
n_shots = 1000

with program() as power_rabi_prog:
    n = declare(int)
    a = declare(fixed)
    I = declare(fixed)
    Q = declare(fixed)
    
    I_st = declare_stream()
    Q_st = declare_stream()

    update_frequency(xy_element, calibrated_qubit_freq)

    with for_(n, 0, n < n_shots, n + 1):
        with for_(*from_array(a, amps_sweep)):
            play("x180_DragCosine" * amp(a), xy_element)
            align(xy_element, res_element)
            measure("readout", res_element, None,
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            wait(50000, xy_element, res_element)
            save(I, I_st)
            save(Q, Q_st)

    with stream_processing():
        I_st.buffer(len(amps_sweep)).save_all("I_raw")
        Q_st.buffer(len(amps_sweep)).save_all("Q_raw")

qc = IQCC_Cloud(quantum_computer_backend="arbel", api_token=token)
run_data = qc.execute(power_rabi_prog, config, False)

I_raw = np.array(run_data['result']['I_raw'],dtype = float).reshape(n_shots, -1)
Q_raw = np.array(run_data['result']['Q_raw'], dtype = float).reshape(n_shots, -1)

I_data = np.mean(I_raw, axis=0)
Q_data = np.mean(Q_raw, axis=0)
I_var = np.var(I_raw, axis=0)
Q_var = np.var(Q_raw, axis=0)

I_centered = I_data - np.mean(I_data)
Q_centered = Q_data - np.mean(Q_data)

# מציאת הציר המרכזי בעזרת PCA
cov_matrix = np.cov(I_centered, Q_centered)
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
main_axis = np.real(eigenvectors[:, np.argmax(eigenvalues)])

# הטלה ליניארית (Linear Projection)
projected_amplitude = I_centered * main_axis[0] + Q_centered * main_axis[1]

# תיקון סימן (כך שב-a=0 נהיה בנקודת מינימום או מקסימום הגיונית)
if projected_amplitude[0] > np.mean(projected_amplitude):
    projected_amplitude = -projected_amplitude

amplitude = np.asarray(projected_amplitude, dtype=float)

# חישוב השגיאה של ההטלה (על בסיס השונויות)
sigma_amplitude = np.sqrt((main_axis[0]**2) * (I_var / n_shots) + (main_axis[1]**2) * (Q_var / n_shots))
sigma_amplitude = np.maximum(sigma_amplitude, 1e-6)

# מודל פקטור אמפליטודה (קוסינוס פשוט עם פאזה, כאשר ב-a=0 האוכלוסייה במינימום לכן phi קרוב ל-pi)
def power_rabi_model(a, A, omega, phi, offset):
    return A * np.cos(omega * a + phi) + offset

# חישוב תדר התחלתי גס בעזרת התמרת פורייה (FFT) למניעת התכנסות למינימום מקומי שגוי (אומגה קרוב לאפס)
fft_vals = np.abs(np.fft.rfft(amplitude - np.mean(amplitude)))
fft_freqs = np.fft.rfftfreq(len(amps_sweep), d=(amps_sweep[1] - amps_sweep[0]))
dominant_freq = fft_freqs[1 + np.argmax(fft_vals[1:])] if len(fft_vals) > 1 else 0.5
omega_guess = 2 * np.pi * dominant_freq
if omega_guess < 1.0 or omega_guess > 25.0:
    omega_guess = np.pi

p0_guess = [np.ptp(amplitude)/2, omega_guess, np.pi, np.mean(amplitude)]

popt, pcov = curve_fit(power_rabi_model, amps_sweep, amplitude, p0=p0_guess, sigma=sigma_amplitude, absolute_sigma=True, bounds=([0.0, 0.5, 0.0, -np.inf], [np.inf, 20.0, 2*np.pi, np.inf]))
perr = np.sqrt(np.diag(pcov)) 
A_fit, omega_fit, phi_fit, offset_fit = popt

# מדדי טיב התאמה
power_rabi_red_chi, power_rabi_p = compute_goodness_of_fit(amps_sweep, amplitude, power_rabi_model, popt, sigma_amplitude)
print(f"\n[Power Rabi Fit Metrics]  Reduced Chi-Square: {power_rabi_red_chi:.4f}, p-value: {power_rabi_p:.4f}")


# מציאת הפאי פולס ותדר ה-Power Rabi
power_rabi_freq = popt[1] / (2 * np.pi)
power_rabi_freq_err = perr[1] / (2 * np.pi)

# יצירת ציר אמפליטודות צפוף מאוד
dense_a = np.linspace(0.0, 2.0, 10000)
# חישוב הערכים על פי מודל ה-Fit שיצרנו
fitted_curve = power_rabi_model(dense_a, *popt)
# מציאת האמפליטודה המדויקת שנותנת את שיא האוכלוסייה (פולס Pi)
pi_amp_factor = dense_a[np.argmax(fitted_curve)]

print(f"\nCalibrated Optimal Pi Pulse Amplitude Factor: {pi_amp_factor:.4f}")
print(f"Calibrated Power Rabi Frequency: {power_rabi_freq:.5f} \u00B1 {power_rabi_freq_err:.5f} (cycles/a.u.)")



plt.figure(figsize=(8, 5))
plt.errorbar(amps_sweep, amplitude, yerr=sigma_amplitude, fmt='o', capsize=3, label='Data (PCA Projected)')
plt.plot(amps_sweep, power_rabi_model(amps_sweep, *popt), 'r-', label='Fit')
plt.axvline(x=pi_amp_factor, color='k', linestyle='--', label=f'Pi Pulse Factor: {pi_amp_factor:.3f}')
plt.title("Amplitude (Power) Rabi")
plt.xlabel("Amplitude Scaling Factor")
plt.ylabel("Projected IQ Amplitude [a.u.]")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(OUTPUT_DIR, '04b_power_rabi_amplitude.png'))
plt.close()

experiment_results["s3p1b_power_rabi"] = {"amps_sweep": amps_sweep, "amplitude": amplitude, "pi_amp_factor": pi_amp_factor, "power_rabi_freq": power_rabi_freq, "power_rabi_freq_err": power_rabi_freq_err, "red_chi": power_rabi_red_chi, "p_value": power_rabi_p, "popt": popt, "perr": perr}


#section3 part2
# ---- בניית המודל החישובי לזיהוי מצבים -----

pi_pulse_cc = pi_pulse_duration // 4 
n_shots = 2000 


with program() as state_disc_prog:
    I = declare(fixed)
    Q = declare(fixed)
    n = declare(int)
    
    I_0_st = declare_stream()
    Q_0_st = declare_stream()
    I_1_st = declare_stream()
    Q_1_st = declare_stream()

    update_frequency(xy_element, calibrated_qubit_freq)

    with for_(n, 0, n < n_shots, n + 1):
        measure("readout", res_element, None,
                dual_demod.full("iw1", "iw2", I),
                dual_demod.full("iw3", "iw1", Q))
        wait(25000, xy_element, res_element) 
        save(I, I_0_st)
        save(Q, Q_0_st)

    with for_(n, 0, n < n_shots, n + 1):
        play("x180_DragCosine" * amp(pi_amp_factor), xy_element)
        align(xy_element, res_element)
        measure("readout", res_element, None,
                dual_demod.full("iw1", "iw2", I),
                dual_demod.full("iw3", "iw1", Q))
        wait(25000, xy_element, res_element) 
        save(I, I_1_st)
        save(Q, Q_1_st)

    with stream_processing():
        I_0_st.save_all("I_0")
        Q_0_st.save_all("Q_0")
        I_1_st.save_all("I_1")
        Q_1_st.save_all("Q_1")


qc = IQCC_Cloud(quantum_computer_backend="arbel", api_token=token)
run_data = qc.execute(state_disc_prog, config, False)
result = run_data

#חילוץ של מערכי המידע השונים
I0 = np.array(result['result']['I_0'])
Q0 = np.array(result['result']['Q_0'])
I1 = np.array(result['result']['I_1'])
Q1 = np.array(result['result']['Q_1'])

#סידור המידע
X_0 = np.column_stack((I0, Q0))
X_1 = np.column_stack((I1, Q1))
X = np.vstack((X_0, X_1))

y = np.array([0] * n_shots + [1] * n_shots)

# בניית מודל LDA
lda = LinearDiscriminantAnalysis()
lda.fit(X, y)

# חילוץ של המקדמים של קו ההפרדה
w = lda.coef_[0]
b = lda.intercept_[0]

I_space = np.linspace(min(X[:, 0]), max(X[:, 0]), 100)
Q_boundary = (-w[0] * I_space - b) / w[1]

# פלוטינג
plt.figure(figsize=(8, 6))
plt.scatter(I0, Q0, color='blue', alpha=0.2, s=4, label='State $|0\\rangle$')
plt.scatter(I1, Q1, color='red', alpha=0.2, s=4, label='State $|1\\rangle$')
plt.plot(I_space, Q_boundary, color='black', linestyle='--', linewidth=2, label='Linear Separation Line')
plt.xlabel('I [a.u.]')
plt.ylabel('Q [a.u.]')
plt.title('Part 2: State Discrimination (IQ Blobs)')
plt.legend()
plt.grid(True)
plt.xlim([-0.00035,0.0002]) #הגבלה של התמונה כך שנוכל לראות בבירור את העננים
plt.ylim([-0.0001,0.0004])
plt.savefig(os.path.join(OUTPUT_DIR, '05_state_discrimination.png'))
plt.close()

print(f"Separation Line Equation: Q = ({ -w[0]/w[1] :.4f}) * I + ({ -b/w[1] :.4f})")

experiment_results["s3p2_state_disc"] = {"lda_w": w, "lda_b": b, "I0": I0, "Q0": Q0, "I1": I1, "Q1": Q1}


#section3 part3
# ---- מבחן הפידליטי ----


# רק מספר אי זוגי של פולסים כך שתמיד נהיה אמורים להיות ב1
n_pulses_array = np.arange(1, 101, 2, dtype=int)
n_shots = 1000

with program() as pi_fidelity_prog:
    I = declare(fixed)
    Q = declare(fixed)
    n = declare(int)     
    i = declare(int)    
    p = declare(int)      

    I_st = declare_stream()
    Q_st = declare_stream()

   
    update_frequency(xy_element, calibrated_qubit_freq)

    with for_(*from_array(i, n_pulses_array)):
        with for_(n, 0, n < n_shots, n + 1):
            
            
            with for_(p, 0, p < i, p + 1):
                play("x180_Square" * amp(1.0), xy_element, duration=pi_pulse_cc)
            
            align(xy_element, res_element)
            measure("readout", res_element, None,
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            wait(50000, xy_element, res_element) 
            save(I, I_st)
            save(Q, Q_st)

    with stream_processing():
        
        I_st.buffer(n_shots).buffer(len(n_pulses_array)).save("I")
        Q_st.buffer(n_shots).buffer(len(n_pulses_array)).save("Q")


qc = IQCC_Cloud(quantum_computer_backend="arbel", api_token=token)
run_data = qc.execute(pi_fidelity_prog, config, False)
result = run_data


I_res = np.array(result['result']['I'])
Q_res = np.array(result['result']['Q'])

# שימוש במודל לסיווג המדידות
I_flat = I_res.flatten()
Q_flat = Q_res.flatten()
X_new = np.column_stack((I_flat, Q_flat))

predictions = lda.predict(X_new)

predictions = predictions.reshape(len(n_pulses_array), n_shots)

# חישוב של ההסתברות לפי האחוז מהמדידות הרלוונטיות
prob_1 = np.mean(predictions == 1, axis=1)
sigma_prob1 = np.sqrt(np.maximum(prob_1 * (1 - prob_1), 1e-6) / n_shots)

# התאמה לנוסחה של הפידיליטי

def error_amp_model(N, A, p):
    return A * (p ** N) + 0.5

# ניחוש התחלתי: A=0.5 
popt, pcov = curve_fit(error_amp_model, n_pulses_array, prob_1, p0=[0.5, 0.99], sigma=sigma_prob1, absolute_sigma=True)
perr = np.sqrt(np.diag(pcov))

A_fit, p_fit = popt

# מדדי טיב התאמה
fid_red_chi, fid_p = compute_goodness_of_fit(n_pulses_array, prob_1, error_amp_model, popt, sigma_prob1)
print(f"[Fidelity Fit Metrics] Reduced Chi-Square: {fid_red_chi:.4f}, p-value: {fid_p:.4f}")

# הפידליטי של שער בודד נגזר מפרמטר הדעיכה p
gate_fidelity = (1 + p_fit) / 2
gate_fidelity_err = perr[1] / 2


# פלוטינג
plt.figure(figsize=(8, 5))
plt.errorbar(n_pulses_array, prob_1, yerr=sigma_prob1, fmt='o', capsize=3, label='Measured Probability')
plt.plot(n_pulses_array, error_amp_model(n_pulses_array, *popt), 'r-', label='Fit')
plt.title("Error Amplification: $\\pi$ Pulse Fidelity")
plt.xlabel("Number of $\\pi$ pulses (N)")
plt.ylabel("Probability of state $|1\\rangle$")
plt.legend()
plt.grid()
plt.savefig(os.path.join(OUTPUT_DIR, '06_pi_pulse_fidelity.png'))
plt.close()

print(f"Extracted Average Gate Fidelity: {gate_fidelity * 100:.3f}% \u00B1 {gate_fidelity_err * 100:.3f}%")


experiment_results["s3p3_fidelity"] = {"n_pulses_array": n_pulses_array, "prob_1": prob_1, "gate_fidelity": gate_fidelity, "popt": popt, "perr": perr}



#section3 part3b
# ------ מבחן פידליטי לפאי פולס המתוקן -------

n_pulses_array = np.arange(1, 101, 2, dtype=int)
n_shots = 1000

with program() as power_rabi_fidelity_prog:
    I = declare(fixed)
    Q = declare(fixed)
    n = declare(int)      
    i = declare(int)      
    p = declare(int)     

    I_st = declare_stream()
    Q_st = declare_stream()

    update_frequency(xy_element, calibrated_qubit_freq)

    with for_(*from_array(i, n_pulses_array)):
        with for_(n, 0, n < n_shots, n + 1):
            
            
            with for_(p, 0, p < i, p + 1):
                play("x180_DragCosine" * amp(pi_amp_factor), xy_element)
            
            align(xy_element, res_element)
            measure("readout", res_element, None,
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            wait(50000, xy_element, res_element)
            save(I, I_st)
            save(Q, Q_st)

    with stream_processing():
        I_st.buffer(n_shots).buffer(len(n_pulses_array)).save("I")
        Q_st.buffer(n_shots).buffer(len(n_pulses_array)).save("Q")


qc = IQCC_Cloud(quantum_computer_backend="arbel", api_token=token)
run_data = qc.execute(power_rabi_fidelity_prog, config, False)
result = run_data

I_res = np.array(result['result']['I'])
Q_res = np.array(result['result']['Q'])

I_flat = I_res.flatten()
Q_flat = Q_res.flatten()
X_new = np.column_stack((I_flat, Q_flat))

predictions = lda.predict(X_new)
predictions = predictions.reshape(len(n_pulses_array), n_shots)

prob_1 = np.mean(predictions == 1, axis=1)
sigma_prob1 = np.sqrt(np.maximum(prob_1 * (1 - prob_1), 1e-6) / n_shots)

popt, pcov = curve_fit(error_amp_model, n_pulses_array, prob_1, p0=[0.5, 0.99], sigma=sigma_prob1, absolute_sigma=True)
perr = np.sqrt(np.diag(pcov))

A_fit, p_fit = popt

fid_red_chi, fid_p = compute_goodness_of_fit(n_pulses_array, prob_1, error_amp_model, popt, sigma_prob1)
print(f"[Power Rabi Fidelity Fit Metrics] Reduced Chi-Square: {fid_red_chi:.4f}, p-value: {fid_p:.4f}")

gate_fidelity = (1 + p_fit) / 2
gate_fidelity_err = perr[1] / 2


plt.figure(figsize=(8, 5))
plt.errorbar(n_pulses_array, prob_1, yerr=sigma_prob1, fmt='o', capsize=3, label='Measured Probability')
plt.plot(n_pulses_array, error_amp_model(n_pulses_array, *popt), 'r-', label='Fit')
plt.title("Error Amplification: $\\pi$ Pulse Fidelity (Power Rabi)")
plt.xlabel("Number of $\\pi$ pulses (N)")
plt.ylabel("Probability of state $|1\\rangle$")
plt.legend()
plt.grid()
plt.savefig(os.path.join(OUTPUT_DIR, '06b_power_rabi_pi_fidelity.png'))
plt.close()

print(f"Extracted Average Gate Fidelity (Power Rabi): {gate_fidelity * 100:.3f}% \u00B1 {gate_fidelity_err * 100:.3f}%")


experiment_results["s3p3b_power_rabi_fidelity"] = {"n_pulses_array": n_pulses_array, "prob_1": prob_1, "gate_fidelity": gate_fidelity, "popt": popt, "perr": perr}




#section4 part1
# ------- זמן רילקסציה T1 --------


wait_times_cc = np.arange(4, 25000, 100, dtype=int) 
wait_times_ns = wait_times_cc * 4 
n_shots = 1000 # מספר הממוצעים לכל נקודת זמן

with program() as t1_prog:
    I = declare(fixed)
    Q = declare(fixed)
    n = declare(int)
    t = declare(int)
    
    I_st = declare_stream()
    Q_st = declare_stream()

   
    update_frequency(xy_element, calibrated_qubit_freq)

    with for_(n, 0, n < n_shots, n + 1): 
        with for_(*from_array(t, wait_times_cc)): 
            
            # 1. פאי פולס
            play("x180_DragCosine" * amp(pi_amp_factor), xy_element)
            
            # 2. המתנה משתנה בזמן 
            wait(t, xy_element)
            
            # 3. מדידה
            align(xy_element, res_element)
            measure("readout", res_element, None,
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            
            # 4. המתנה ארוכה לוידוא איפוס לפני שממשיכים
            wait(50000, xy_element, res_element) 
            
            save(I, I_st)
            save(Q, Q_st)

    with stream_processing():
        I_st.buffer(len(wait_times_cc)).save_all("I_raw")
        Q_st.buffer(len(wait_times_cc)).save_all("Q_raw")



qc = IQCC_Cloud(quantum_computer_backend="arbel", api_token=token)
run_data = qc.execute(t1_prog, config, False)
result = run_data

num_points = len(wait_times_cc)

I_raw = np.array(result['result']['I_raw']).reshape(-1, num_points)
Q_raw = np.array(result['result']['Q_raw']).reshape(-1, num_points)

# לפעמים המחשב חתך אותי אחרי מספר קצר יותר של מדידות ולא כל האלף אז לחשב כמה מדדנו
actual_shots = min(I_raw.shape[0], Q_raw.shape[0])

# חיתוך המערכים כדי להבטיח התאמת מימדים מושלמת
I_raw = I_raw[:actual_shots, :]
Q_raw = Q_raw[:actual_shots, :]

I_flat = I_raw.flatten()
Q_flat = Q_raw.flatten()
X_new = np.column_stack((I_flat, Q_flat))

# שימוש במודל לסיווג הנקודות 
predictions = lda.predict(X_new)

predictions = predictions.reshape(actual_shots, num_points)

#  חישוב הסתברות
prob_1 = np.mean(predictions == 1, axis=0)
sigma_prob1 = np.sqrt(np.maximum(prob_1 * (1 - prob_1), 1e-6) / actual_shots)

# פיט למשוואת זמן הרלקסציה
def t1_decay_model(t, A, T1, offset):
    return A * np.exp(-t / T1) + offset

A_guess = prob_1[0] - prob_1[-1] 
offset_guess = prob_1[-1]        
p0_guess = [A_guess, 15000, offset_guess]

popt, pcov = curve_fit(t1_decay_model, wait_times_ns, prob_1, p0=p0_guess, sigma=sigma_prob1, absolute_sigma=True)
perr = np.sqrt(np.diag(pcov)) 

A_fit, t1_extracted, offset_fit = popt

t1_err = perr[1]


# מדדי טיב התאמה
t1_red_chi, t1_p = compute_goodness_of_fit(wait_times_ns, prob_1, t1_decay_model, popt, sigma_prob1)
print(f"[T1 Fit Metrics] Reduced Chi-Square: {t1_red_chi:.4f}, p-value: {t1_p:.4f}")

# פלוטינג
plt.figure(figsize=(8, 5))
plt.errorbar(wait_times_ns / 1000, prob_1, yerr=sigma_prob1, fmt='o', capsize=3, label='Measured Data')
plt.plot(wait_times_ns / 1000, t1_decay_model(wait_times_ns, *popt), 'r-', label='Exponential Fit')
plt.title("$T_1$ Relaxation Time Measurement")
plt.xlabel("Wait time [$\mu$s]")
plt.ylabel("Probability of $|1\\rangle$")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(OUTPUT_DIR, '07_t1_relaxation.png'))
plt.close()

print(f"Extracted T1 Relaxation Time: {t1_extracted / 1000 :.2f} \u00B1 {t1_err / 1000 :.2f} \u03BCs")


experiment_results["s4p1_t1"] = {"wait_times_ns": wait_times_ns, "amplitude": amplitude, "t1_extracted": t1_extracted, "popt": popt, "perr": perr}



#section4 part2
# ------ רמזי ------

wait_times_cc = np.arange(4, 5000, 50, dtype=int) 
wait_times_ns = wait_times_cc * 4 
n_shots = 1000
detuning_Hz = 4e6 # סטייה של 4MHz ליצירת אוסצילציות מלאכותיות

with program() as ramsey_prog:
    I = declare(fixed)
    Q = declare(fixed)
    n = declare(int)
    t = declare(int)
    
    I_st = declare_stream()
    Q_st = declare_stream()

    update_frequency(xy_element, calibrated_qubit_freq + detuning_Hz)

    with for_(n, 0, n < n_shots, n + 1):
        with for_(*from_array(t, wait_times_cc)):
            
            # 1. חצי פאי פולס
            play("x180_DragCosine" * amp(pi_amp_factor/2.0), xy_element)
            
            # 2. המתנה 
            wait(t, xy_element)
            
            # 3. חצי פאי פולס
            play("x180_DragCosine" * amp(pi_amp_factor/2.0), xy_element)
            
            # 4. מדידה
            align(xy_element, res_element)
            measure("readout", res_element, None,
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            
            wait(50000, xy_element, res_element) # המתנה בשביל איפוס מערכת
            
            save(I, I_st)
            save(Q, Q_st)

    with stream_processing():
        I_st.buffer(len(wait_times_cc)).save_all("I_raw")
        Q_st.buffer(len(wait_times_cc)).save_all("Q_raw")
    


qc = IQCC_Cloud(quantum_computer_backend="arbel", api_token=token)
run_data = qc.execute(ramsey_prog, config, False)
result = run_data

num_points = len(wait_times_cc)
I_raw = np.array(result['result']['I_raw']).reshape(-1, num_points)
Q_raw = np.array(result['result']['Q_raw']).reshape(-1, num_points)

actual_shots = min(I_raw.shape[0], Q_raw.shape[0])

# סידור המידע
I_raw = I_raw[:actual_shots, :]
Q_raw = Q_raw[:actual_shots, :]

I_flat = I_raw.flatten()
Q_flat = Q_raw.flatten()
X_new = np.column_stack((I_flat, Q_flat))

# שימוש במודל לסיווג
predictions = lda.predict(X_new)

predictions = predictions.reshape(actual_shots, num_points)

# חישוב הסתברות
prob_1 = np.mean(predictions == 1, axis=0)
sigma_prob1 = np.sqrt(np.maximum(prob_1 * (1 - prob_1), 1e-6) / actual_shots)


# פיט למשוואה של רמזי לפי מודל הפרינג׳ים
def ramsey_model(t, A, T2_star, f, phi, offset):
    return A * np.exp(-t / T2_star) * np.cos(2 * np.pi * f * t + phi) + offset

A_guess = np.ptp(prob_1) / 2.0  
offset_guess = np.mean(prob_1)  
f_guess = detuning_Hz / 1e9 
t2_star_guess = 5000 

p0_guess = [A_guess, t2_star_guess, f_guess, 0, offset_guess]

popt, pcov = curve_fit(ramsey_model, wait_times_ns, prob_1, p0=p0_guess, sigma=sigma_prob1, absolute_sigma=True)
perr = np.sqrt(np.diag(pcov))

A_fit, t2_star_extracted, f_fit, phi_fit, offset_fit = popt

t2_star_err = perr[1]
f_err = perr[2]


# מדדי טיב התאמה
ramsey_red_chi, ramsey_p = compute_goodness_of_fit(wait_times_ns, prob_1, ramsey_model, popt, sigma_prob1)
print(f"[Ramsey Fit Metrics] Reduced Chi-Square: {ramsey_red_chi:.4f}, p-value: {ramsey_p:.4f}")


# פלוטינג
plt.figure(figsize=(8, 5))
plt.errorbar(wait_times_ns / 1000, prob_1, yerr=sigma_prob1, fmt='o', capsize=3, markersize=4, label='Measured Data')
plt.plot(wait_times_ns / 1000, ramsey_model(wait_times_ns, *popt), 'r-', label='Ramsey Fit')
plt.title("Ramsey Spectroscopy ($T_2^*$)")
plt.xlabel("Wait time [$\mu$s]")
plt.ylabel("Probability of $|1\\rangle$")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(OUTPUT_DIR, '08_ramsey_t2_star.png'))
plt.close()

print(f"Extracted T2* Time: {t2_star_extracted / 1000 :.2f} \u00B1 {t2_star_err / 1000 :.2f} \u03BCs")
print(f"Fringe Frequency (Detuning Check): {f_fit * 1000 :.2f} \u00B1 {f_err * 1000 :.2f} MHz")


experiment_results["s4p2_ramsey"] = {"wait_times_ns": wait_times_ns, "amplitude": amplitude, "t2_star_extracted": t2_star_extracted, "f_fit": f_fit, "popt": popt, "perr": perr}


#section4 part3
# ---- אקו ספין -----

half_wait_times_cc = np.arange(4, 10000, 100, dtype=int) 

total_wait_times_ns = half_wait_times_cc * 2 * 4 

n_shots = 1000

with program() as spin_echo_prog:
    I = declare(fixed)
    Q = declare(fixed)
    n = declare(int)
    t_half = declare(int)
    
    I_st = declare_stream()
    Q_st = declare_stream()

    update_frequency(xy_element, calibrated_qubit_freq)

    with for_(n, 0, n < n_shots, n + 1):
        with for_(*from_array(t_half, half_wait_times_cc)):
            
            # 1. חצי פאי פולס
            play("x180_DragCosine" * amp(pi_amp_factor/2.0), xy_element)
            
            # 2. המתנה ראשונה (חצי מהזמן)
            wait(t_half, xy_element)
            
            # 3. פאי פולס
            play("x180_DragCosine" * amp(pi_amp_factor), xy_element)
            
            # 4. המתנה שנייה (החצי השני של הזמן)
            wait(t_half, xy_element)

            # 5. חצי פאי פולס
            play("x180_DragCosine" * amp(pi_amp_factor/2.0), xy_element)
            
            # 6. מדידה
            align(xy_element, res_element)
            measure("readout", res_element, None,
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            
            wait(50000, xy_element, res_element) #המתנה לאיפוס מערכת
            
            save(I, I_st)
            save(Q, Q_st)

    with stream_processing():
        I_st.buffer(len(half_wait_times_cc)).save_all("I_raw")
        Q_st.buffer(len(half_wait_times_cc)).save_all("Q_raw")


qc = IQCC_Cloud(quantum_computer_backend="arbel", api_token=token)
run_data = qc.execute(spin_echo_prog, config, False)
result = run_data

num_points = len(wait_times_cc)
I_raw = np.array(result['result']['I_raw']).reshape(-1, num_points)
Q_raw = np.array(result['result']['Q_raw']).reshape(-1, num_points)

actual_shots = min(I_raw.shape[0], Q_raw.shape[0])

# סידור המידע
I_raw = I_raw[:actual_shots, :]
Q_raw = Q_raw[:actual_shots, :]

I_flat = I_raw.flatten()
Q_flat = Q_raw.flatten()
X_new = np.column_stack((I_flat, Q_flat))

# שימוש במודל לסיווג הנקודות
predictions = lda.predict(X_new)

predictions = predictions.reshape(actual_shots, num_points)

# חישוב ההסתברות
prob_1 = np.mean(predictions == 1, axis=0)
sigma_prob1 = np.sqrt(np.maximum(prob_1 * (1 - prob_1), 1e-6) / actual_shots)


# פיט למודל של האקו ספין
def t2_echo_model(t, A, T2, offset):
    return A * np.exp(-t / T2) + offset

A_guess = prob_1[0] - prob_1[-1]
offset_guess = prob_1[-1]
t2_guess = 10000 

p0_guess = [A_guess, t2_guess, offset_guess]

popt, pcov = curve_fit(t2_echo_model, total_wait_times_ns, prob_1, p0=p0_guess, sigma=sigma_prob1, absolute_sigma=True)
perr = np.sqrt(np.diag(pcov)) 
A_fit, t2_extracted, offset_fit = popt
t2_err = perr[1]


# מדדי טיב התאמה
echo_red_chi, echo_p = compute_goodness_of_fit(total_wait_times_ns, prob_1, t2_echo_model, popt, sigma_prob1)
print(f"[Spin Echo Fit Metrics] Reduced Chi-Square: {echo_red_chi:.4f}, p-value: {echo_p:.4f}")



# פלוטינג
plt.figure(figsize=(8, 5))
plt.errorbar(total_wait_times_ns / 1000, prob_1, yerr=sigma_prob1, fmt='o', capsize=3, markersize=4, label='Measured Data')
plt.plot(total_wait_times_ns / 1000, t2_echo_model(total_wait_times_ns, *popt), 'r-', label='Echo Fit')
plt.title("Spin Echo ($T_2$)")
plt.xlabel("Total Wait time [$\mu$s]")
plt.ylabel("Probability of $|1\\rangle$")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(OUTPUT_DIR, '09_spin_echo_t2.png'))
plt.close()

print(f"Extracted T2 (Echo) Time: {t2_extracted / 1000 :.2f} \u00B1 {t2_err / 1000 :.2f} \u03BCs")

experiment_results["s4p3_spin_echo"] = {"total_wait_times_ns": total_wait_times_ns, "amplitude": amplitude, "t2_extracted": t2_extracted, "popt": popt, "perr": perr}
