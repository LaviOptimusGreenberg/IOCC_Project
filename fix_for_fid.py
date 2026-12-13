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



qubit = "qC1" # qubit name in the config file - for example qC1, qC2 or qC3
xy_element  = f"{qubit}.xy"
res_element = f"{qubit}.resonator"
z_element   = f"{qubit}.z"


# הגדרת מערך האמפליטודות לסריקה (מפקטור 0.0 ועד 2.0, כלומר עד פי 2 מהמתח המקורי)
amps_sweep = np.arange(0.0, 2.0, 0.02)
n_shots = 1000

with program() as power_rabi_prog:
    n = declare(int)
    a = declare(fixed)
    I = declare(fixed)
    Q = declare(fixed)
    
    I_st = declare_stream()
    Q_st = declare_stream()

    with for_(n, 0, n < n_shots, n + 1):
        with for_(*from_array(a, amps_sweep)):
            # משחקים את הפולס המוגדר בקונפיגורציה, מוכפל בפקטור a
            play("x180_DragCosine" * amp(a), xy_element)
            
            align(xy_element, res_element)
            
            # מדידה
            measure("readout", res_element, None,
                    dual_demod.full("cos", "out1", "sin", "out2", I),
                    dual_demod.full("minus_sin", "out1", "cos", "out2", Q))
            
            # המתנה לרלקסציה (כמו בכיול הקודם)
            wait(50000, xy_element, res_element)
            
            save(I, I_st)
            save(Q, Q_st)

    with stream_processing():
        I_st.buffer(len(amps_sweep)).average().save("I")
        Q_st.buffer(len(amps_sweep)).average().save("Q")

# הרצה מול השרת
qc = IQCC_Cloud(quantum_computer_backend="arbel", api_token=token)
run_data = qc.execute(power_rabi_prog, config, False)

I_data = np.array(run_data['result']['I'])
Q_data = np.array(run_data['result']['Q'])



I_centered = I_data - np.mean(I_data)
Q_centered = Q_data - np.mean(Q_data)

# 2. מציאת הציר המרכזי בעזרת PCA
cov_matrix = np.cov(I_centered, Q_centered)
eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
main_axis = eigenvectors[:, np.argmax(eigenvalues)]

# 3. הטלה ליניארית (Linear Projection)
projected_amplitude = I_centered * main_axis[0] + Q_centered * main_axis[1]

# תיקון סימן (כך שב-a=0 נהיה בנקודת מינימום או מקסימום הגיונית)
if projected_amplitude[0] > np.mean(projected_amplitude):
    projected_amplitude = -projected_amplitude

amplitude = projected_amplitude


# מודל פשוט של קוסינוס (כי ב-a=0 אנחנו באוכלוסייה מינימלית/מקסימלית מלאה)
def power_rabi_model(a, A, omega, phi, offset):
    return A * np.cos(omega * a + phi) + offset

# ניחוש התחלתי
# התדר משוער לפי מספר המחזורים שרואים בגרף. נניח שפקטור 1 הוא בערך פולס פיי (חצי מחזור)
# אז האומגה היא בערך פאי.
p0_guess = [np.ptp(amplitude)/2, np.pi, 0, np.mean(amplitude)]

popt, _ = curve_fit(power_rabi_model, amps_sweep, amplitude, p0=p0_guess)
A_fit, omega_fit, phi_fit, offset_fit = popt

# פקטור פולס ה-Pi הוא בדיוק חצי מזמן המחזור (T = 2*pi / omega)
# נשתמש בערך המוחלט של אומגה כדי למנוע ערכים שליליים
pi_amp_factor = np.pi / np.abs(omega_fit)

print(f"Optimal Pi Pulse Amplitude Factor: {pi_amp_factor:.4f}")

# שרטוט התוצאה
plt.figure(figsize=(8, 5))
plt.plot(amps_sweep, amplitude, 'o', label='Data (PCA Projected)')
plt.plot(amps_sweep, power_rabi_model(amps_sweep, *popt), 'r-', label='Fit')
plt.axvline(x=pi_amp_factor, color='k', linestyle='--', label=f'Pi Pulse Factor: {pi_amp_factor:.3f}')
plt.title("Amplitude (Power) Rabi")
plt.xlabel("Amplitude Scaling Factor")
plt.ylabel("Projected IQ Amplitude")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(desktop_path, '10_power_rabi.png'))
plt.close()


#בדיקת מבחן פידליטי


# נסרוק מספר אי-זוגי של פולסים כדי שתמיד נצפה עקרונית למצב |1>
n_pulses_array = np.arange(1, 101, 2, dtype=int)
n_shots = 1000

with program() as pi_fidelity_prog:
    I = declare(fixed)
    Q = declare(fixed)
    n = declare(int)      # משתנה ללולאת המדידות (Shots)
    i = declare(int)      # משתנה ללולאת מספר הפולסים
    p = declare(int)      # משתנה ללולאה הפנימית שמנגנת את הפולס

    I_st = declare_stream()
    Q_st = declare_stream()

    # שימוש בתדר שכויל קודם לכן
    update_frequency(xy_element, calibrated_qubit_freq)

    with for_(*from_array(i, n_pulses_array)):
        with for_(n, 0, n < n_shots, n + 1):
            
            # ניגון הפולס i פעמים ברצף
            with for_(p, 0, p < i, p + 1):
                play("x180_DragCosine" * amp(pi_amp_factor), xy_element)
            
            align(xy_element, res_element)
            measure("readout", res_element, None,
                    dual_demod.full("iw1", "iw2", I),
                    dual_demod.full("iw3", "iw1", Q))
            wait(25000, xy_element) # המתנה לרלקסציה
            save(I, I_st)
            save(Q, Q_st)

    with stream_processing():
        # אנו שומרים מערך דו-ממדי: עבור כל מספר פולסים יש לנו n_shots מדידות
        I_st.buffer(n_shots).buffer(len(n_pulses_array)).save("I")
        Q_st.buffer(n_shots).buffer(len(n_pulses_array)).save("Q")

# --- הרצה מול השרת ---
qc = IQCC_Cloud(quantum_computer_backend="arbel", api_token=token)
run_data = qc.execute(pi_fidelity_prog, config, False)
result = run_data
# חילוץ הנתונים (מטריצות בגודל: מספר משתני הסריקה X מספר השוטים)
I_res = np.array(result['result']['I'])
Q_res = np.array(result['result']['Q'])

# --- סיווג הנתונים באמצעות מודל ה-LDA מחלק 2 ---
# השטחת המערכים כדי להזין אותם למודל ה-Machine Learning שאימנו קודם
I_flat = I_res.flatten()
Q_flat = Q_res.flatten()
X_new = np.column_stack((I_flat, Q_flat))

# סיווג כל מדידה בודדת ל-'0' או '1'
predictions = lda.predict(X_new)

# עיצוב מחדש של מערך התוצאות למבנה המקורי
predictions = predictions.reshape(len(n_pulses_array), n_shots)

# חישוב הסתברות האכלוס (האחוז של המדידות שסווגו כ-1) עבור כל N
prob_1 = np.mean(predictions == 1, axis=1)

# --- מציאת הפידליטי (Fidelity) באמצעות Fit ---
# פונקציית הדעיכה לפולסים שגיאת הדה-פולריזציה: P(N) = A * p^N + 0.5
def error_amp_model(N, A, p):
    return A * (p ** N) + 0.5

# ניחוש התחלתי: A=0.5 (כי מתחילים קרוב ל-1 ודועכים ל-0.5), p=0.99
popt, _ = curve_fit(error_amp_model, n_pulses_array, prob_1, p0=[0.5, 0.99])
A_fit, p_fit = popt

# הפידליטי של שער בודד נגזר מפרמטר הדעיכה p
gate_fidelity = (1 + p_fit) / 2

# פלוטינג
plt.figure(figsize=(8, 5))
plt.plot(n_pulses_array, prob_1, 'o', label='Measured Probability')
plt.plot(n_pulses_array, error_amp_model(n_pulses_array, *popt), 'r-', label='Fit')
plt.title("Error Amplification: $\\pi$ Pulse Fidelity")
plt.xlabel("Number of $\\pi$ pulses (N)")
plt.ylabel("Probability of state $|1\\rangle$")
plt.legend()
plt.grid()
plt.savefig(os.path.join(desktop_path, '11_NEW_pi_pulse_fidelity.png'))
plt.close()

print(f"Extracted Average Gate Fidelity: {gate_fidelity * 100:.3f}%")