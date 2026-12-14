# Superconducting Qubit Characterization

[![View the project page](https://img.shields.io/badge/View-project_page-7c3aed?style=for-the-badge)](https://github.com/LaviOptimusGreenberg/IOCC_Project.git)
[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![IQCC](https://img.shields.io/badge/IQCC-Cloud_Client-4f46e5)](https://www.iqcc.quantum-machines.co/)

A characterization study of superconducting qubit **qC1** using the IQCC cloud platform and QUA pulse programming. The project measures spectroscopy, coherent control, readout separation, gate fidelity, and qubit decoherence.

## Key results

| Measurement | Result |
|---|---:|
| Resonator intermediate frequency | -227.587 MHz |
| Qubit intermediate frequency | 171.566 MHz |
| π-pulse duration | 76 ns |
| π-pulse amplitude factor | 1.0111 |
| Average gate fidelity | 99.835% ± 0.010% |
| Energy relaxation time, T1 | 24.51 ± 0.30 μs |
| Ramsey dephasing time, T2* | 13.91 ± 0.36 μs |
| Spin-echo coherence time, T2 | 28.62 ± 1.33 μs |

## Characterization workflow

1. **Resonator spectroscopy** locates the readout resonator.
2. **Qubit spectroscopy** identifies the qubit transition frequency.
3. **Rabi and power-Rabi experiments** calibrate π-pulse duration and amplitude.
4. **State discrimination** trains an LDA classifier on I/Q readout data.
5. **Error amplification** estimates single-qubit gate fidelity.
6. **T1, Ramsey, and spin-echo measurements** characterize relaxation and dephasing.

## Project page

The interactive, static project page is available at:

**https://github.com/LaviOptimusGreenberg/IQCC_Project.git**

It includes the complete calibration summary and measurement gallery.

## Repository contents

- `AndInTheDarknessBindThem.py` — main characterization workflow.
- `fix_for_fid.py` — power-Rabi and π-pulse fidelity analysis.
- `experimental_results/` — generated measurement plots.
- `section2_code_template_new.ipynb` — section 2 notebook.
- `section3_code_template.ipynb` — section 3 notebook.
- `Quantum_Computing_with_Superconductors (1).pdf` — project report.
- `index.html` and `styles.css` — GitHub Pages project page.

## Getting started

### Prerequisites

- Python 3.12 or newer
- Access to an IQCC/QUA-capable quantum backend
- An IQCC API token
- Hardware configuration matching `qC1`

### Install

```bash
uv sync
```

The dependencies are declared in `pyproject.toml`.

### Run

Before running the scripts, provide the required API token and the corresponding hardware `config` module:

```bash
uv run python AndInTheDarknessBindThem.py
```

Generated plots are saved in `experimental_results/`.

## Notes

- IQCC cloud execution requires authorization and an active quantum-computer configuration.
- Keep API tokens out of source control.
- Values listed above are the reported results for this run and may vary with calibration and hardware conditions.
