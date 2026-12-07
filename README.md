# Silence with a Safety Net

**Statistically certified, explainable triage of false ventricular-tachycardia (VT) alarms in the ICU**

Abel Adonai Hernandez Sanchez · University of Texas at Austin · AI in Healthcare course project, November 2026
· [Report (PDF, 10 pages, ACM format)](docs/report.pdf)

ICU monitors raise so many false alarms that nurses learn to tune them out: 71.4% of the 5,037
VT alarms in the multi-site VTaC benchmark are false. A real VT can turn into cardiac arrest within minutes,
though, so a hospital cannot silence alarms on accuracy alone.

This project asks whether **a small model can quiet false VT alarms behind a promise that a safety committee can check.**
- **Model:** a 287k-parameter network, trained on a laptop. It reads the 10 seconds of ECG, arterial-pressure and pleth signal before each alarm.
- **Triage:** it sorts every alarm into three tiers:
  - **SOUND:** the alarm goes off as today;
  - **DEFER:** a silent note on the nurse-station screen;
  - **QUIET:** logged, not rung.
- **Guarantee:** the quiet threshold is certified with *Learn then Test*: with 95% confidence, at most α of the alarms it quiets are real VTs.

![Pipeline](results/figures/png/fig_workflow.png)

## Key results

All numbers come from the frozen pipeline output, [`results/summary.json`](results/summary.json). The VTaC test set has 482 alarms, 137 of them real VTs.

| Question | Result |
|---|---|
| How accurate is it? | AUC 0.938 ± 0.009, Challenge Score 79.6 ± 1.1 over 5 seeds. That is on par with the published FCN (80.08, AUC 0.949) and below SL-S4Wave (83.25, TMLR 2026) and the Sentry preprint (83.33). |
| Can a promise be certified? | A **5% promise certifies in 4 of 5 seeds**. It quiets 46.8% of false alarms, while quieting on average 1.0 of 137 real VTs per certified seed. 2% and 1% promises certify in no seed. |
| Does the promise hold on fresh data? | Over 200 patient-grouped re-splits, the realised risk exceeded α in 1 of 200 at α = 10% and in 1 of 131 certified splits at 5%, inside the 5% failure allowance. |
| Does it transfer to new hospitals? | On PhysioNet/CinC Challenge 2015 (frozen model, AUC 0.928) the 5% promise held **only as a point estimate**: 2.0% of quieted alarms were real VTs, but the 95% interval reaches 5.8%. 3 of 89 real VTs were quieted there, against 1 of 137 on VTaC. |
| Are the explanations trustworthy? | The Integrated-Gradients saliency passes a deletion test (p = 1.2 × 10⁻²⁹). But on the waveforms, the network does not weigh the pulse more when it quiets a false alarm (20.0% vs 20.4% of attribution), so that part of the hypothesis failed. |
| How much data does a promise need? | About 800–1,600 labelled calibration alarms for a 5% promise to certify 80% of the time (we had 495). A 2% promise needs more than 4,555. |
| Could a general vision-language model do this? | A local open model (Qwen3.6 35B-A3B, zero-shot, reading the rendered strip) scores 46.0 against 80.6 for our representative run. It misses 62 of 137 real VTs and takes about 7 s per alarm on the GPU, against 608 ms on the CPU for ours. |

![Out of every 100 VT alarms](results/figures/png/fig_per100_waffle.png)

The figure above shows what happens to every 100 VT alarms in the representative run (seed 0, α = 5%):
- 37 false alarms are quieted;
- 18 go to the silent screen;
- 44 still sound;
- 0.2 real VTs are quieted.

### Honest limits

- **Same promise, fewer quiets than Sentry.** At the same 5% promise, Sentry's published rates imply about 53 false alarms quieted per 100 (our calculation), against our 37.
  - What this project adds is a **checkable guarantee** from a laptop-sized model, an **external transfer test**, and **explanations a nurse can check**.
- **The promise covers only the QUIET tier.** It bounds the share of real VTs among the quieted alarms, not the share of real VTs missed. DEFER carries no guarantee.
- **The representative run was chosen after seeing results.** It is the upper median of the four certified seeds, and the report discloses this.
- **The calibration alarms were never trained on, but they did drive early stopping.**
- **This is a research prototype, not a medical device.** Bed numbers in the examples are illustrative labels for de-identified VTaC events.

## Repository layout

```
code/
  alarmtriage/        Python package: data loading, 10-s windows, 53 signal-quality features, models,
                      training, Challenge Score, Learn-then-Test certification, explanations, figures
  scripts/00–10       the pipeline, one step per script (download → windows → features → train →
                      certify → external test → explain → example cards → summary → vision model)
  tests/              unit tests (certification, per-100 counts, score, splits, SQI, windows)
  notebooks/demo.ipynb  executed demo: Bed 7 (false alarm → QUIET) and Bed 9 (real VT → SOUND)
results/
  summary.json        single source of truth for every reported number (frozen)
  numbers.tex         the same numbers as LaTeX macros
  figures/png/        all figures; metrics/ per-step metrics; examples/ example-card data
docs/report.pdf       the full report
```

Comments in the code that cite `plan/…` refer to the internal project plan, which is not part of this repository.

## Reproduce

```bash
cd code
uv sync                                    # Python 3.12, pinned dependencies (uv.lock)
uv run python scripts/00_download.py       # VTaC v1.1 + Challenge 2015 VT records from PhysioNet
bash run_all.sh                            # ~2–2.5 h on an Apple M3 Pro, almost all of it network training
uv run pytest                              # tests that need the downloaded data are skipped without it
```

**Notes on reruns:**
- The results in `results/` are frozen, and the pipeline refuses to overwrite them unless you force it.
- Retraining on Apple-silicon GPUs is not bit-exact, so a rerun can differ slightly from the frozen numbers.
- Details are in [`code/README.md`](code/README.md).

## Data

The data are **not** redistributed here; `00_download.py` fetches them from PhysioNet.
- [VTaC v1.1](https://physionet.org/content/vtac/1.1/): Lehman et al., NeurIPS Datasets and Benchmarks 2023, CC BY-SA 4.0.
- [PhysioNet/CinC Challenge 2015](https://physionet.org/content/challenge-2015/1.0.0/): Clifford et al., Computing in Cardiology 2015, ODC-By 1.0.

## How this was built

The project was developed with AI coding assistants (Claude Code) for implementation, independent review and drafting. Every reported number is read from the frozen pipeline output, not typed by hand.

## License

- **Code:** MIT (see [LICENSE](LICENSE)).
- **Figures, example cards and result files derived from VTaC:** CC BY-SA 4.0, as the dataset's license requires. Attribution: VTaC v1.1, PhysioNet.
- **Report:** © the author.
