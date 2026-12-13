# Paper 3: Scaling Laws of Ultra-Fast Alignment, NF4 Snap-Back Erasure, and the Overthinking Paradox in 7B–56.8B Local Open-Weight Security Patching

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25160201.svg)](https://doi.org/10.5281/zenodo.25160201) [![Concept DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25160200.svg)](https://doi.org/10.5281/zenodo.25160200)

Standalone large-scale local-model follow-up to **Paper 2** ([`paper2-qdrpo-realcve25`](https://github.com/hobby-programmer-5000/paper2-qdrpo-realcve25), Zenodo DOI [`10.5281/zenodo.25003081`](https://doi.org/10.5281/zenodo.25003081)) and **Paper 1** (Zenodo DOI [`10.5281/zenodo.24920975`](https://doi.org/10.5281/zenodo.24920975)).

**Zenodo Archival Release (`v1.0.0`):** Version DOI [`10.5281/zenodo.25160201`](https://doi.org/10.5281/zenodo.25160201) · Concept DOI (all versions) [`10.5281/zenodo.25160200`](https://doi.org/10.5281/zenodo.25160200)  

**Authors:** `hobby-programmer-5000` (Independent Researcher, First & Corresponding Author) & `Antigravity` (Google DeepMind AI Assistant, Transparent Human–AI Co-Author per CRediT)  
**Total Verified RunPod GPU Spend:** **\$12.24 USD** (strictly within \$15.15 prepaid budget via Zero-Idle Burst + dual hard-cap auto-termination)

---

## Headline Verified Findings (21 Conditions · >2,800 Deterministic Verifications)

1. **The Overthinking Paradox (`Exact McNemar p = 0.03125`):** Across all three Dec-2026 `56.8B` `Qwen4-35B-A3B-FP8` checkpoints (`Base`, `Cyber-Frost`, `Qwen4-Cyber`), disabling chain-of-thought (`reasoning_effort="off"`) lifted `RealCVE-25` Turn-1 accuracy by **exactly `+8.0 pp` (`+2/25`) on every model** (`8/75 → 14/75`, `+6/−0`, `0` regressions) while slashing cost by **~70%** (`\$0.30 → \$0.09`). Both `Qwen4` Base and `Cyber-Frost` reached a **20.0% (`5/25`)** local Turn-1 record.
2. **Synthetic-vs.-Real Double Dissociation Across Security Fine-Tunes:** Enterprise/community 7B–8B security models (`Cisco Foundation-Sec-8B`, `Trend Micro Primus-8B`, `WhiteRabbitNeo-7B`) scored **`0/25 (0.0%)`** on `RealCVE-25`. At 56.8B scale, `Qwen4-35B-A3B-Cyber-FP8` significantly boosted synthetic `exec80` over Base (`62.5% → 76.3%`, `p = 0.00739`; Turn-2 `EGR-2` local record **`81.3%`, `65/80`**) yet did not surpass Base on `RealCVE-25` under either `effort=high` (`8%` vs. `12%`) or `effort=off` (`16%` vs. `20%`).
3. **Monotonic Worsening of NF4 Snap-Back Erasure (`3B → 14B → 32B`):** Auditing `336` `Linear4bit` modules at 14B (`48L`) and `448` modules at 32B (`64L`) proves naive 4-bit merging worsens as scale increases: `QNSR` rises (`1.0733× → 1.0841× → 1.0935×`), modules with `QNSR > 1.0` climb (`97.22% → 97.62% → 98.66%`), cosine survival falls (`0.0554 → 0.0455`), and unchanged 4-bit nibbles reach **`99.625%`** (`99.98%` on `down/o/v_proj`).
4. **3.36-Minute (`\$0.15`) BF16 `ORPO_SAFE` & 0-Second `3B→32B` Proxy-Tuning:** Pure BF16 1-stage `ORPO + PiSSA + LoRA+ 2× + Liger` (`lr=1e-5, β=0.1`) aligned `Qwen2.5-Coder-14B` in **201.8 seconds (`\$0.147`, 53× faster than 3B consumer Q-DRPO)**, improving `exec80` (`55.0% → 58.8%`) and breaking `RealCVE-25` (`0/25 → 1/25`), while significantly beating aggressive `LoRA+ 16×` ORPO (`42.5%`, `p = 0.01916`) and 4-bit `Q-DRPO β=2.0` (`0/80` EOS collapse). Zero-training `3B→32B` Proxy-Tuning broke 32B's `0/25` CVE cliff (`1/25`) at `0.0 pp` `exec80` alignment tax (`49/80 → 49/80`).

---

## Camera-Ready Manuscripts, Figures & Archival Bundle

- **English Manuscript:** [`paper/manuscript_en.pdf`](paper/manuscript_en.pdf) ([Markdown source](paper/paper.md), [BibTeX](paper/references.bib))
- **Korean Executive Summary:** [`paper/executive_summary_ko.pdf`](paper/executive_summary_ko.pdf) ([Markdown source](paper/summary_ko.md))
- **300-DPI Publication Figures:** [`figures/`](figures/) (reproducible via `python src/analysis/generate_p3_figures.py`)
- **Verified Master Results:** [`results/paper3_master_report.json`](results/paper3_master_report.json), [`results/nf4_snapback_14b.json`](results/nf4_snapback_14b.json), [`results/nf4_snapback_32b.json`](results/nf4_snapback_32b.json), [`results/train_runs_ledger.json`](results/train_runs_ledger.json)
- **Zenodo Release Bundle:** [`zenodo_release/`](zenodo_release/) (`SHA256SUMS_ZENODO.txt` + `ZENODO_METADATA_PLAIN.txt`)

## Quick Reproduction

```bash
# 1. Run offline unit & invariant test suite (0 GPU seconds, 7/7 passing)
python -m unittest discover -s tests -v

# 2. Regenerate all 4 publication-grade 300-DPI figures
python src/analysis/generate_p3_figures.py

# 3. Render & PII-audit camera-ready English + Korean PDFs
python paper/render_pdf.py
```

## Citation

```bibtex
@misc{hobbyprogrammer5000_2026_paper3,
  author       = {hobby-programmer-5000 and Antigravity},
  title        = {Scaling Laws of Ultra-Fast Alignment, NF4 Snap-Back Erasure, and the Overthinking Paradox in 7B--56.8B Local Open-Weight Security Patching},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.25160201},
  url          = {https://doi.org/10.5281/zenodo.25160201}
}
```
