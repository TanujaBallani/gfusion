<div align="center">

# 🧬 G-FUSION

### In-silico Pipeline for Cancer Genomics & CRISPR-based Therapeutic Targeting

Type any human gene — get its 3D structure, protein network, CRISPR guide RNAs, drug options and a downloadable report, all in one browser tab.

[![Live App](https://img.shields.io/badge/Live%20App-Open%20G--FUSION-00B4CC?style=for-the-badge&logo=streamlit&logoColor=white)](https://gfusion-ebj5sa8rxdet8fkmwjd5st.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3D%20Charts-3F4F75?style=flat-square&logo=plotly&logoColor=white)
![Status](https://img.shields.io/badge/Status-Deployed-success?style=flat-square)

**[🚀 Launch the app](https://gfusion-ebj5sa8rxdet8fkmwjd5st.streamlit.app)**

</div>

---

## 📖 Overview

Studying one cancer gene usually means visiting five or six separate websites: RCSB PDB for the structure, STRING for protein interactions, a CRISPR design tool, a drug database, COSMIC for mutations and so on.

**G-FUSION brings all of that into a single, searchable web app.** Enter a gene name and the pipeline automatically resolves its protein structure, pulls interaction and mutation data, designs CRISPR guide RNAs, finds approved drugs and checks them against Lipinski's Rule of Five, then compiles everything into a report you can download.

It was built as an M.Sc. Bioinformatics project and validated on five cancer driver genes (**TP53, KRAS, BRCA1, EGFR, BRAF**) plus the cardiac gene **MYH7**.

---

## ✨ Features

| Module | What it does | Data source |
|---|---|---|
| 🧬 **3D Structure** | Interactive 3D protein backbone from real PDB coordinates, four viewing styles, colour by chain / B-factor / residue index, mutation hotspots shown as red diamonds | RCSB PDB |
| 🕸 **Pathway Network** | 3D protein–protein interaction network (NetworkX), 2D Cytoscape view and a pan-cancer expression heatmap | STRING DB, TCGA-derived values |
| ✂ **CRISPR Engine** | PAM scanning and guide RNA ranking for 5 Cas systems with Doench 2016 efficiency scoring and editing-strategy modifiers (knockout, base editing, prime editing, CRISPRi/a) | Built-in algorithm |
| 🧪 **Ligand / Drug Discovery** | FDA-approved drug lookup by gene, Lipinski Rule of Five check, radar charts, drug comparison and a searchable drug library | Curated drug set, ChEMBL / OpenFDA |
| 🗺 **5D Visualization** | Manifold view that places the queried gene among others by oncoscore, druggability, mutation frequency, clinical trials and CRISPR score | Gene-level statistics |
| 🗄 **Databases** | Gene annotation, COSMIC mutation hotspots and pan-cancer expression in one panel | NCBI eUtils, COSMIC, TCGA |
| 📊 **Report** | One-click download of the complete analysis | All modules |

Structural dynamics (per-residue **RMSF** from crystallographic B-factors, **Radius of Gyration** from Cα coordinates and PDBe quality metrics) is part of the structure analysis.

---

## 🔬 How it works

```
Gene name ─► PDB ID resolver ─► Live API calls ─► 7 analysis tabs ─► Downloadable report
             (built-in list +    (RCSB, STRING,
              RCSB search)        PDBe, NCBI ...)
```

1. **Gene input** – any human gene symbol, for example `TP53`.
2. **PDB ID resolution** – a built-in dictionary of 40 well-known cancer genes, with an RCSB Search API fallback for everything else.
3. **Data retrieval** – REST calls to the biological databases, cached with `@st.cache_data` so repeat searches are fast.
4. **Analysis and visualisation** – results are rendered with Plotly and NetworkX.
5. **Report** – everything is compiled into files you can download.

### Key methods

- **PDB parsing** – Cα atoms read from fixed-width ATOM records (coordinates, B-factor).
- **RMSF** = √(3B / 8π²), where B is the crystallographic B-factor.
- **Radius of Gyration** = √(Σ|rᵢ − r_cm|² / N).
- **Doench-style guide score** = 0.50 + (GC% − 30) / 180, then adjusted by editing strategy.
- **Lipinski Rule of Five** – MW ≤ 500, LogP ≤ 5, H-bond donors ≤ 5, acceptors ≤ 10, rotatable bonds ≤ 10.

### Supported Cas systems

| System | PAM | Target |
|---|---|---|
| SpCas9 | NGG | DNA |
| SaCas9 | NNGRRT | DNA |
| Cas12a | TTTV | DNA |
| Cas13d | none | RNA |
| CasRx | none | RNA |

---

## 🗃 Data sources

RCSB PDB · STRING DB · PDBe (validation and secondary structure) · NCBI eUtils · COSMIC · ChEMBL / OpenFDA · TCGA-derived expression values

> COSMIC hotspots, TCGA expression values and the drug set are curated and bundled inside the app. They are meant for research and teaching, not clinical decisions.

---

## 🚀 Run it locally

```bash
git clone https://github.com/TanujaBallani/gfusion.git
cd gfusion
pip install -r requirements.txt
streamlit run app.py.py
```

Then open <http://localhost:8501>.

**Requirements:** Python 3.11 and an internet connection (the app calls public APIs).

*Optional:* paste an Anthropic API key in the app's text box to enable AI-generated gene annotation. It is not required for any other feature.

---

## 📁 Repository structure

```
gfusion/
├── app.py.py                  # Main Streamlit application
├── requirements.txt           # Python dependencies
├── .github/
│   ├── keep_alive.py          # Opens the app so it never goes to sleep
│   └── workflows/
│       └── keep_alive.yml     # Runs keep_alive.py every 6 hours
└── README.md
```

---

## 🛠 Tech stack

**Python 3.11** · **Streamlit** · **Plotly** · **NetworkX** · **Pandas** · **NumPy** · **Requests** · **Anthropic SDK** (optional) · hosted on **Streamlit Community Cloud**

---

## ⏱ Always-on note

Streamlit Community Cloud puts free apps to sleep after about 12 hours without visitors. A scheduled GitHub Action (`keep_alive.yml`) visits the app every 6 hours and wakes it if needed, so it should open straight away. If the repo has no commits for 60 days, GitHub pauses scheduled workflows, so re-enable it from the **Actions** tab if that happens.

---

## 🗺 Roadmap

- Real TCGA patient-level data for the 5D manifold (UMAP / t-SNE)
- Molecular dynamics trajectories for time-resolved flexibility
- Patient-specific guide design from VCF files
- Deep-learning off-target scoring for guide RNAs
- ClinicalTrials.gov and PubChem integration
- Multi-gene panel analysis for hereditary cancer syndromes

---

## 🎓 Academic context

M.Sc. Bioinformatics project (2024–2026), Department of Bioinformatics, Dr. D. Y. Patil Arts, Commerce & Science College, Pimpri, Pune, affiliated to Savitribai Phule Pune University.

**Project title:** *In-silico Pipeline for Integrating Cancer Genomics with CRISPR-based Therapeutic Targeting*

---

## 👩‍💻 Author

**Tanuja Nagraj Ballani**
[GitHub](https://github.com/TanujaBallani) · [LinkedIn](https://linkedin.com/in/tanuja-ballani-139382327) · tanujaballani@gmail.com

---

## ⚠️ Disclaimer

G-FUSION is a research and educational tool. Its outputs, including guide RNA scores and drug suggestions, are computational predictions and must not be used for diagnosis, treatment or any clinical decision.

If you use this work, please cite the repository: `https://github.com/TanujaBallani/gfusion`

<div align="center">

⭐ If you find this project useful, consider starring the repo.

</div>


## 📸 Screenshots

> G-FUSION is a prototype pipeline. Screenshots below show each module of the app.

### 1. Home / Gene Search

<img src="Screenshot%202026-12-25%20125329.png" width="48%" alt="Home screen with gene search and target selection"/>

*Home screen with gene search and target selection*

### 2. 3D Protein Structure

<img src="Screenshot%202026-12-25%20125523.png" width="48%" alt="3D structure viewer with hotspot mutations"/>
<img src="Screenshot%202026-12-25%20125622.png" width="48%" alt="Cartoon style"/>
<img src="Screenshot%202026-12-25%20131144.png" width="48%" alt="Thick style"/>
<img src="Screenshot%202026-12-25%20125851.png" width="48%" alt="Ball and stick style"/>
<img src="Screenshot%202026-12-25%20125732.png" width="48%" alt="Thin style"/>

*3D structure viewer with hotspot mutations · Cartoon style · Thick style · Ball and stick style · Thin style*

### 3. Pathway Network

<img src="Screenshot%202026-12-25%20131328.png" width="48%" alt="3D protein-protein interaction network"/>
<img src="Screenshot%202026-12-25%20131420.png" width="48%" alt="2D interaction network"/>
<img src="Screenshot%202026-12-25%20131614.png" width="48%" alt="Pathway and interactor table"/>

*3D protein-protein interaction network · 2D interaction network · Pathway and interactor table*

### 4. Expression Profile

<img src="Screenshot%202026-12-25%20131658.png" width="48%" alt="Expression across cancer types"/>
<img src="Screenshot%202026-12-25%20131731.png" width="48%" alt="Expression heatmap"/>
<img src="Screenshot%202026-12-25%20131830.png" width="48%" alt="Expression comparison"/>

*Expression across cancer types · Expression heatmap · Expression comparison*

### 5. CRISPR Engine (prototype)

<img src="Screenshot%202026-12-25%20131911.png" width="48%" alt="CRISPR engine inputs"/>
<img src="Screenshot%202026-12-26%20125022.png" width="48%" alt="Guide RNA cards and ranked table"/>
<img src="Screenshot%202026-12-26%20125134.png" width="48%" alt="PAM site map and off-target risk"/>

*CRISPR engine inputs · Guide RNA cards and ranked table · PAM site map and off-target risk*

### 6. Drug / Ligand Panel

<img src="Screenshot%202026-12-25%20131956.png" width="48%" alt="Drug search by gene"/>
<img src="Screenshot%202026-12-25%20132242.png" width="48%" alt="Drug comparison chart"/>
<img src="Screenshot%202026-12-25%20132343.png" width="48%" alt="Drug library"/>
<img src="Screenshot%202026-12-25%20132425.png" width="48%" alt="Drug property view"/>

*Drug search by gene · Drug comparison chart · Drug library · Drug property view*

### 7. Structural Dynamics and 5D Visualization

<img src="Screenshot%202026-12-25%20132514.png" width="48%" alt="Flexibility (RMSF) plot"/>
<img src="Screenshot%202026-12-25%20132606.png" width="48%" alt="Structure quality (RMSD)"/>
<img src="Screenshot%202026-12-25%20132700.png" width="48%" alt="Radius of gyration"/>
<img src="Screenshot%202026-12-25%20132835.png" width="48%" alt="5D manifold"/>

*Flexibility (RMSF) plot · Structure quality (RMSD) · Radius of gyration · 5D manifold*

### 8. Databases

<img src="Screenshot%202026-12-25%20133020.png" width="48%" alt="Cancer genomics database panel"/>

*Cancer genomics database panel*

### 9. Summary Report

<img src="Screenshot%202026-12-25%20133112.png" width="48%" alt="Pipeline summary report"/>

*Pipeline summary report*
