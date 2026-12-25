<div align="center">

<img src="docs/assets/paris_saclay_logo.svg" alt="Université Paris-Saclay" width="240" />

# Symbolic SPARQL Execution vs. LLM-Based Answering in Knowledge Graph Question Answering (KGQA)

**An Empirical & Theoretical Neurosymbolic Study over Live Wikidata (QLever) and Synthetic RDF Graphs (SP2Bench / Oxigraph)**

**Université Paris-Saclay · Master 2 Symbolic to Neurosymbolic AI**  
**Supervised by Prof. Yue Ma (Université Paris-Saclay)**

[![Université Paris-Saclay](https://img.shields.io/badge/Universit%C3%A9%20Paris--Saclay-Neurosymbolic%20AI-63003C?style=for-the-badge)](https://www.universite-paris-saclay.fr/)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%20Jupyter-3776AB?style=for-the-badge&logo=python&logoColor=white)](notebooks/kgqa_benchmark_v4.ipynb)
[![Wikidata QLever](https://img.shields.io/badge/Wikidata-QLever%20SPARQL%201.1-006699?style=for-the-badge)](results/query_set.json)
[![SP2Bench Oxigraph](https://img.shields.io/badge/SP2Bench-Oxigraph%20%7C%20Ollama-10B981?style=for-the-badge)](docs/papers/KGQA_Research_Report.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

[📄 Full Research Report (PDF)](docs/papers/KGQA_Research_Report.pdf) · [📋 Project Brief (PDF)](docs/papers/Project_Description.pdf) · [📓 Benchmark Notebook](notebooks/kgqa_benchmark_v4.ipynb) · [📊 Empirical Results](#-empirical-results)

</div>

---

## 📌 Research Thesis & Origin

In **Knowledge Graph Question Answering (KGQA)**, symbolic pipelines translate a natural-language question into a formal **SPARQL** query and execute it deterministically over a graph engine. While exact, complex queries involving multi-hop joins, `OPTIONAL`, negation (`!bound`), `FILTER`, and `COUNT`/`GROUP BY` aggregations can incur significant latency on large graphs.

This study—formulated in collaboration with **Prof. Yue Ma** at **Université Paris-Saclay**—rigorously tests the complementary neurosymbolic hypothesis: **Can an LLM (either ungrounded, 1-hop grounded, or fed a serialized RDF graph) replace or accelerate symbolic SPARQL execution, and where do the theoretical boundaries lie?**

$$\langle KG, q_{\text{SPARQL}} \rangle \xrightarrow{\text{SPARQL QA Tools}} \text{ans} \qquad \text{vs.} \qquad \langle KG, q_{\text{SPARQL}} \rangle \xrightarrow{\text{LLM}} \text{ans}'$$

<details>
<summary><b>📸 View Original Whiteboard Research Formulation (Université Paris-Saclay Discussion with Prof. Yue Ma)</b></summary>
<br/>
<div align="center">
  <img src="docs/assets/whiteboard_research_discussion.jpg" alt="Whiteboard formulation with Prof. Yue Ma" width="520" />
  <p><em>Whiteboard formulation defining the symbolic vs. LLM answering paths and the three core theoretical/practical questions investigated in this repository.</em></p>
</div>
</details>

---

## 👥 Authors

| Author | Affiliation | Program |
| :--- | :--- | :--- |
| **Md Modassir Ali** | Université Paris-Saclay | M2 — Symbolic to Neurosymbolic AI |
| **Sonya Panariti** | Université Paris-Saclay | M2 — Symbolic to Neurosymbolic AI |
| **Dominique Anicia Lovanirina** | Université Paris-Saclay | M2 — Symbolic to Neurosymbolic AI |

*Supervised by **Prof. Yue Ma**, Université Paris-Saclay.*

---

## 🧠 Theoretical Foundation: Formal SPARQL Semantics vs. Autoregressive Inference

### 1. Formal Symbolic Semantics (Graph Homomorphism & Relational Algebra)
Let $\mathcal{I}$, $\mathcal{B}$, and $\mathcal{L}$ denote pairwise disjoint sets of IRIs, blank nodes, and literals. An **RDF Graph** is a finite set of triples $G \subseteq (\mathcal{I} \cup \mathcal{B}) \times \mathcal{I} \times (\mathcal{I} \cup \mathcal{B} \cup \mathcal{L})$. A **Basic Graph Pattern (BGP)** is a conjunction of triple patterns $P = \{t_1, \dots, t_k\}$ with variables $V \subseteq \mathcal{V}$.

Evaluating $P$ over $G$ is **graph homomorphism matching**—computing the exact solution multiset of variable mappings $\mu : \text{vars}(P) \to \mathcal{I} \cup \mathcal{B} \cup \mathcal{L}$:

$$\llbracket P \rrbracket_G = \left\{ \mu \;\middle|\; \text{dom}(\mu) = \text{vars}(P) \;\land\; \forall t \in P,\; \mu(t) \in G \right\}$$

Full SPARQL 1.1 extends BGPs via closed-form, decidable relational algebra operators over solution mappings $\Omega$:
- **Selection (`FILTER R`):** $\sigma_R(\Omega) = \{ \mu \in \Omega \mid \mu \models R \}$
- **Left Outer Join (`OPTIONAL`):** $\Omega_1 \mathbin{\text{⟕}}_R \Omega_2 = (\Omega_1 \bowtie_R \Omega_2) \cup (\Omega_1 \setminus_R \Omega_2)$
- **Negation (`FILTER NOT EXISTS` / `!bound`):** Antijoin $\Omega_1 \triangleright \Omega_2$
- **Aggregation (`COUNT`, `GROUP BY`):** $\gamma_{G_{\text{keys}}, \text{agg}}(\Omega)$

### 2. Autoregressive LLM Formulation & Context-Window Scaling
By contrast, an LLM approximates answer generation via autoregressive conditional sampling over serialized text tokens:

$$\hat{A} \sim \prod_{t=1}^{T} P_\theta\big(y_t \mid y_{<t},\; \text{Serialize}(G_{\text{sub}}),\; q_{\text{SPARQL}}\big)$$

- **Context-Window & Latency Scaling:** At $\approx 28$ prompt tokens per triple, a `49k`-token context saturates at $\sim 1{,}730$ triples. Extrapolating to $10^6$ triples yields $\approx 2.8 \times 10^7$ tokens ($\approx 3.8\text{ h}$ just to ingest at $2{,}100\text{ tok/s}$), whereas Oxigraph evaluates $10^6$-triple queries in milliseconds–seconds.
- **Algorithmic Logic of the 4 Evaluation Paths & Grounding Coverage:**
  - **Path S (Symbolic):** $\hat{A}_S = \llbracket q \rrbracket_G$ via QLever / Oxigraph.
  - **Path A (Direct LLM):** $\hat{A}_A = \text{LLM}(q)$ (parametric memory only, $G_{\text{sub}} = \emptyset$).
  - **Path A+ (1-Hop Grounded LLM):** Extracts entity set $E_q = \text{IRIs}(q)$, fetches bounded 1-hop ego-graph $G_1(E_q) = \{(s,p,o) \in G \mid s \in E_q \lor o \in E_q\}$ ($\le 150$ out + $\le 150$ in per $e \in E_q$), and measures **grounding coverage**:
    $$\text{cov}(q) = \frac{|A^* \cap V(G_1(E_q))|}{|A^*|}$$
  - **Path B (SPARQL QA Tool Stand-In):** $\hat{A}_B = \llbracket \text{LLM}_{\text{repair}}(q) \rrbracket_G$.
  - **Symbolic Predicate Pruning (`SP2Bench`):** $G_{\text{pruned}} = \{(s,p,o) \in G \mid p \in \text{Preds}(q)\}$, applied strictly when $\llbracket q \rrbracket_{G_{\text{pruned}}} = \llbracket q \rrbracket_G$.

### 3. Evaluation Metrics & Non-Parametric Bootstrap
For predicted QID set $\hat{A}$ and gold set $A^*$:
$$P = \frac{|\hat{A} \cap A^*|}{|\hat{A}|}, \quad R = \frac{|\hat{A} \cap A^*|}{|A^*|}, \quad F_1 = \frac{2PR}{P+R}, \quad \text{EM} = \mathbb{I}[\hat{A} = A^*]$$
Confidence intervals are computed via $B = 10{,}000$ bootstrap resamples (95% percentile CI).

---

## 🏗️ Dual-Track Experimental Architecture (HLD & LLD)

### High-Level Design (HLD)

```mermaid
flowchart TB
    subgraph T1["Track 1: Live Knowledge Graph (Wikidata / QLever)"]
        WD_Q["60 Stratified Medical SPARQL Queries<br/>(20 Simple, 20 Medium, 20 Complex)<br/>P2175 treats, P780 symptom, P31/P279"]
        S["Path S: SPARQL Engine (QLever)"]
        A["Path A: Direct LLM (No KG)"]
        APLUS["Path A+: Grounded LLM (1-Hop, ≤300 triples/entity)"]
        B["Path B: SPARQL QA Tool Stand-In (LLM Check + Execute)"]
    end

    subgraph T2["Track 2: Synthetic RDF Benchmark (SP2Bench / Oxigraph)"]
        SP_G["DBLP-like RDF Graphs (10³ to 10⁶ triples)<br/>17 Official Queries (Q1–Q12c) + 2 Baselines + 8 Stress Queries"]
        OX["Oxigraph SPARQL 1.1 Engine (Gold)"]
        LLM_FULL["Local LLM (qwen3.5:4b, Ollama, temp=0)<br/>Full Serialized Graph (451–1,285 triples)"]
        LLM_PRUNE["Symbolic-Pruned Graph + Local LLM<br/>(Predicate-filtered subgraph)"]
    end

    WD_Q --> S & A & APLUS & B
    SP_G --> OX & LLM_FULL & LLM_PRUNE
    S & A & APLUS & B --> EVAL1["EM, Precision, Recall, F1 (95% Bootstrap CI), Latency"]
    OX & LLM_FULL & LLM_PRUNE --> EVAL2["SELECT F1, ASK Acc., Abstention Rate, Stress Scaling"]
```

### Low-Level Design (LLD): 4-Path Wikidata Evaluation Pipeline

```mermaid
sequenceDiagram
    participant Bench as Benchmark Harness (kgqa_benchmark_v4.ipynb)
    participant QLever as QLever Wikidata Endpoint
    participant Claude as Claude Haiku 4.5 / 5-5 (temp=0)

    Bench->>QLever: Execute stratified SPARQL query q
    QLever-->>Bench: Gold QID set + execution latency (Path S)
    Bench->>Claude: Prompt with q only (no KG)
    Claude-->>Bench: Predicted QIDs (Path A — tests parametric memory)
    Bench->>QLever: Fetch ≤150 outgoing + ≤150 incoming 1-hop triples per entity
    QLever-->>Bench: 1-hop subgraph + grounding coverage %
    Bench->>Claude: Prompt with q + 1-hop facts
    Claude-->>Bench: Predicted QIDs (Path A+)
    Bench->>Claude: Check/repair SPARQL syntax → Execute on QLever
    Claude-->>Bench: Repaired query → Gold-tier QIDs (Path B)
```

---

## 📊 Empirical Results

### Track 1: Live Wikidata — Medical Domain ($N = 60$, `claude-haiku-5-5`, `temperature = 0`)

| Path | Exact Match (EM) | Precision | Recall | F1 (95% Bootstrap CI) | Median Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **S — SPARQL Engine (QLever)** | **0.933** | **0.933** | **0.933** | **0.933** (0.867–0.983) | **1.00** |
| **A — Direct LLM (No KG)** | 0.000 | 0.006 | 0.000 | 0.001 (0.000–0.002) | 2.94 |
| **A+ — Grounded LLM (1-Hop)** | 0.150 | 0.284 | 0.220 | 0.206 (0.116–0.305) | 6.16 |
| **B — SPARQL QA Tool (Stand-In)** | **0.933** | **0.933** | **0.933** | **0.933** (0.867–0.983) | 2.94 |

#### F1 Breakdown by Query Complexity & Failure Mode Taxonomy

| Complexity | SPARQL Engine | Direct LLM | Grounded LLM (1-Hop) | SPARQL QA Tool |
| :--- | :---: | :---: | :---: | :---: |
| **Simple** (1 triple, $n=20$) | 1.00 | 0.00 | 0.60 | 1.00 |
| **Medium** (2–3 triples, $n=20$) | 0.80 | 0.00 | 0.01 | 0.85 |
| **Complex** ($\ge 4$ triples / `FILTER` / `COUNT`, $n=20$) | 1.00 | 0.00 | 0.01 | 0.95 |

<div align="center">
  <img src="docs/assets/figure_f1_and_time.png" alt="F1 by Query Complexity and Per-Query Latency" width="820" />
  <br/>
  <img src="docs/assets/figure_scalability.png" alt="Scalability across 15 to 60 queries" width="820" />
</div>

#### Isolated Failure Modes (Case Studies from `results_scored.csv`)
1. **Partial Grounding (`simple_001`):** 1-hop neighborhood covers 67% of gold answers $\to$ Grounded LLM achieves **0.80 F1** (vs. 0.00 Direct LLM).
2. **Multi-Hop Coverage Gap (`medium_001`):** Gold answer lies 2 hops away $\to$ 1-hop grounding has **0% coverage** $\to$ **0.00 F1**.
3. **Symbolic Computation Failure (`complex_001`):** Requires `COUNT`/`GROUP BY` aggregation over $\ge 2$ conditions $\to$ **0.00 F1** even if facts were present, because autoregressive generation cannot execute relational aggregation.

---

### Track 2: Synthetic SP2Bench — Controlled Graph Scaling (`Oxigraph` vs. `qwen3.5:4b`)

| Path (451–1,285 triples) | Attempted | F1 (Non-Empty Gold) | `ASK` Acc. | Abstention (Empty Gold) | EM | Median Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oxigraph SPARQL 1.1 (Gold)** | 57 | **1.00** | **1.00** | **1.00** | **1.00** | **0.4 ms** |
| **Local LLM (Full Graph)** | 54 | 0.37 ($n=28$) | 0.89 ($n=9$) | 0.18 ($n=17$) | 0.31 | 0.62 s |
| **Local LLM (Symbolic-Pruned)** | 48 | **0.51** ($n=22$) | **1.00** ($n=9$) | 0.06 ($n=17$) | 0.35 | 2.62 s |

- **2,526× Latency Gap:** The LLM was slower in **100% of head-to-head pairs (0/102)**; its latency correlates at **$r = 0.99$ with output token count**, not query difficulty ($r = 0.24$ with engine time).
- **Symbolic Pruning Helps Neural Reasoning:** Predicate-based symbolic pruning lifted non-empty `SELECT` F1 from **0.37 $\to$ 0.51**, yet failed to prevent hallucinated rows on empty-answer queries (14/17 hallucinated on full graph).
- **Adversarial Stress Test (451 triples):** On 6 cross-product/`FILTER` queries taking Oxigraph 3.1–98.9 s, the LLM answered in 0.15–2.4 s (faster on 6/6) but was **correct on only 2/6**—missing `COUNT` queries by **>97%** (predicting `90` instead of `91,733,851`).

---

## 📂 Repository Structure

```text
.
├── .github/workflows/          # Automated CI validation & GitHub Pages deployment
├── docs/
│   ├── index.html              # GitHub Pages interactive research showcase
│   ├── assets/                 # Université Paris-Saclay logo, whiteboard photo, & figures
│   └── papers/                 # Full Research Report (PDF) & Project Description (PDF)
├── notebooks/
│   └── kgqa_benchmark_v4.ipynb # Reproducible Wikidata QLever + Claude Haiku benchmark
├── results/
│   ├── query_set.json          # 60 stratified medical SPARQL queries (P2175, P780, P31/P279)
│   ├── query_set_partial.json  # Intermediate stratified candidate query pool (Wikidata/QLever)
│   ├── results.csv             # Raw execution logs
│   ├── results_scored.csv      # Per-query EM, P, R, F1 scores
│   ├── summary_overall.csv     # Overall N=60 metrics + 95% bootstrap CIs
│   ├── summary_by_type.csv     # Simple / Medium / Complex F1 breakdown
│   └── summary_scalability.csv # Nested subset stability (n=15, 30, 45, 60)
├── requirements.txt            # Python dependencies
├── .env.example                # ANTHROPIC_API_KEY configuration template
└── LICENSE                     # MIT License
```

---

## ⚙️ Setup & Reproducibility

```bash
git clone https://github.com/codehub001/Neurosymbolic-KGQA-GraphHomomorphism-SPARQL-vs-LLM.git
cd Neurosymbolic-KGQA-GraphHomomorphism-SPARQL-vs-LLM

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env       # Set ANTHROPIC_API_KEY
jupyter notebook notebooks/kgqa_benchmark_v4.ipynb
```

---

## 🔮 Future Research Directions

1. **Neurosymbolic `NL → SPARQL` Compilation:** Let the LLM synthesize candidate SPARQL queries while delegating execution, joins, and aggregation strictly to the deterministic SPARQL engine.
2. **Multi-Hop Retrieval & Hybrid Fallback:** Execute symbolically when parseable; fall back to 2-hop retrieval-augmented grounding only when queries fail or return empty mirrors.
3. **Broader Benchmarks:** Extend evaluation to **LC-QuAD** and **QALD** with larger reasoning models and cold-cache timing.

---

## 📚 Datasets, Endpoints & References

### Dataset Provenance
- **Wikidata Medical Subset (Live via University of Freiburg QLever Endpoint):** 60 stratified queries (`20 simple / 20 medium / 20 complex`) generated from `(disease, symptom)` seeds over properties `P2175` (*medical condition treated*), `P780` (*symptoms and signs*), `P31`/`P279`, and class `Q12140` (*medication*). Gold answers and 1-hop neighborhoods (`≤150` outgoing + `≤150` incoming triples per entity) are stored in [`results/query_set.json`](results/query_set.json), [`results/query_set_partial.json`](results/query_set_partial.json), [`results/results.csv`](results/results.csv), and [`results/results_scored.csv`](results/results_scored.csv).
- **SP2Bench Synthetic RDF Benchmark (DBLP-like Graphs):** Generated using the official C++ SP2Bench generator (`-O2`) across controlled scales (`10³` to `10⁶` triples), running all 17 official queries (`Q1–Q12c`), 2 baselines (`BL1`, `BL2`), and 8 adversarial stress queries (`S1–S8`) on **Oxigraph SPARQL 1.1** vs. **`qwen3.5:4b`** (`451`, `691`, and `1,285` triples fitting the `49k`-token context at `≈28` tokens/triple).

### References
1. **SP2Bench RDF Benchmark and Generator** — DBLP-like synthetic RDF benchmark and query suite `Q1–Q12c`.
2. **Wikidata Knowledge Graph** — Entities, QIDs, and properties including `P2175`, `P780`, `P31`, `P279`, and class `Q12140` (https://www.wikidata.org/).
3. **QLever SPARQL Endpoint, University of Freiburg** — Public Wikidata SPARQL 1.1 endpoint (https://qlever.cs.uni-freiburg.de/api/wikidata).
