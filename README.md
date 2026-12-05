# Arabic POS Tagger: HMM + Viterbi

Part-of-speech tagger for Arabic built from scratch (counting + Viterbi), trained on UD Arabic-PADT.

**Live Demo:** https://arabic-pos-hmm.streamlit.app/

## Features
- **Trained from scratch**: Estimates initial ($\pi$), transition ($A$), and emission ($B$) probabilities in log-space directly from CoNLL-U sentences.
- **Viterbi decoding**: Finds the globally optimal UPOS tag sequence for an Arabic sentence.
- **Hapax legomena OOV smoothing**: Uses the tag distribution of hapax legomena (words appearing once in training) for unknown words, boosting OOV accuracy on Dev from 21.51% (Laplace $k=0.01$) to 53.38%.
- **Interactive Streamlit UI**: RTL-friendly Arabic interface with color-coded POS chips, token breakdown table, tag distribution summary, and sample sentences.

## Results

| Model | Dev | Test |
|---|---|---|
| Most-frequent-tag baseline | 91.74% | — |
| HMM (best smoothing: hapax, `k=0.01`) | **93.74%** (known: 96.89%, OOV: 53.38%) | **93.74%** (known: 96.53%, OOV: 52.04%) |

### Smoothing Comparison (Dev Set)

| Smoothing | `k` | Overall | Known Words | Unknown (OOV) |
|---|---|---|---|---|
| `laplace` | `1` | 89.08% | 93.37% | 34.16% |
| `laplace` | `0.1` | 91.50% | 96.58% | 26.44% |
| `laplace` | `0.01` | 91.39% | 96.84% | 21.51% |
| `laplace` | `0.001` | 91.27% | 96.84% | 19.91% |
| `laplace` | `0.0001` | 91.11% | 96.82% | 17.95% |
| `hapax` | `1` | 90.29% | 93.32% | 51.46% |
| `hapax` | `0.1` | 93.42% | 96.57% | 53.11% |
| **`hapax`** | **`0.01`** | **93.74%** | **96.89%** | **53.38%** |
| `hapax` | `0.001` | 93.74% | 96.89% | 53.38% |
| `hapax` | `0.0001` | 93.73% | 96.88% | 53.38% |

## Project Structure

```text
arabic-pos-hmm/
├── README.md
├── notebook.ipynb        # Colab training & evaluation notebook
├── tagger.py             # Model loader, tokenizer, and Viterbi decoder
├── app.py                # Streamlit web UI
├── hmm_pos_model.json    # Exported HMM parameters (17 UPOS tags, 21,915 vocab words)
└── requirements.txt
```

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
Training tokens are clitic-segmented; the demo tokenizer splits on spaces and punctuation only (after stripping Arabic diacritics and tatweel).

## Data
UD Arabic-PADT: https://github.com/UniversalDependencies/UD_Arabic-PADT (see its license)
