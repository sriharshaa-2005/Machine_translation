# English-Tamil Neural Machine Translation and Explainability

A research-oriented Neural Machine Translation (NMT) project that systematically evaluates multilingual Transformer models and Large Language Models for English–Tamil and Tamil–English translation across multiple benchmark datasets.

The project compares translation quality, analyzes model interpretability using attention mechanisms, and evaluates the impact of dataset quality on multilingual translation performance.

## Features

- English → Tamil translation
- Tamil → English translation
- Transformer-based Neural Machine Translation
- Comparative evaluation of NLLB and mBART
- Few-shot translation using Tamil LLaMA
- Multi-dataset benchmarking
- Attention heatmap visualization
- Attention entropy analysis
- BLEU and chrF evaluation
- Translation quality comparison across noisy and clean datasets
  
## Models Used

- NLLB-200
- mBART-50
- Tamil LLaMA (Few-shot Prompting)

## Datasets
- NTREX
- EnTamV2
- WikiMatrix
- PMIndia
- IN22 Conversational Dataset (LLM Evaluation)

## Technology Stack
- Python
- PyTorch
- Hugging Face Transformers
- SentencePiece
- Matplotlib
- NumPy
- Pandas
- SacreBLEU
- chrF Evaluation
- 
## Project Workflow

1. Load and preprocess bilingual datasets.
2. Perform translation using multilingual Transformer models.
3. Evaluate translations using BLEU and chrF metrics.
4. Compare translation performance across datasets.
5. Generate attention heatmaps for model interpretability.
6. Compute attention entropy to analyze translation confidence.
7. Evaluate few-shot translation using Tamil LLaMA.
8. Compare supervised NMT with LLM-based translation.

## Running the Project

Clone the repository

```bash
git clone https://github.com/your-username/Machine_translation.git
```

Move into the project

```bash
cd Machine_translation
```

Run

```bash
python main.py
```

## Evaluation Metrics

- BLEU
- chrF
- Attention Entropy
- Qualitative Translation Analysis

## Applications

- Neural Machine Translation
- Low-Resource Language Translation
- Cross-Lingual NLP
- Explainable Artificial Intelligence
- Transformer Model Analysis
- Large Language Model Evaluation

## Future Improvements

- Fine-tuning on larger bilingual corpora
- Retrieval-Augmented Translation
- Real-time translation interface
- Multilingual web application
- Support for additional Indian languages
- Interactive attention visualization dashboard

## Dataset

The datasets used for experimentation are publicly available benchmark datasets. Processed datasets are not included in this repository.


## License

This project is intended for academic and research purposes.
