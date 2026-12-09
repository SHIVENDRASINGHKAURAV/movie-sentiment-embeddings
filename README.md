# Movie Sentiment Embeddings (GS-3)

Frequency-based word embeddings for movie reviews using TF-IDF, Co-occurrence matrices, and SVD dimensionality reduction. This project implements sentiment classification on the IMDb dataset.

## 📋 Assignment Details

- **Course:** NLP (GS-3)
- **Group:** 105 (Movies & Entertainment)
- **Due Date:** Friday, 18 December 2026, 11:59 PM
- **Total Marks:** 10
- **Status:** Part 1 Complete ✅

## 👥 Team Members

| Name | BITS ID |
|------|---------|
| Shivendra Singh Kaurav | 2025AC05146 |
| Shalini Kumari | 2023MT12162 |
| Surekar Aniket Ankushrao | 2025AC05238 |
| Raj Narayan Deo | 2025AC05325 |
| Himani Aggarwal | 2025AC05301 |

## 📂 Project Structure

```
movie-sentiment-embeddings/
├── data/
│   └── IMDB Dataset.csv          # Movie reviews with sentiment labels (50,000 reviews)
├── notebooks/
│   └── gs3_movie_reviews.ipynb   # Main implementation notebook (Part 1 Complete)
├── src/
│   └── preprocessing.py          # Text preprocessing utilities
├── outputs/
│   ├── 01_class_distribution.png # Class distribution visualization
│   └── 02_vocabulary_analysis.png # Vocabulary frequency analysis
├── FUTURE_PLAN.md                # Implementation roadmap for Parts 2 & 3
├── README.md                      # This file
├── .gitignore                     # Git ignore rules
└── requirements.txt              # Python dependencies
```

## 📊 Dataset

- **Source:** IMDb Movie Reviews Dataset
- **Size:** 50,000 reviews
- **Features:** 
  - `review` (text): Movie review content
  - `sentiment` (label): positive/negative
- **Split:** 40,000 train (80%) | 10,000 test (20%)
- **Balance:** 50-50 positive/negative (perfectly balanced)

## 🛠️ Setup Instructions

### 1. Clone the Repository
```bash
cd movie-sentiment-embeddings
```

### 2. Create Virtual Environment (Optional but Recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK Data (Required for Text Processing)
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

### 5. Run the Notebook
```bash
jupyter notebook notebooks/gs3_movie_reviews.ipynb
```

## 📝 Implementation Parts

### ✅ Part 1: Data Preparation & Exploratory Data Analysis (3 Marks) - COMPLETE

**What's Included:**
- Load 50,000 IMDb reviews and display samples
- EDA: Total samples, classes, top frequent words, class distribution
- Text preprocessing pipeline:
  - Convert to lowercase
  - Remove HTML tags, URLs, punctuation, numbers
  - Tokenization and stopword removal (boilerplate filtering)
- Vocabulary construction with rare token filtering (MIN_FREQ = 2)
- Train/test split (80/20 stratified)
- Feature extraction: word indices and binary labels

**Key Findings:**
- Perfect class balance (50-50): No resampling needed
- 198 English stopwords removed (30% token reduction)
- Vocabulary: 72,475 unique words (after rare token filtering)
- Zipfian distribution observed (natural language power law)
- Sentiment-specific words identified: "good"/"great" vs "bad"

**Visualizations Generated:**
- Class distribution (bar + pie chart)
- Top 20 most frequent words
- Zipfian distribution (log-log plot)
- Top 15 words per sentiment class

---

### ⏳ Part 2: Frequency-Based Word Embeddings Construction (3 Marks) - TODO

- TF-IDF Matrix (standard vs. sublinear)
- Word-Word Co-occurrence Matrix (tight-window, size 2)
- Truncated SVD for 10D embeddings
- Supervised text classifier with accuracy and confusion matrix

---

### ⏳ Part 3: Extraction, Visualization, Classification & Similarity Analysis (4 Marks) - TODO

- Extract 10D embedding vectors from SVD co-occurrence space
- PCA visualization of keywords (2D scatter plot)
- Classify unseen domain descriptions
- Cosine similarity analysis of word pairs

---

## 🔧 Key Technologies

- **Data Processing:** pandas, numpy
- **Text Processing:** nltk (stopwords, tokenization)
- **ML/Linear Algebra:** scikit-learn (TF-IDF, SVD, train_test_split)
- **Visualization:** matplotlib, seaborn
- **Notebook:** Jupyter

## 📊 Outputs Generated

```
outputs/
├── 01_class_distribution.png      # Bar chart + pie chart (balanced classes)
└── 02_vocabulary_analysis.png     # 4-subplot visualization:
                                   #   - Top 20 words
                                   #   - Zipfian distribution
                                   #   - Positive class top words
                                   #   - Negative class top words
```

## 🎯 Key Design Decisions & Justifications

### Stratified 80-20 Train/Test Split
- **Why:** Maintains 50-50 class balance; prevents biased evaluation
- **Result:** Train: 20k positive + 20k negative | Test: 5k positive + 5k negative

### MIN_FREQ = 2 for Vocabulary Filtering
- **Observation:** 71.5% of vocabulary appears only once
- **Inference:** Likely typos, OCR errors, proper nouns (non-generalizable)
- **Decision:** Remove 61% sparse vocabulary while retaining 97.61% tokens
- **Trade-off:** Improves model generalization; enables efficient computation

### Build Vocabulary from Training Data Only
- **Why:** Prevents data leakage (test information shouldn't influence training)
- **Implementation:** Out-of-vocabulary (OOV) words omitted from test set
- **Result:** Realistic evaluation of model generalization

### Stopword Removal (Boilerplate Filtering)
- **Impact:** ~30% token reduction on average review
- **Rationale:** Common words ("the", "a", "is") have low sentiment information value
- **Result:** Focus on content words that actually indicate sentiment

## 📈 Statistics Summary

| Metric | Value |
|--------|-------|
| Total Reviews | 50,000 |
| Positive Reviews | 25,000 (50.0%) |
| Negative Reviews | 25,000 (50.0%) |
| Total Tokens (after preprocessing) | ~5.9M |
| Unique Words (vocabulary) | 214,275 (all data) |
| Vocabulary Size (MIN_FREQ ≥ 2) | 72,475 |
| Vocabulary Coverage | 97.61% |
| Avg Tokens per Review | 340 |
| Min Review Length | 32 characters |
| Max Review Length | 13,704 characters |
| Stopwords Removed | 198 English words |

## 📚 References & Theory

### Zipfian Distribution
- Natural language follows power law: frequency ∝ 1/rank
- Top 1% of words carry ~50% of information
- Justifies vocabulary compression via MIN_FREQ thresholding

### TF-IDF Weighting
- Standard: TF(t,d) × IDF(t) where TF = raw count
- Sublinear: (1 + log(TF(t,d))) × IDF(t) for dampening common terms

### SVD Dimensionality Reduction
- Reduces high-dimensional sparse matrices to dense 10D embeddings
- Captures latent semantic structure via matrix factorization

### Stratified Sampling
- Maintains class proportions in train/test splits
- Prevents artificial class imbalance in evaluation

## 🚀 How to Submit

1. Ensure all code runs without errors:
   ```bash
   jupyter nbconvert --to notebook --execute gs3_movie_reviews.ipynb
   ```

2. Export as PDF with all outputs visible:
   ```bash
   jupyter nbconvert --to pdf notebooks/gs3_movie_reviews.ipynb
   ```

3. Submit on BITS Portal:
   - Jupyter notebook (.ipynb)
   - PDF export (all outputs visible)
   - Screenshots of execution (if on BITS PRAYOGSHALA)

## 🔗 Important Notes

- **Data Leakage Prevention:** Vocabulary built from training data only
- **Reproducibility:** random_state=42 fixed for all splits
- **Hardware:** Code runs on CPU; GPU optional for Part 2 (SVD speedup)
- **Assumptions:** English text only; reviews preprocessed with HTML tags

## 👨‍💻 Development Notes

- Part 1 implementation complete with comprehensive EDA
- Observations & inferences documented for every step
- Ready for Parts 2 & 3 implementation
- All visualizations saved to `outputs/` directory
- Modular code structure in `src/preprocessing.py` for reuse

## 📞 Support & Questions

For questions about implementation details, see:
- Detailed observations & inferences in notebook cells
- FUTURE_PLAN.md for implementation strategy
- Code comments in src/preprocessing.py

---

**Last Updated:** 2026-12-10  
**Status:** Part 1 Complete ✅ | Part 2 TODO ⏳ | Part 3 TODO ⏳
