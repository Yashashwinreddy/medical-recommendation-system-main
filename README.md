# Enhanced Medical Recommendation System

A hybrid AI-powered medical recommendation system that combines:
- OpenAI GPT for medical reasoning
- Knowledge Graph for symptom-disease relationships
- Random Forest classifier for baseline predictions
- Commonsense symptom mapping

## Features

- **Hybrid Reasoning**: Combines LLM, Knowledge Graph, and traditional ML
- **Commonsense Mapping**: Maps lay terms to medical symptoms
- **Detailed Explanations**: Provides comprehensive medical reasoning
- **Confidence Scoring**: Multi-source confidence calculation
- **Real-time Predictions**: Fast symptom-to-disease mapping
- **SymCat Integration (Weighted KG)**: Optional research-grade disease→symptom probabilities and ML ranking

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set OpenAI API key:**
   ```bash
   # Windows PowerShell
   $env:OPENAI_API_KEY = 'your-api-key-here'
   
   # Linux/Mac
   export OPENAI_API_KEY='your-api-key-here'
   ```

3. **Run the application:**
   ```bash
   python enhanced_main.py
   ```

4. **Open browser:**
   ```
   http://localhost:5000
   ```

## Usage

Enter symptoms separated by commas (e.g., "headache, fever, nausea") and get:
- Disease prediction with detailed medical reasoning
- Confidence scores from multiple sources
- Precautions, medications, diet, and workout recommendations

## Files Structure

- `enhanced_main.py` - Main Flask application
- `llm_extractor.py` - OpenAI integration and symptom normalization
- `knowledge_graph.py` - Knowledge graph construction and queries
- `enhanced_recommendation_system.py` - Complete framework implementation
- `templates/index.html` - Web interface
- `kaggle_dataset/` - Medical datasets
- `symcat_kg.py` - SymCat loader + weighted disease→symptom scoring
- `scripts/train_symcat_rf.py` - Train RandomForest on SymCat-derived one-hot samples (optional)

## SymCat (Research-grade) Usage

If you have SymCat `.pkl` files:

- **Option A (recommended)**: put them in one of these folders:
  - `symcat/`
  - `symcat_dataset/`
  - `symcat_data/`
  - `data/symcat/`
- **Option B**: point the app to the folder:
  - Windows PowerShell: `$env:SYMCAT_DIR="D:\\path\\to\\symcat_pkls"`

On startup, the app will automatically:

- Build a **weighted SymCat KG**: Disease --(probability)--> Symptom
- Use it to rank **top candidate diseases** from user-entered symptoms

### Optional: Train ML ranker on SymCat

Train a RandomForest on SymCat-derived one-hot samples and save it to `model/symcat_rf.pkl`:

```bash
python scripts/train_symcat_rf.py --symcat-dir symcat
```

You can also export the generated one-hot training table:

```bash
python scripts/train_symcat_rf.py --symcat-dir symcat --export-csv symcat_onehot_samples.csv
```

If `model/symcat_rf.pkl` exists, the app will blend the ML probabilities with the SymCat KG scores to improve ranking stability.

## API Key

Get your OpenAI API key from: https://platform.openai.com/api-keys
