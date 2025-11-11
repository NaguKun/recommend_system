# EduRecommender Setup Guide

## Quick Start

### 1. Install Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r backend/requirements.txt
```

### 2. Download Dataset (Optional)

You can use one of the following datasets:

**Option A: Use Built-in Sample Data**
- The system automatically generates sample data on first run
- No manual download needed

**Option B: Use Real Dataset**
1. Download Udemy dataset from Kaggle:
   - [Udemy Courses Dataset](https://www.kaggle.com/datasets/andrewmvd/udemy-courses)
2. Place the CSV file in: `backend/data/raw/udemy_courses.csv`

### 3. Train Models (First Time)

```bash
# Train and evaluate models
cd backend
python train_model.py
```

This will:
- Load and preprocess data
- Train Content-Based, Collaborative, and Hybrid models
- Evaluate performance metrics
- Save trained models to `backend/data/processed/models/`

### 4. Run the Application

**Option A: Using run script (Recommended)**

Windows:
```bash
run.bat
```

Mac/Linux:
```bash
chmod +x run.sh
./run.sh
```

**Option B: Manual start**
```bash
cd backend
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 5. Access the Application

Open your browser and navigate to:
- **Web UI**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **API Stats**: http://localhost:8000/api/stats

## Configuration

Create a `.env` file in the root directory (copy from `.env.example`):

```bash
cp .env.example .env
```

Edit `.env` to customize:
- Model weights (content vs collaborative)
- Minimum ratings thresholds
- Recommendation parameters

## Project Structure

```
Recommend_system/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI application
│   │   ├── config.py            # Configuration settings
│   │   ├── models/              # Recommendation models
│   │   │   ├── content_based.py
│   │   │   ├── collaborative.py
│   │   │   └── hybrid.py
│   │   ├── api/
│   │   │   └── routes.py        # API endpoints
│   │   └── utils/
│   │       ├── data_loader.py
│   │       ├── preprocessing.py
│   │       └── metrics.py
│   ├── data/
│   │   ├── raw/                 # Original datasets
│   │   └── processed/           # Processed data & models
│   ├── train_model.py           # Training script
│   └── requirements.txt
├── frontend/
│   ├── static/
│   │   ├── css/
│   │   └── js/
│   └── templates/
│       └── index.html
├── notebooks/                   # Jupyter notebooks
└── README.md
```

## API Endpoints

### Recommendations
- `GET /api/recommendations/{user_id}` - Get personalized recommendations
- `POST /api/recommendations` - Get recommendations (with filters)

### Courses
- `GET /api/courses` - List all courses
- `GET /api/courses/{course_id}` - Get course details
- `GET /api/similar-courses/{course_id}` - Find similar courses

### Users
- `GET /api/users` - List all users
- `GET /api/users/{user_id}/stats` - Get user statistics
- `GET /api/users/{user_id}/history` - Get user rating history

### System
- `GET /api/stats` - Get system statistics
- `GET /health` - Health check

## Development

### Running Tests
```bash
cd backend
pytest
```

### Jupyter Notebooks
```bash
pip install jupyter matplotlib seaborn
jupyter notebook notebooks/
```

### Code Style
```bash
pip install black flake8
black backend/
flake8 backend/
```

## Troubleshooting

### Issue: "Module not found" errors
```bash
# Reinstall dependencies
pip install -r backend/requirements.txt --force-reinstall
```

### Issue: "Recommender not initialized"
```bash
# Train models first
cd backend
python train_model.py
```

### Issue: Port 8000 already in use
```bash
# Use a different port
uvicorn app.main:app --port 8001
```

## Performance Tips

1. **First Run**: Initial model training may take 2-5 minutes
2. **Subsequent Runs**: Models are cached and load in <10 seconds
3. **Large Datasets**: Consider using item-based CF for datasets >100K ratings
4. **Memory**: Similarity matrices can be memory-intensive for large datasets

## Next Steps

- Explore the Jupyter notebook: `notebooks/01_exploration.ipynb`
- Try different model weights in `.env`
- Add your own course dataset
- Extend with deep learning models (NCF, autoencoders)
- Deploy to cloud (Heroku, AWS, GCP)

## Support

For issues or questions:
- Check the [README.md](README.md)
- Review API documentation at `/docs`
- Check logs in `backend/app.log`
