# 🌾 Grain Classifier - Smart Material Detection System

An intelligent grain classification system using machine learning to identify different grain types and contaminants with high accuracy.

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-FF4B4B.svg)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 🎯 Features

- **Real-time Classification**: Instant grain type detection using sensor data
- **Multi-sensor Analysis**: Combines NIR, optical, and physical property sensors
- **Contamination Detection**: Identifies foreign objects and pest infestations
- **Confidence Scoring**: Shows prediction confidence for all material types
- **Interactive Dashboard**: Beautiful Streamlit interface with real-time updates

## 🔬 Technology Stack

- **Machine Learning**: Scikit-learn (Random Forest Classifier)
- **Data Processing**: Pandas, NumPy
- **Imbalanced Data Handling**: SMOTE (Synthetic Minority Over-sampling)
- **Visualization**: Streamlit, Matplotlib, Seaborn
- **Model Persistence**: Joblib

## 📊 Classification Categories

- ✅ **Prime Wheat** - High-quality grain
- 🌾 **Barley** - Secondary grain type
- 🌾 **Rye** - Alternative grain
- ⚠️ **Foreign Object** - Non-grain contaminants
- 🐛 **Pest Contaminant** - Biological contamination

## 🚀 Quick Start

### Local Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/grain-classifier.git
cd grain-classifier

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Generate training data
python generate_sample_data.py

# Train the model
python train_model.py

# Run the dashboard
streamlit run app.py
```

### Access the Live Demo

🌐 **Live Demo**: [https://huggingface.co/spaces/YOUR_USERNAME/grain-classifier](https://huggingface.co/spaces/YOUR_USERNAME/grain-classifier)

## 📁 Project Structure

```
grain-classifier/
├── app.py                      # Streamlit dashboard
├── train_model.py              # Model training script
├── generate_sample_data.py     # Synthetic data generator
├── requirements.txt            # Python dependencies
├── grain_model.pkl             # Trained ML model
├── label_encoder.pkl           # Label encoder
├── grain_data.csv              # Training dataset
├── .gitignore                  # Git ignore rules
└── README.md                   # This file
```

## 🎮 How to Use

1. **Adjust Sensor Inputs**: Use the sliders in the left sidebar to simulate sensor readings
2. **View Results**: See real-time classification results with confidence scores
3. **Check Status**: Monitor the summary panel for alerts on contamination
4. **Test Scenarios**: Try different sensor combinations to explore model behavior

### Example Test Cases

**Prime Wheat Detection:**
- NIR readings: 0.75, 0.80, 0.70
- Moisture: 13%
- Expected: ✅ Normal status

**Contaminant Detection:**
- Mixed optical readings
- Low density (< 1.0)
- Expected: ⚠️ Warning alert

## 🧪 Model Performance

- **Algorithm**: Random Forest (100 estimators)
- **Training Strategy**: SMOTE-balanced dataset
- **Features**: 10 sensor readings
- **Validation**: Stratified train-test split (80/20)

### Feature Importance

Top 5 most impactful sensors:
1. NIR 900nm
2. NIR 1100nm
3. Density
4. Weight
5. Moisture Level

## 🛠️ Development

### Adding New Grain Types

1. Edit `generate_sample_data.py`:
```python
material_types = ['Prime Wheat', 'Barley', 'Rye', 'Your New Type']
```

2. Retrain the model:
```bash
python train_model.py
```

### Customizing Sensor Configuration

Edit `app.py` and modify the `sensor_configs` dictionary to add/remove sensors.

## 📈 Future Enhancements

- [ ] Real hardware sensor integration (Raspberry Pi)
- [ ] Image-based classification using computer vision
- [ ] Historical data tracking and analytics
- [ ] Export reports (PDF/CSV)
- [ ] Multi-language support
- [ ] Mobile app companion
- [ ] Cloud deployment with API

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👏 Acknowledgments

- Built with [Streamlit](https://streamlit.io)
- ML powered by [Scikit-learn](https://scikit-learn.org)
- Deployed on [Hugging Face Spaces](https://huggingface.co/spaces)

## 📧 Contact

Your Name - [@your_twitter](https://twitter.com/your_twitter) - your.email@example.com

Project Link: [https://github.com/YOUR_USERNAME/grain-classifier](https://github.com/YOUR_USERNAME/grain-classifier)

---

⭐ If you find this project useful, please consider giving it a star!