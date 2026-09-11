# Plant Deasease Detection 🌿

An AI-powered web application that detects plant diseases from leaf images using Deep Learning. Built with TensorFlow and Streamlit.

## 🚀 Features
- **Accurate Predictions**: Uses a MobileNetV2-based model trained on the PlantVillage dataset.
- **Real-time Analysis**: Upload an image and get instant disease diagnosis.
- **User-Friendly Interface**: Simple and clean UI built with Streamlit.
- **Visual Feedback**: Displays confidence scores and health status indicators.

## 🛠️ Tech Stack
- **Frontend**: Streamlit
- **Backend**: TensorFlow, Keras
- **Image Processing**: NumPy, Pillow (PIL)

## 📂 Project Structure
Pdisease/
├── app/ 
│ └── main.py 
# Streamlit application entry point
├── models/ │
└── plant_disease_model.h5 
# Trained model file
├── src/ │ 
├── train.py # Training script 
│ ├── model.py # Model architecture definition 
│ └── data_loader.py # Data loading and preprocessing 
├── verify_model_load.py 
# Script to verify model loading 
└── README.md


## 📦 Installation

1. **Clone the repository**
   git clone [https://github.com/shivesh9/Plant-Leaf-Detection.git](https://github.com/shivesh9/Plant-Leaf-Detection.git)
   cd Plant-Leaf-Detection
   
2.  Create a virtual environment (Optional but recommended)
   python -m venv venv

  # Windows
  .\venv\Scripts\activate
  # Mac/Linux
  source venv/bin/activate

3. Install dependencies
  pip install tensorflow streamlit pillow numpy matplotlib

🎮 Usage
Running the App
To start the web application, run:

bash command
streamlit run app/main.py
The app will open in your default browser at http://localhost:8501.

Training the Model
To retrain the model with your own dataset:

Place your dataset in the PlantVillage directory.
Run the training script:
bash command
python src/train.py --epochs 50
🍃 Supported Classes
The model can detect the following 15 classes:

Pepper Bell: Bacterial Spot, Healthy
Potato: Early Blight, Late Blight, Healthy
Tomato: Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, Mosaic Virus, Healthy

🤝 Contributing
Contributions are welcome! Please open an issue or submit a pull request.
