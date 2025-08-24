# 🌌 Quantum-Guided Healthcare Data Augmentation  

> **A novel framework combining Statistical AI, Quantum Computing, and Generative AI to solve data scarcity in healthcare ML.**  

---

## 📖 Project Overview  
High-quality, large-scale medical datasets are often difficult to obtain due to:  
- 🛡️ Privacy concerns  
- 💰 High costs  
- 🧬 Rarity of certain conditions  

This project introduces a **hybrid data augmentation framework** that generates **high-fidelity synthetic patient data**. It enhances existing datasets, strengthens predictive modeling, and ensures clinical trustworthiness.  

✨ **End-to-End Pipeline**: From data analysis and **quantum-powered synthesis** to **Generative AI-driven reporting**, all accessible through a sleek **Streamlit web app**.  

---

## 🚀 Key Features  

- ⚙️ **Statistical AI Optimization** – Automatically tunes augmentation parameters, eliminating manual guesswork.  
- 🔮 **Quantum Random Number Generator (QRNG)** – Powered by **Qiskit**, producing true high-entropy randomness for realistic synthetic data.  
- 🧾 **Generative AI Reporting** – Uses **Google Gemini API** to summarize technical reports into clinician-friendly insights.  
- ✅ **Robust Medical Validation** – Ensures compliance with configurable medical constraints.  
- 🖥️ **Interactive Web Interface** – Simple upload ➝ augment ➝ visualize ➝ download workflow.  
- 📊 **Side-by-Side EDA Visualizations** – Instantly compare original vs. augmented data distributions & correlations.  

---

## 🛠️ Technology Stack  

| Component          | Technology           | Purpose                                      |
|--------------------|----------------------|----------------------------------------------|
| **Frontend**       | Streamlit            | Interactive Web Application                  |
| **Data Science**   | Pandas, NumPy, Scikit-learn, SciPy | Data Manipulation & Analysis |
| **Visualization**  | Matplotlib, Seaborn  | Comparative EDA & Plotting                   |
| **Quantum**        | IBM Qiskit           | Quantum Randomness (QRNG)                    |
| **Generative AI**  | Google Gemini API    | Natural Language Summarization               |
| **Language**       | Python 3.9+          | Core Programming Language                    |  

---

## ⚡ Installation Instructions 

 1️⃣ Clone the Repository   
```bash
https://github.com/Vemuri-BK/Quantum-Guided-Data-Augmentation-with-GenAI-Recommendations-.git
----

 2️⃣ Set Up Virtual Environment (Recommended)

python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate

3️⃣ Install Dependencies
pip install -r requirements.txt

4️⃣ Configure API Key

Create a .env file in the root directory and add your Google Gemini API Key:

GOOGLE_API_KEY="YOUR_API_KEY_HERE"

▶️ Usage

Run the Streamlit Application:

streamlit run app.py


Open your browser (default: http://localhost:8501
) and:

📂 Upload your healthcare dataset (CSV, tabular format).

⚙️ Configure augmentation (Optimizer, Randomness Provider, GenAI Summary).

▶️ Click Run Augmentation Pipeline.

📊 Review outputs (EDA comparison, GenAI summary, reports).

💾 Download the final augmented dataset.


📂 Project Structure
.
├── .env                    # For API keys (not committed to Git)
├── app.py                  # Main Streamlit application
├── LICENSE                 # Project license file (e.g., MIT)
├── README.md               # This file
├── requirements.txt        # Python dependencies
└── src/
    ├── __init__.py
    ├── augmentation/
    │   ├── __init__.py
    │   ├── strategies.py     # Augmentation algorithms (e.g., GaussianNoise)
    │   └── validators.py     # Medical validation rules
    ├── genai/
    │   ├── __init__.py
    │   ├── advisors.py       # Generative AI advisor for summarization
    │   └── analyzers.py      # Statistical AI dataset analyzer
    └── quantum/
        ├── __init__.py
        └── providers.py      # Classical and Quantum randomness providers


🤝 Contribution

This project merges Quantum Technology + Generative AI + Healthcare ML to tackle data scarcity

This project demonstrates an innovative synthesis of emerging quantum technologies and advanced AI methods to tackle a critical bottleneck in clinical machine learning. By delivering a seamless integration of quantum-sourced randomness and generative AI-driven explanations—all wrapped in a professional and interactive UI—this project aims to significantly advance the capabilities and trustworthiness of medical data augmentation tools.

Feel free to fork the repository, open issues, and submit pull requests.

License
This project is licensed under the MIT License. See the LICENSE file for more details.

