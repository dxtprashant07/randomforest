
---

## 📊 Dataset Information

**Dataset:** [UCI Covertype Dataset](https://archive.ics.uci.edu/dataset/31/covertype)  
or [Kaggle Mirror](https://www.kaggle.com/datasets/prashantdixit07/covertype)

- **Input Features:** 54 (10 continuous + 44 binary)
- **Target Variable:** `Cover_Type` (1–7 classes)
- **Samples:** 581,012
- **Task:** Multi-class classification

---

## 🧠 Project Overview

This project predicts the **forest cover type** (tree species group) from cartographic features.  
The workflow includes:

1. **Data Preprocessing**
   - Load dataset  
   - Handle numerical and binary features  
   - Train-test split  

2. **Pipeline Creation**
   - StandardScaler for normalization  
   - Random Forest / AdaBoost classifier  

3. **Model Training & Evaluation**
   - Accuracy, F1-score, confusion matrix  
   - Optional SHAP and LIME explainability  

4. **Model Saving**
   - The trained pipeline (preprocessing + model) is saved as `.joblib`.

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the project
```bash
git clone https://github.com/<your-username>covertype_project.git
cd covertype_project
