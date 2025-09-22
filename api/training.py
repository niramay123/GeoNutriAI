import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib


np.random.seed(42)

# ---------------- Balanced and realistic synthetic dataset ----------------
n_samples_per_class = 400  # 400 Normal, 400 MAM, 400 SAM
ages = np.random.randint(6, 61, n_samples_per_class)

def generate_weights(age_months, class_label):
    """Generate weight based on age and malnutrition class"""
    base_weight = age_months / 12 + 5  # approximate median weight
    if class_label == "Normal":
        weight = base_weight + np.random.normal(0, 1)
    elif class_label == "MAM":
        weight = base_weight * np.random.uniform(0.85, 0.9)
    else:  # SAM
        weight = base_weight * np.random.uniform(0.6, 0.8)
    return round(weight, 2)

# Function to generate realistic height
def generate_height(age_months):
    return round(age_months * 2 + np.random.normal(0, 3), 1)

# Generate data
data_list = []
for label in ["Normal", "MAM", "SAM"]:
    for age in ages:
        sex = np.random.choice(['male', 'female'])
        height = generate_height(age)
        weight = generate_weights(age, label)
        poverty_index = np.random.beta(2,5)  # skewed realistic poverty distribution
        sanitation_index = np.random.beta(5,2)  # better sanitation more likely
        meals_per_day = np.random.choice([1,2,3,4], p=[0.1,0.2,0.5,0.2])
        birth_defect = np.random.choice(['None','Yes'], p=[0.95,0.05])
        data_list.append([age, sex, height, weight, poverty_index, sanitation_index, meals_per_day, birth_defect, label])

data = pd.DataFrame(data_list, columns=['age_months','sex','height_cm','weight_kg',
                                        'poverty_index','sanitation_index','meals_per_day',
                                        'birth_defect','malnutrition_status'])

# Shuffle dataset
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

# Add risk_percentage to the dataframe
def calculate_risk_percentage(age_months, sex, height_cm, weight_kg, poverty_index, sanitation_index, meals_per_day, birth_defect):
    weight_expected = (age_months / 12 + 5)
    weight_ratio = weight_kg / weight_expected
    bmi = weight_kg / ((height_cm / 100) ** 2)

    weight_risk = max(0, (1 - weight_ratio) * 50)
    bmi_risk = 0
    if bmi < 14:
        bmi_risk = min(10, (14 - bmi) * 2)

    poverty_risk = (1 - poverty_index) * 15
    sanitation_risk = (1 - sanitation_index) * 15
    meals_risk = max(0, 2 - meals_per_day) * 5
    birth_defect_risk = 10 if birth_defect.lower() != "none" else 0
    socio_risk = min(poverty_risk + sanitation_risk + meals_risk + birth_defect_risk, 40)

    total_risk = weight_risk + bmi_risk + socio_risk
    total_risk = min(total_risk, 100)
    return round(total_risk, 2)

data['risk_percentage'] = data.apply(lambda row: calculate_risk_percentage(**row[['age_months', 'sex', 'height_cm', 'weight_kg', 'poverty_index', 'sanitation_index', 'meals_per_day', 'birth_defect']]), axis=1)


# ---------------- Encode categorical variables ----------------
le_sex = LabelEncoder()
data['sex_enc'] = le_sex.fit_transform(data['sex'])
le_birth = LabelEncoder()
data['birth_defect_enc'] = le_birth.fit_transform(data['birth_defect'])
le_target = LabelEncoder()
data['malnutrition_enc'] = le_target.fit_transform(data['malnutrition_status'])

features = ['age_months', 'sex_enc', 'height_cm', 'weight_kg',
            'poverty_index','sanitation_index','meals_per_day','birth_defect_enc']
target_rf = 'malnutrition_status'
target_xgb = 'malnutrition_enc'

X = data[features]
y_rf = data[target_rf]
y_xgb = data[target_xgb]

# ---------------- Train/Test Split ----------------
X_train, X_test, y_train_rf, y_test_rf, y_train_xgb, y_test_xgb = train_test_split(
    X, y_rf, y_xgb, test_size=0.2, random_state=42
)

# ---------------- Train RandomForest ----------------
rf_clf = RandomForestClassifier(n_estimators=200, random_state=42)
rf_clf.fit(X_train, y_train_rf)
y_pred_rf = rf_clf.predict(X_test)
acc_rf = accuracy_score(y_test_rf, y_pred_rf)
print(f"RandomForest Accuracy: {acc_rf:.2f}")
print("RandomForest Classification Report:\n", classification_report(y_test_rf, y_pred_rf))

# ---------------- Train XGBoost ----------------
xgb_clf = XGBClassifier(n_estimators=200, eval_metric='mlogloss', random_state=42)
xgb_clf.fit(X_train, y_train_xgb)
y_pred_xgb = xgb_clf.predict(X_test)
acc_xgb = accuracy_score(y_test_xgb, y_pred_xgb)
print(f"XGBoost Accuracy: {acc_xgb:.2f}")
print("XGBoost Classification Report:\n", classification_report(y_test_xgb, y_pred_xgb, target_names=le_target.classes_))

# ---------------- Feature Importance ----------------
def plot_feature_importance(model, feature_names, title="Feature Importance"):
    importances = model.feature_importances_
    feat_imp = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    feat_imp = feat_imp.sort_values(by='Importance', ascending=False)
    plt.figure(figsize=(10,6))
    sns.barplot(x='Importance', y='Feature', data=feat_imp, palette='viridis')
    plt.title(title)
    plt.show()

plot_feature_importance(rf_clf, features, title="RandomForest Feature Importance")
plot_feature_importance(xgb_clf, features, title="XGBoost Feature Importance")

# ---------------- Confusion Matrices ----------------
def plot_confusion_matrix(y_true, y_pred, classes, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.show()

plot_confusion_matrix(y_test_rf, y_pred_rf, rf_clf.classes_, title="RandomForest Confusion Matrix")
plot_confusion_matrix(y_test_xgb, y_pred_xgb, le_target.classes_, title="XGBoost Confusion Matrix")
joblib.dump(rf_clf, "rf_malnutrition_model.pkl")
joblib.dump(xgb_clf, "xgb_malnutrition_model.pkl")

# Save encoders too
joblib.dump(le_sex, "encoder_sex.pkl")
joblib.dump(le_birth, "encoder_birth.pkl")
joblib.dump(le_target, "encoder_target.pkl")