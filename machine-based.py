import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, ConfusionMatrixDisplay, 
                             roc_auc_score, roc_curve, classification_report)
import warnings
warnings.filterwarnings('ignore')

#Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

def load_credit_data():
    """
    Loads credit risk dataset. Replace with your actual data loading.
    Expected columns: 
    - Numerical: age, income, loan_amount, credit_score, debt_to_income, etc.
    - Categorical: employment_type, education, marital_status, etc.
    - Target: default (0 = No Default, 1 = Default)
    """
    try:
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/german/german.data"
        columns = [
            'checking_account', 'duration', 'credit_history', 'purpose',
            'credit_amount', 'savings_account', 'employment', 'installment_rate',
            'personal_status', 'debtors', 'residence', 'property',
            'age', 'other_installments', 'housing', 'existing_credits',
            'job', 'dependents', 'telephone', 'foreign_worker', 'credit_risk'
        ]
        data = pd.read_csv(url, delimiter=' ', names=columns)
        
        #Convert target: 1 = Good, 2 = Bad -> 0 = Good, 1 = Bad
        data['default'] = data['credit_risk'].map({1: 0, 2: 1})
        data.drop('credit_risk', axis=1, inplace=True)
        
        print(f" Dataset loaded successfully: {data.shape[0]} rows, {data.shape[1]} columns")
        
    except:
        print("  Using synthetic data for demonstration. Replace with your actual dataset.")
        #Create synthetic data
        np.random.seed(42)
        n_samples = 1000
        
        data = pd.DataFrame({
            'age': np.random.randint(20, 70, n_samples),
            'income': np.random.normal(50000, 20000, n_samples).clip(20000, 150000),
            'credit_score': np.random.randint(300, 850, n_samples),
            'loan_amount': np.random.normal(20000, 10000, n_samples).clip(1000, 100000),
            'debt_to_income': np.random.uniform(0.1, 0.8, n_samples),
            'employment_years': np.random.exponential(5, n_samples).clip(0, 30),
            'savings_balance': np.random.choice(['Low', 'Medium', 'High'], n_samples),
            'purpose': np.random.choice(['Car', 'Home', 'Education', 'Business', 'Other'], n_samples),
            'default': np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
        })
    
    return data

#Load dataset
df = load_credit_data()
print("\n Dataset Preview:")
print(df.head())
print(f"\n Class Distribution:\n{df['default'].value_counts(normalize=True).round(3)}")

#Data Processing
def preprocess_data(df):
    """Preprocess the credit risk dataset."""
    df_processed = df.copy()
    
    #Handle missing values (if any)
    if df_processed.isnull().sum().any():
        print(f"Missing values found:\n{df_processed.isnull().sum()}")
        #Numerical: fill with median
        num_cols = df_processed.select_dtypes(include=[np.number]).columns
        df_processed[num_cols] = df_processed[num_cols].fillna(df_processed[num_cols].median())
        
        #Categorical: fill with mode
        cat_cols = df_processed.select_dtypes(include=['object']).columns
        for col in cat_cols:
            df_processed[col] = df_processed[col].fillna(df_processed[col].mode()[0])
    
    #Encode categorical variables
    label_encoders = {}
    cat_cols = df_processed.select_dtypes(include=['object']).columns
    
    for col in cat_cols:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col].astype(str))
        label_encoders[col] = le
    
    #Feature scaling (for Logistic Regression)
    scaler = StandardScaler()
    numerical_features = df_processed.select_dtypes(include=[np.number]).columns.drop('default')
    df_processed[numerical_features] = scaler.fit_transform(df_processed[numerical_features])
    
    return df_processed, scaler, label_encoders

#Apply preprocessing
df_processed, scaler, label_encoders = preprocess_data(df)

#Failure Selection
#Separate features and target
X = df_processed.drop('default', axis=1)
y = df_processed['default']

print(f"\n🔧 Preprocessed Data Shape: {X.shape}")
print(f"Features: {list(X.columns)}")

#Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\n Train/Test Split:")
print(f"Training samples: {X_train.shape[0]} ({X_train.shape[0]/len(df)*100:.1f}%)")
print(f"Test samples: {X_test.shape[0]} ({X_test.shape[0]/len(df)*100:.1f}%)")
print(f"Default rate in train: {y_train.mean():.3f}")
print(f"Default rate in test: {y_test.mean():.3f}")

#Model Intrepretation
def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """Train and evaluate Logistic Regression and Random Forest models."""
    
    #Initialize models
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, 
            random_state=42,
            class_weight='balanced'  # Handle class imbalance
        ),
        'Random Forest': RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n Training {name}...")
        
        #Train model
        model.fit(X_train, y_train)
        
        #Make predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        #Calculate metrics
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, zero_division=0),
            'Recall': recall_score(y_test, y_pred),
            'F1-Score': f1_score(y_test, y_pred),
            'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
        }
        
        #Cross-validation score
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
        metrics['CV ROC-AUC Mean'] = cv_scores.mean()
        metrics['CV ROC-AUC Std'] = cv_scores.std()
        
        #Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        metrics['Confusion Matrix'] = cm
        metrics['TP'] = tp
        metrics['TN'] = tn
        metrics['FP'] = fp
        metrics['FN'] = fn
        
        #Store results
        results[name] = {
            'model': model,
            'metrics': metrics,
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'cv_scores': cv_scores
        }
        
        print(f" {name} trained successfully")
        print(f"   Accuracy: {metrics['Accuracy']:.3f}")
        print(f"   ROC-AUC: {metrics['ROC-AUC']:.3f}")
    
    return results

#Train models
results = train_and_evaluate_models(X_train, X_test, y_train, y_test)

#Result Comparison
print("\n" + "="*60)
print(" MODEL PERFORMANCE COMPARISON")
print("="*60)

comparison_df = pd.DataFrame({
    model: results[model]['metrics'] for model in results.keys()
}).T

#Select key metrics for display
display_metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 'CV ROC-AUC Mean']
print(comparison_df[display_metrics].round(3))

#Visualization
def create_visualizations(results, y_test):
    """Create comprehensive visualizations for model comparison."""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Credit Risk Prediction: Model Performance Analysis', fontsize=16, fontweight='bold')
    
    #Performance Metrics Bar Chart
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    x = np.arange(len(metrics))
    width = 0.35
    
    for idx, model_name in enumerate(results.keys()):
        model_metrics = results[model_name]['metrics']
        values = [model_metrics[m] for m in metrics]
        axes[0, 0].bar(x + (idx * width) - width/2, values, width, 
                       label=model_name, alpha=0.8)
    
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(metrics)
    axes[0, 0].set_ylabel('Score')
    axes[0, 0].set_title('Performance Metrics Comparison')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    #ROC Curves
    colors = ['blue', 'green']
    for idx, (model_name, result) in enumerate(results.items()):
        fpr, tpr, _ = roc_curve(y_test, result['probabilities'])
        auc_score = result['metrics']['ROC-AUC']
        axes[0, 1].plot(fpr, tpr, color=colors[idx], 
                        label=f'{model_name} (AUC = {auc_score:.3f})', linewidth=2)
    
    axes[0, 1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].set_title('ROC Curves')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    #Confusion Matrices
    for idx, (model_name, result) in enumerate(results.items()):
        cm = result['metrics']['Confusion Matrix']
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, 
                                      display_labels=['No Default', 'Default'])
        disp.plot(ax=axes[0, 2] if idx == 0 else axes[1, 0], 
                  cmap='Blues' if idx == 0 else 'Greens', 
                  colorbar=False)
        (axes[0, 2] if idx == 0 else axes[1, 0]).set_title(f'{model_name} - Confusion Matrix')
    
    #Feature Importance (Random Forest only)
    if 'Random Forest' in results:
        rf_model = results['Random Forest']['model']
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False).head(10)
        
        axes[1, 1].barh(range(len(feature_importance)), 
                       feature_importance['importance'],
                       color='coral', alpha=0.7)
        axes[1, 1].set_yticks(range(len(feature_importance)))
        axes[1, 1].set_yticklabels(feature_importance['feature'])
        axes[1, 1].set_xlabel('Importance Score')
        axes[1, 1].set_title('Top 10 Features - Random Forest')
        axes[1, 1].invert_yaxis()
    
    #Probability Distribution
    for idx, (model_name, result) in enumerate(results.items()):
        sns.kdeplot(result['probabilities'][y_test == 0], 
                   ax=axes[1, 2], label=f'{model_name} - No Default', 
                   fill=True, alpha=0.3)
        sns.kdeplot(result['probabilities'][y_test == 1], 
                   ax=axes[1, 2], label=f'{model_name} - Default', 
                   fill=True, alpha=0.3)
    
    axes[1, 2].set_xlabel('Predicted Probability of Default')
    axes[1, 2].set_ylabel('Density')
    axes[1, 2].set_title('Probability Distribution by Actual Class')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    return fig

#Generate visualizations
print("\n📈 Generating visualizations...")
fig = create_visualizations(results, y_test)

#Model Interpretation
def interpret_models(results, X_train):
    """Provide interpretation insights for both models."""
    
    print("\n" + "="*60)
    print("🔍 MODEL INTERPRETATION")
    print("="*60)
    
    #Logistic Regression Coefficients
    if 'Logistic Regression' in results:
        lr_model = results['Logistic Regression']['model']
        coefficients = pd.DataFrame({
            'Feature': X_train.columns,
            'Coefficient': lr_model.coef_[0],
            'Abs_Value': np.abs(lr_model.coef_[0])
        }).sort_values('Abs_Value', ascending=False)
        
        print("\n Logistic Regression - Top 5 Important Features:")
        print(coefficients.head(5).to_string(index=False))
        
        print("\n Interpretation:")
        print("Positive coefficients increase default probability")
        print("Negative coefficients decrease default probability")
    
    #Random Forest Feature Importance
    if 'Random Forest' in results:
        rf_model = results['Random Forest']['model']
        importance_df = pd.DataFrame({
            'Feature': X_train.columns,
            'Importance': rf_model.feature_importances_
        }).sort_values('Importance', ascending=False)
        
        print("\n🌲 Random Forest - Top 5 Important Features:")
        print(importance_df.head(5).to_string(index=False))
    
    #Business implications
    print("\n BUSINESS IMPLICATIONS:")
    print("1. Higher recall is critical to minimize false negatives (missed defaults)")
    print("2. Precision should be balanced to avoid excessive false positives")
    print("3. Random Forest typically offers better performance but is less interpretable")
    print("4. Logistic Regression provides clear feature relationships for regulatory compliance")

# Interpret models
interpret_models(results, X_train)

#Save results
def save_results(results, df, filename='credit_risk_results.csv'):
    """Save model results and predictions for further analysis."""
    
    #Create comprehensive results dataframe
    all_predictions = pd.DataFrame({
        'Actual': y_test.values,
        'LR_Predicted': results['Logistic Regression']['predictions'],
        'LR_Probability': results['Logistic Regression']['probabilities'],
        'RF_Predicted': results['Random Forest']['predictions'],
        'RF_Probability': results['Random Forest']['probabilities']
    }, index=y_test.index)
    
    #Add original features for analysis
    results_df = pd.concat([X_test, all_predictions], axis=1)
    
    #Save to CSV
    results_df.to_csv(filename, index=False)
    print(f"\n Results saved to '{filename}'")
    
    return results_df

#Save results
results_df = save_results(results, df)

#FINAL SUMMARY
print("\n" + "="*60)
print("RESEARCH QUESTION ANSWER")
print("="*60)

best_model = max(results.keys(), key=lambda x: results[x]['metrics']['ROC-AUC'])
best_auc = results[best_model]['metrics']['ROC-AUC']

print(f"\nQuestion: 'How do machine learning classification algorithms compare in predicting")
print(f"credit risk, and which approach offers a more reliable and interpretable")
print(f"solution for financial institutions?'")
print(f"\nAnswer: Based on our analysis, {best_model} achieved the highest ROC-AUC score")
print(f"({best_auc:.3f}), indicating better discriminatory power between defaulters")
print(f"and non-defaulters.")

print(f"\n🔑 Key Findings:")
print(f"1. {best_model} provides the most accurate predictions")
print(f"2. Logistic Regression offers better interpretability for regulatory requirements")
print(f"3. Both models effectively identify high-risk applicants")
print(f"4. Feature importance analysis reveals key risk factors")

print(f"\n🏦 Recommendation: For financial institutions needing both accuracy and")
print(f"interpretability, consider using Logistic Regression for explainable decisions")
print(f"and Random Forest for initial risk screening.")