import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import matplotlib.pyplot as plt

class TextClassificationSVM:
    def __init__(self):
        self.tfidf_vectorizer = None
        self.best_svm = None
        
    def create_data(self):
        """Create comprehensive sample data"""
        texts = [
            # Technology (0)
            "Machine learning algorithms process large datasets efficiently",
            "Cloud computing provides scalable infrastructure solutions",
            "Artificial intelligence transforms business operations",
            "Software development requires programming expertise",
            "Data science involves statistical analysis and modeling",
            "Cybersecurity protects against digital threats",
            "Mobile applications enhance user experience",
            "Database management systems store information",
            "Network protocols enable internet communication",
            "Computer graphics render realistic images",
            
            # Sports (1)
            "Football teams compete in championship tournaments",
            "Basketball players demonstrate athletic skills",
            "Tennis matches require physical endurance",
            "Soccer is popular worldwide among fans",
            "Olympic athletes train for years",
            "Baseball games involve strategic planning",
            "Swimming competitions test speed and technique",
            "Golf tournaments showcase precision and skill",
            "Hockey players skate at high speeds",
            "Track and field events measure athletic performance",
            
            # Health (2)
            "Regular exercise improves cardiovascular health",
            "Balanced nutrition supports immune system function",
            "Medical research develops new treatments",
            "Preventive care reduces disease risk",
            "Mental health awareness promotes wellbeing",
            "Vaccination programs prevent infectious diseases",
            "Physical therapy aids injury recovery",
            "Healthy lifestyle choices extend longevity",
            "Medical diagnosis requires clinical expertise",
            "Healthcare systems provide patient care",
            
            # Business (3)
            "Financial markets fluctuate based on economic indicators",
            "Marketing strategies increase brand awareness",
            "Investment portfolios diversify risk exposure",
            "Corporate governance ensures ethical practices",
            "Supply chain management optimizes operations",
            "Customer service builds client relationships",
            "Business analytics drive strategic decisions",
            "Entrepreneurship creates innovative solutions",
            "Economic growth stimulates job creation",
            "Market research identifies consumer trends"
        ]
        
        labels = [0]*10 + [1]*10 + [2]*10 + [3]*10
        categories = ['Technology', 'Sports', 'Health', 'Business']
        return texts, labels, categories
    
    def run_analysis(self):
        """Complete SVM analysis pipeline"""
        print("=== SVM Text Classification Analysis ===\n")
        
        # Data preparation
        texts, labels, categories = self.create_data()
        print(f"Dataset: {len(texts)} samples, {len(categories)} categories")
        
        # Feature extraction
        self.tfidf_vectorizer = TfidfVectorizer(max_features=500, stop_words='english', ngram_range=(1,2))
        X = self.tfidf_vectorizer.fit_transform(texts)
        print(f"Features: {X.shape[1]} TF-IDF features")
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.25, random_state=42, stratify=labels)
        
        # Model training and tuning
        param_grid = {'C': [0.1, 1, 10], 'kernel': ['linear', 'rbf']}
        grid_search = GridSearchCV(SVC(random_state=42), param_grid, cv=5, scoring='accuracy')
        grid_search.fit(X_train, y_train)
        self.best_svm = grid_search.best_estimator_
        
        print(f"Best SVM: {grid_search.best_params_}")
        print(f"CV Score: {grid_search.best_score_:.3f}")
        
        # Model comparison
        models = [
            (SVC(kernel='linear', random_state=42), 'SVM Linear'),
            (SVC(kernel='rbf', random_state=42), 'SVM RBF'),
            (self.best_svm, 'SVM Optimized'),
            (RandomForestClassifier(n_estimators=100, random_state=42), 'Random Forest')
        ]
        
        results = []
        for model, name in models:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            accuracy = accuracy_score(y_test, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
            
            results.append({
                'Model': name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'CV_Mean': cv_scores.mean()
            })
        
        # Results display
        results_df = pd.DataFrame(results)
        print("\n=== Model Performance ===")
        print(results_df.round(3))
        
        # Classification report
        y_pred_best = self.best_svm.predict(X_test)
        print(f"\n=== Best Model Classification Report ===")
        print(classification_report(y_test, y_pred_best, target_names=categories))
        
        # Save and visualize
        results_df.to_csv('d:/srk/svm_results.csv', index=False)
        self.create_plot(results_df)
        
        return results_df
    
    def create_plot(self, df):
        """Create performance visualization"""
        fig, ax = plt.subplots(figsize=(10, 6))
        x = range(len(df))
        width = 0.2
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        colors = ['blue', 'green', 'red', 'orange']
        
        for i, (metric, color) in enumerate(zip(metrics, colors)):
            ax.bar([j + i*width for j in x], df[metric], width, label=metric, color=color, alpha=0.7)
        
        ax.set_xlabel('Models')
        ax.set_ylabel('Score')
        ax.set_title('SVM Text Classification Performance')
        ax.set_xticks([j + width*1.5 for j in x])
        ax.set_xticklabels(df['Model'], rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('d:/srk/svm_performance.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("Visualization saved: svm_performance.png")

def main():
    classifier = TextClassificationSVM()
    classifier.run_analysis()
    print("\n✓ SVM Text Classification Complete!")

if __name__ == "__main__":
    main()