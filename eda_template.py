import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

def run_eda(df, target_col=None, output_dir='eda_output'):
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 60)
    print("EXPLORATORY DATA ANALYSIS REPORT")
    print("=" * 60)
    
    # 1. Basic Info
    print("\n1. DATASET OVERVIEW")
    print("-" * 40)
    print(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print("\nColumn types:")
    print(df.dtypes.value_counts())
    
    # 2. Missing Values
    print("\n2. MISSING VALUES")
    print("-" * 40)
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({'Count': missing, 'Percentage': missing_pct})
    missing_df = missing_df[missing_df['Count'] > 0].sort_values('Count', ascending=False)
    if len(missing_df) > 0:
        print(missing_df)
    else:
        print("No missing values found")
    
    # 3. Descriptive Statistics
    print("\n3. DESCRIPTIVE STATISTICS")
    print("-" * 40)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        print(df[numeric_cols].describe().T)
    
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    if len(categorical_cols) > 0:
        print("\nCategorical columns summary:")
        for col in categorical_cols:
            print(f"\n{col}: {df[col].nunique()} unique values")
            print(df[col].value_counts().head(10))
    
    # 4. Correlation Matrix (numeric only)
    if len(numeric_cols) > 1:
        print("\n4. CORRELATION MATRIX")
        print("-" * 40)
        corr = df[numeric_cols].corr()
        print(corr.round(2))
        
        # Heatmap
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', 
                    center=0, square=True, cbar_kws={'shrink': 0.8})
        plt.title('Correlation Matrix')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 5. Target Analysis (if provided)
    if target_col and target_col in df.columns:
        print(f"\n5. TARGET ANALYSIS: {target_col}")
        print("-" * 40)
        if df[target_col].dtype in ['object', 'category']:
            print(df[target_col].value_counts())
            print(df[target_col].value_counts(normalize=True).round(4))
        else:
            print(df[target_col].describe())
        
        # Target vs Features
        for col in numeric_cols:
            if col != target_col:
                plt.figure(figsize=(10, 4))
                plt.subplot(1, 2, 1)
                sns.boxplot(data=df, x=target_col, y=col)
                plt.title(f'{col} by {target_col}')
                plt.subplot(1, 2, 2)
                sns.violinplot(data=df, x=target_col, y=col)
                plt.title(f'{col} distribution by {target_col}')
                plt.tight_layout()
                plt.savefig(f'{output_dir}/target_vs_{col}.png', dpi=300, bbox_inches='tight')
                plt.close()
    
    # 6. Distribution Plots
    print("\n6. DISTRIBUTION ANALYSIS")
    print("-" * 40)
    for col in numeric_cols[:10]:  # Limit to first 10 numeric columns
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 3, 1)
        sns.histplot(data=df, x=col, kde=True)
        plt.title(f'{col} - Histogram')
        plt.subplot(1, 3, 2)
        sns.boxplot(data=df, y=col)
        plt.title(f'{col} - Boxplot')
        plt.subplot(1, 3, 3)
        stats.probplot(df[col].dropna(), dist="norm", plot=plt)
        plt.title(f'{col} - Q-Q Plot')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/dist_{col}.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 7. Categorical Distributions
    for col in categorical_cols[:10]:
        plt.figure(figsize=(10, 5))
        value_counts = df[col].value_counts().head(20)
        sns.barplot(x=value_counts.values, y=value_counts.index)
        plt.title(f'{col} - Top 20 Categories')
        plt.xlabel('Count')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/cat_{col}.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 8. Pairplot (sample if large)
    if len(numeric_cols) > 1 and len(df) <= 5000:
        print("\n7. PAIRPLOT (sample)")
        print("-" * 40)
        sample_cols = list(numeric_cols[:5])
        if target_col in sample_cols:
            sample_cols.remove(target_col)
        sample_cols = sample_cols[:4]
        if target_col and target_col in df.columns:
            sample_cols.append(target_col)
        sns.pairplot(df[sample_cols].dropna(), hue=target_col if target_col in df.columns else None)
        plt.savefig(f'{output_dir}/pairplot.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    # 9. Outlier Detection
    print("\n8. OUTLIER DETECTION (IQR method)")
    print("-" * 40)
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower) | (df[col] > upper)]
        if len(outliers) > 0:
            print(f"{col}: {len(outliers)} outliers ({len(outliers)/len(df)*100:.2f}%)")
    
    # 10. Feature Engineering Suggestions
    print("\n9. FEATURE ENGINEERING SUGGESTIONS")
    print("-" * 40)
    print("- Date/time columns: extract year, month, day, weekday, hour")
    print("- High cardinality categoricals: target encoding, frequency encoding")
    print("- Skewed numeric: log transform, Box-Cox, Yeo-Johnson")
    print("- Missing values: median/mode imputation, indicator features")
    print("- Interactions: polynomial features, feature crosses")
    
    print(f"\n{'='*60}")
    print(f"EDA complete! Plots saved to: {output_dir}/")
    print(f"{'='*60}")

if __name__ == "__main__":
    import sys
    from scipy import stats
    
    # Usage: python eda_template.py your_data.csv [target_column]
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        target = sys.argv[2] if len(sys.argv) > 2 else None
        df = pd.read_csv(file_path)
        run_eda(df, target_col=target)
    else:
        print("Usage: python eda_template.py <csv_file> [target_column]")
        print("Example: python eda_template.py data.csv target")