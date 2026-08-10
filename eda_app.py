import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import io
import sys
from scipy import stats

warnings.filterwarnings('ignore')

st.set_page_config(page_title="EDA Analyzer", layout="wide", initial_sidebar_state="expanded")

@st.cache_data
def load_data(uploaded_file):
    if uploaded_file.name.endswith('.csv'):
        return pd.read_csv(uploaded_file)
    elif uploaded_file.name.endswith(('.xlsx', '.xls')):
        return pd.read_excel(uploaded_file)
    elif uploaded_file.name.endswith('.json'):
        return pd.read_json(uploaded_file)
    elif uploaded_file.name.endswith('.parquet'):
        return pd.read_parquet(uploaded_file)
    else:
        st.error("Unsupported file format")
        return None

def run_eda(df, target_col=None):
    results = {}
    
    # 1. Overview
    results['overview'] = {
        'shape': df.shape,
        'memory_mb': df.memory_usage(deep=True).sum() / 1024**2,
        'dtypes': df.dtypes.value_counts().to_dict(),
        'columns': list(df.columns)
    }
    
    # 2. Missing values
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({'Count': missing, 'Percentage': missing_pct})
    missing_df = missing_df[missing_df['Count'] > 0].sort_values('Count', ascending=False)
    results['missing'] = missing_df
    
    # 3. Descriptive stats
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    results['numeric_cols'] = list(numeric_cols)
    results['categorical_cols'] = list(categorical_cols)
    results['numeric_stats'] = df[numeric_cols].describe().T if len(numeric_cols) > 0 else pd.DataFrame()
    
    cat_summary = {}
    for col in categorical_cols:
        cat_summary[col] = {
            'unique': df[col].nunique(),
            'top_values': df[col].value_counts().head(10).to_dict()
        }
    results['cat_summary'] = cat_summary
    
    # 4. Correlation
    if len(numeric_cols) > 1:
        results['correlation'] = df[numeric_cols].corr()
    else:
        results['correlation'] = None
    
    # 5. Target analysis
    if target_col and target_col in df.columns:
        target_analysis = {}
        if df[target_col].dtype in ['object', 'category']:
            target_analysis['type'] = 'categorical'
            target_analysis['counts'] = df[target_col].value_counts().to_dict()
            target_analysis['proportions'] = df[target_col].value_counts(normalize=True).round(4).to_dict()
        else:
            target_analysis['type'] = 'numeric'
            target_analysis['stats'] = df[target_col].describe().to_dict()
        results['target'] = target_analysis
        
        # Target vs numeric features
        target_vs_numeric = {}
        for col in numeric_cols:
            if col != target_col:
                target_vs_numeric[col] = df.groupby(target_col)[col].describe().to_dict()
        results['target_vs_numeric'] = target_vs_numeric
    
    # 6. Outliers
    outliers = {}
    for col in numeric_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        outlier_count = len(df[(df[col] < lower) | (df[col] > upper)])
        if outlier_count > 0:
            outliers[col] = {'count': outlier_count, 'percentage': round(outlier_count/len(df)*100, 2)}
    results['outliers'] = outliers
    
    return results

def plot_correlation_heatmap(corr_matrix):
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', 
                center=0, square=True, cbar_kws={'shrink': 0.8}, ax=ax)
    ax.set_title('Correlation Matrix')
    plt.tight_layout()
    return fig

def plot_distributions(df, numeric_cols, max_cols=6):
    cols_to_plot = numeric_cols[:max_cols]
    n = len(cols_to_plot)
    fig, axes = plt.subplots(n, 3, figsize=(15, 4*n))
    if n == 1:
        axes = axes.reshape(1, -1)
    for i, col in enumerate(cols_to_plot):
        # Histogram
        sns.histplot(data=df, x=col, kde=True, ax=axes[i, 0])
        axes[i, 0].set_title(f'{col} - Histogram')
        # Boxplot
        sns.boxplot(data=df, y=col, ax=axes[i, 1])
        axes[i, 1].set_title(f'{col} - Boxplot')
        # Q-Q plot
        stats.probplot(df[col].dropna(), dist="norm", plot=axes[i, 2])
        axes[i, 2].set_title(f'{col} - Q-Q Plot')
    plt.tight_layout()
    return fig

def plot_categorical(df, cat_cols, max_cols=6):
    cols_to_plot = cat_cols[:max_cols]
    figs = []
    for col in cols_to_plot:
        fig, ax = plt.subplots(figsize=(10, 5))
        value_counts = df[col].value_counts().head(20)
        sns.barplot(x=value_counts.values, y=value_counts.index, ax=ax)
        ax.set_title(f'{col} - Top 20 Categories')
        ax.set_xlabel('Count')
        plt.tight_layout()
        figs.append(fig)
    return figs

def plot_target_vs_numeric(df, target_col, numeric_cols, max_cols=6):
    cols_to_plot = [c for c in numeric_cols if c != target_col][:max_cols]
    figs = []
    for col in cols_to_plot:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        sns.boxplot(data=df, x=target_col, y=col, ax=axes[0])
        axes[0].set_title(f'{col} by {target_col}')
        sns.violinplot(data=df, x=target_col, y=col, ax=axes[1])
        axes[1].set_title(f'{col} distribution by {target_col}')
        plt.tight_layout()
        figs.append(fig)
    return figs

def plot_pairplot(df, numeric_cols, target_col=None):
    if len(df) > 5000:
        return None
    cols = list(numeric_cols[:4])
    if target_col and target_col in df.columns and target_col not in cols:
        cols.append(target_col)
    if len(cols) < 2:
        return None
    fig = sns.pairplot(df[cols].dropna(), hue=target_col if target_col in df.columns else None)
    return fig.fig

# Sidebar
st.sidebar.title("📊 EDA Analyzer")
st.sidebar.markdown("Upload a dataset to get comprehensive exploratory data analysis")

uploaded_file = st.sidebar.file_uploader(
    "Choose a file",
    type=['csv', 'xlsx', 'xls', 'json', 'parquet'],
    help="Supported formats: CSV, Excel, JSON, Parquet"
)

if uploaded_file:
    df = load_data(uploaded_file)
    
    if df is not None:
        st.sidebar.success(f"Loaded: {df.shape[0]} rows × {df.shape[1]} cols")
        
        # Target column selection
        target_col = st.sidebar.selectbox(
            "Target Column (optional)",
            [None] + list(df.columns),
            help="Select target for classification/regression analysis"
        )
        
        # Run EDA
        with st.spinner("Running EDA..."):
            results = run_eda(df, target_col)
        
        # Tabs for different sections
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "📋 Overview", "🔍 Missing Values", "📈 Statistics", 
            "🔗 Correlations", "🎯 Target Analysis", "📊 Visualizations"
        ])
        
        with tab1:
            st.header("Dataset Overview")
            col1, col2, col3 = st.columns(3)
            col1.metric("Rows", f"{results['overview']['shape'][0]:,}")
            col2.metric("Columns", f"{results['overview']['shape'][1]:,}")
            col3.metric("Memory (MB)", f"{results['overview']['memory_mb']:.2f}")
            
            st.subheader("Column Types")
            dtype_df = pd.DataFrame.from_dict(results['overview']['dtypes'], orient='index', columns=['Count'])
            st.dataframe(dtype_df)
            
            st.subheader("First 10 Rows")
            st.dataframe(df.head(10))
            
            st.subheader("Column Info")
            info_df = pd.DataFrame({
                'Column': df.columns,
                'Type': df.dtypes.values,
                'Non-Null': df.notnull().sum().values,
                'Null %': (df.isnull().sum() / len(df) * 100).round(2).values,
                'Unique': df.nunique().values
            })
            st.dataframe(info_df)
        
        with tab2:
            st.header("Missing Values Analysis")
            if len(results['missing']) > 0:
                st.dataframe(results['missing'].style.background_gradient(cmap='Reds', subset=['Percentage']))
                
                # Missing values heatmap
                fig, ax = plt.subplots(figsize=(12, 6))
                sns.heatmap(df.isnull(), cbar=False, yticklabels=False, cmap='viridis', ax=ax)
                ax.set_title('Missing Values Heatmap (Yellow = Missing)')
                st.pyplot(fig)
            else:
                st.success("✅ No missing values found!")
        
        with tab3:
            st.header("Descriptive Statistics")
            
            if len(results['numeric_stats']) > 0:
                st.subheader("Numeric Columns")
                st.dataframe(results['numeric_stats'].style.background_gradient(cmap='Blues'))
            
            if results['cat_summary']:
                st.subheader("Categorical Columns")
                for col, info in results['cat_summary'].items():
                    with st.expander(f"{col} ({info['unique']} unique values)"):
                        top_vals = pd.DataFrame.from_dict(info['top_values'], orient='index', columns=['Count'])
                        top_vals.index.name = 'Value'
                        st.dataframe(top_vals)
        
        with tab4:
            st.header("Correlation Analysis")
            if results['correlation'] is not None:
                fig = plot_correlation_heatmap(results['correlation'])
                st.pyplot(fig)
                
                st.subheader("Correlation Matrix")
                st.dataframe(results['correlation'].round(3).style.background_gradient(cmap='RdBu_r', axis=None, vmin=-1, vmax=1))
                
                # High correlations
                st.subheader("High Correlations (|r| > 0.7)")
                corr = results['correlation']
                high_corr = []
                for i in range(len(corr.columns)):
                    for j in range(i+1, len(corr.columns)):
                        val = corr.iloc[i, j]
                        if abs(val) > 0.7:
                            high_corr.append({'Feature 1': corr.columns[i], 'Feature 2': corr.columns[j], 'Correlation': round(val, 3)})
                if high_corr:
                    st.dataframe(pd.DataFrame(high_corr))
                else:
                    st.info("No correlations above 0.7 threshold")
            else:
                st.info("Need at least 2 numeric columns for correlation analysis")
        
        with tab5:
            st.header("Target Analysis")
            if 'target' in results:
                target = results['target']
                st.subheader(f"Target: {target_col}")
                st.write(f"Type: {target['type']}")
                
                if target['type'] == 'categorical':
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Class Distribution**")
                        counts_df = pd.DataFrame.from_dict(target['counts'], orient='index', columns=['Count'])
                        st.dataframe(counts_df)
                    with col2:
                        st.write("**Class Proportions**")
                        props_df = pd.DataFrame.from_dict(target['proportions'], orient='index', columns=['Proportion'])
                        st.dataframe(props_df)
                    
                    # Bar chart
                    fig, ax = plt.subplots(figsize=(8, 4))
                    counts = pd.Series(target['counts'])
                    counts.plot(kind='bar', ax=ax)
                    ax.set_title(f'{target_col} Distribution')
                    plt.tight_layout()
                    st.pyplot(fig)
                else:
                    stats_df = pd.DataFrame.from_dict(target['stats'], orient='index', columns=['Value'])
                    st.dataframe(stats_df)
                
                # Target vs numeric features
                if 'target_vs_numeric' in results and results['target_vs_numeric']:
                    st.subheader("Target vs Numeric Features")
                    for feat, stats_dict in list(results['target_vs_numeric'].items())[:6]:
                        with st.expander(f"{feat}"):
                            st.dataframe(pd.DataFrame(stats_dict))
            else:
                st.info("Select a target column in the sidebar to see target analysis")
        
        with tab6:
            st.header("Visualizations")
            
            # Distributions
            if results['numeric_cols']:
                st.subheader("Numeric Distributions")
                fig = plot_distributions(df, results['numeric_cols'])
                st.pyplot(fig)
            
            # Categorical
            if results['categorical_cols']:
                st.subheader("Categorical Distributions")
                cat_figs = plot_categorical(df, results['categorical_cols'])
                for fig in cat_figs:
                    st.pyplot(fig)
            
            # Target vs numeric
            if 'target' in results and results['numeric_cols']:
                st.subheader("Target vs Numeric Features")
                target_figs = plot_target_vs_numeric(df, target_col, results['numeric_cols'])
                for fig in target_figs:
                    st.pyplot(fig)
            
            # Pairplot
            if results['numeric_cols'] and len(results['numeric_cols']) > 1:
                st.subheader("Pairplot")
                pairplot_fig = plot_pairplot(df, results['numeric_cols'], target_col)
                if pairplot_fig:
                    st.pyplot(pairplot_fig)
                else:
                    st.info("Pairplot skipped (dataset > 5000 rows or insufficient numeric columns)")
            
            # Outliers
            if results['outliers']:
                st.subheader("Outlier Detection (IQR Method)")
                outlier_df = pd.DataFrame.from_dict(results['outliers'], orient='index')
                st.dataframe(outlier_df.style.background_gradient(cmap='Oranges', subset=['percentage']))
else:
    st.title("📊 EDA Analyzer")
    st.markdown("""
    Upload a dataset to get comprehensive exploratory data analysis including:
    
    - **Dataset Overview**: Shape, memory usage, column types, sample data
    - **Missing Values**: Count, percentage, heatmap visualization
    - **Statistics**: Descriptive stats for numeric & categorical columns
    - **Correlations**: Heatmap, high correlation pairs
    - **Target Analysis**: Class distribution, target vs features (if target selected)
    - **Visualizations**: Distributions, boxplots, Q-Q plots, pairplots
    - **Outlier Detection**: IQR-based outlier identification
    
    **Supported formats**: CSV, Excel (.xlsx, .xls), JSON, Parquet
    """)
    
    st.info("👈 Upload a file using the sidebar to get started")