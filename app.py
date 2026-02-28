import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report, confusion_matrix, silhouette_score, mean_absolute_error, precision_score, recall_score, f1_score

# --- Page Config ---
st.set_page_config(
    page_title="DataForge AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Premium Design System ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    /* Global Reset */
    html, body {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Specific text elements only - avoiding divs and spans where icons might live */
    h1, h2, h3, h4, h5, h6, p, a, li, button, input, label {
        font-family: 'Outfit', sans-serif !important;
    }
    
    /* Main Background */
    .stApp {
        background: radial-gradient(circle at top right, #1a1c29 0%, #0d0f15 100%);
        color: #e0e6ed;
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: #0d0f15;
        border-right: 1px solid rgba(255, 255, 255, 0.05);
    }
    
    /* Custom Card Style for Containers */
    .css-1r6slb0, .stDataFrame, .stPlotlyChart {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px !important;
        backdrop-filter: blur(10px);
        padding: 20px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: white;
        letter-spacing: -0.5px;
        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
    }
    h1 { font-weight: 700; background: linear-gradient(90deg, #818cf8, #c4b5fd); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
        color: white;
        border: none;
        padding: 0.6rem 1.2rem;
        border-radius: 10px;
        font-weight: 500;
        letter-spacing: 0.5px;
        width: 100%;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        text-transform: uppercase;
        font-size: 0.9rem;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 16px rgba(99, 102, 241, 0.4);
        background: linear-gradient(135deg, #4f46e5 0%, #4338ca 100%);
    }
    
    /* Sidebar Headers */
    .sidebar-header {
        font-size: 1.2rem;
        font-weight: 600;
        color: #a5b4fc;
        margin-bottom: 10px;
        margin-top: 20px;
        border-bottom: 2px solid rgba(99, 102, 241, 0.3);
        padding-bottom: 5px;
    }
    
    /* Metrics */
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, rgba(255,255,255,0.05), rgba(255,255,255,0.01));
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 15px;
    }
    [data-testid="metric-value"] {
        font-size: 2rem !important;
        font-weight: 700;
        color: #818cf8;
    }
    
    /* Inputs */
    .stSelectbox > div > div, .stMultiSelect > div > div {
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 8px;
        color: #e0e6ed;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: transparent;
        color: #a5b4fc;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# --- Helper Functions ---
# Cache removed to ensure fresh data
def load_data(path):
    return pd.read_csv(path)

def auto_clean_data(df, target=None, task=None):
    steps = []
    df_clean = df.copy()
    
    # 1. Drop duplicates
    initial_rows = len(df_clean)
    df_clean.drop_duplicates(inplace=True)
    if len(df_clean) < initial_rows:
        steps.append(f"Removed {initial_rows - len(df_clean)} duplicate rows.")
    
    # 2. Separate Numeric & Categorical columns
    num_cols = df_clean.select_dtypes(include=['float64', 'int64']).columns
    cat_cols = df_clean.select_dtypes(include=['object', 'category']).columns
    
    # 3. Handle Missing Values
    imputer_num = SimpleImputer(strategy='mean')
    imputer_cat = SimpleImputer(strategy='most_frequent')
    
    if len(num_cols) > 0 and df_clean[num_cols].isnull().sum().sum() > 0:
        cleaned_num = imputer_num.fit_transform(df_clean[num_cols])
        df_clean[num_cols] = cleaned_num
        steps.append("Imputed missing numeric values with Mean.")
        
    if len(cat_cols) > 0 and df_clean[cat_cols].isnull().sum().sum() > 0:
        cleaned_cat = imputer_cat.fit_transform(df_clean[cat_cols])
        df_clean[cat_cols] = cleaned_cat
        steps.append("Imputed missing text values with Mode.")
        
    # 4. Feature Encoding (Label Encoding for Categories)
    le = LabelEncoder()
    for col in cat_cols:
        # Avoid encoding target double time if it's in cat_cols
        if col != target:
            df_clean[col] = le.fit_transform(df_clean[col].astype(str))
            steps.append(f"Auto-encoded text column '{col}'.")
            
    # 5. Target Variable Specific Handling SAME AS BEFORE
    if target and target in df_clean.columns:
        if task == "Classification":
            if df_clean[target].dtype == float:
                 unique_count = df_clean[target].nunique()
                 if unique_count > 20: 
                     steps.append(f"⚠️ Warning: Target '{target}' looks continuous ({unique_count} unique vals). Treating as classes.")
                
            y_le = LabelEncoder()
            df_clean[target] = y_le.fit_transform(df_clean[target])
            steps.append(f"Formatted target '{target}' for Classification.")

    if not steps:
        steps.append("Data is pristine! No cleaning needed.")
        
    return df_clean, steps

import json
from datetime import datetime

# --- Report Management ---
REPORT_FILE = "reports_db.json"

def load_reports():
    if os.path.exists(REPORT_FILE):
        with open(REPORT_FILE, "r") as f:
            return json.load(f)
    return []

def save_report(entry):
    reports = load_reports()
    reports.append(entry)
    with open(REPORT_FILE, "w") as f:
        json.dump(reports, f, indent=4)

# --- Main App ---
def main():
    # Sidebar
    st.sidebar.markdown("<div class='sidebar-header'>📂 Data Hub</div>", unsafe_allow_html=True)
    
    if st.sidebar.button("🔄 Refresh Data Cache"):
        st.cache_data.clear()
        st.rerun()

    if not os.path.exists('Datasets'):
        st.sidebar.error("❌ 'Datasets' folder missing!")
        return
        
    files = [f for f in os.listdir('Datasets') if f.endswith('.csv')]
    selected_file = st.sidebar.selectbox("Select Dataset", files)
    
    # Report History Sidebar
    st.sidebar.markdown("<div class='sidebar-header'>📜 Past Reports</div>", unsafe_allow_html=True)
    history = load_reports()
    if history:
        for i, rep in enumerate(reversed(history)):
            timestamp = rep.get('timestamp', 'Unknown Date')
            task_name = rep.get('task', 'Analysis')
            with st.sidebar.expander(f"{timestamp} - {task_name}"):
                st.caption(f"Dataset: {rep.get('dataset', 'Unknown')}")
                st.write(f"**Notes:** {rep.get('notes', 'No notes')}")
                st.write(f"**Metrics:** {rep.get('metrics', 'N/A')}")
    else:
        st.sidebar.info("No reports saved yet.")
    
    if selected_file:
        file_path = os.path.join('Datasets', selected_file)
        try:
            df_original = load_data(file_path)
            
            # Main Layout
            col1, col2 = st.columns([3, 1])
            with col1:
                st.title("DataForge AI")
                st.markdown(f"**active session:** `{selected_file}`")
                
            with col2:
                st.metric("Rows", df_original.shape[0])
                
            # Data Preview
            with st.expander("🔍 Inspect Raw Data", expanded=True):
                st.dataframe(df_original.head(), use_container_width=True)
                
            st.sidebar.markdown("<div class='sidebar-header'>🎯 Blueprint</div>", unsafe_allow_html=True)
            task = st.sidebar.radio("Analysis Type", ["Clustering", "Regression", "Classification"], 
                                    index=0, help="Choose what you want to achieve with this data.")
            
            # Task Config
            target = None
            features = []
            
            st.sidebar.markdown("<div class='sidebar-header'>⚙️ Configuration</div>", unsafe_allow_html=True)
            
            if task in ["Regression", "Classification"]:
                all_cols = df_original.columns.tolist()
                target = st.sidebar.selectbox("Target Variable (Y)", all_cols, 
                                            index=len(all_cols)-1, 
                                            help="The column you want to predict.")
                
                # Smart default: remove target from features
                available_feats = [c for c in all_cols if c != target]
                features = st.sidebar.multiselect("Features (X)", available_feats, default=available_feats[:5])
            
            else: # Clustering
                all_cols = df_original.select_dtypes(include=np.number).columns.tolist()
                features = st.sidebar.multiselect("Clustering Factors", all_cols, default=all_cols[:3])

            # Action Area
            st.write("")
            st.write("")
            # Action Area
            st.write("")
            st.write("")
            
            # Use Session State to keep the analysis visible after "Save Report" reloads the page
            if st.sidebar.button("🚀 Initialize Pipeline"):
                st.session_state['run_analysis'] = True
                
            if st.session_state.get('run_analysis', False):
                
                if not features:
                    st.error("Please select at least one feature!")
                    return
                    
                with st.spinner("🔄 Processing pipeline..."):
                    
                    # --- Step 1: Data Preparation ---
                    st.markdown("### 🛠️ Data Engineering Pipeline")
                    
                    # Subset Data
                    subset_cols = features + ([target] if target else [])
                    working_df = df_original.dropna(subset=[target]) if target else df_original 
                    working_df = working_df[subset_cols].copy()
                    
                    # 1. Capture Initial State
                    initial_shape = working_df.shape
                    initial_missing = working_df.isnull().sum().sum()
                    initial_dupes = working_df.duplicated().sum()
                    
                    # Intelligent Cleaning
                    clean_df, clean_steps = auto_clean_data(working_df, target, task)
                    
                    # 2. Capture Final State
                    final_shape = clean_df.shape
                    final_missing = clean_df.isnull().sum().sum()
                    
                    # 3. Display Metrics (Before vs After)
                    st.markdown("#### 📊 Data Transformation Summary")
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Rows", final_shape[0], delta=final_shape[0] - initial_shape[0])
                    c2.metric("Columns", final_shape[1], delta=final_shape[1] - initial_shape[1])
                    c3.metric("Missing Values", final_missing, delta=int(final_missing - initial_missing), delta_color="inverse")
                    c4.metric("Duplicates Removed", int(initial_dupes), delta=int(-initial_dupes), delta_color="inverse")
                    
                    st.divider()
                    
                    # Display Steps with style
                    with st.expander("📝 View Detailed Cleaning Logs", expanded=False):
                        for step in clean_steps:
                            if "Warning" in step:
                                st.warning(step)
                            else:
                                st.success(f"✅ {step}")
                                
                    st.markdown("---")
                    
                    # --- Step 2: Correlation Analysis (NEW) ---
                    # Show correlations so user knows if training makes sense
                    if task != "Clustering":
                        st.subheader("📊 Feature Correlations")
                        numeric_df = clean_df.select_dtypes(include=np.number)
                        if not numeric_df.empty:
                            corr = numeric_df.corr()
                            # Plot
                            fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r', 
                                              title="Correlation Matrix (Red = High Correlation)",
                                              template="plotly_dark")
                            fig_corr.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                            st.plotly_chart(fig_corr, use_container_width=True)
                    
                    # --- Step 3: Analysis & Modeling ---
                    st.markdown(f"### 🧠 {task} Results")
                    
                    report_metrics = {} # capture output for report

                    if task == "Clustering":
                        st.info("Detecting patterns and groupings in your data...")
                        
                        try:
                            # 1. Finding Optimal K (Elbow)
                            inertia = []
                            K_range = range(1, 10)
                            for k in K_range:
                                km = KMeans(n_clusters=k, random_state=42, n_init=10)
                                km.fit(clean_df)
                                inertia.append(km.inertia_)
                                
                            fig_elbow = px.line(x=list(K_range), y=inertia, markers=True,
                                              title="<b>Optimal Classifier Discovery</b> (Elbow Method)",
                                              labels={'x': 'Number of Clusters', 'y': 'Inertia'},
                                              template="plotly_dark")
                            fig_elbow.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                            st.plotly_chart(fig_elbow, use_container_width=True)
                            
                            # 2. Final Model (k=3 hardcoded for demo simplicity, could be dynamic)
                            model = KMeans(n_clusters=3, random_state=42, n_init=10)
                            clusters = model.fit_predict(clean_df)
                            clean_df['Cluster'] = clusters
                            
                            # Score
                            sil_score = silhouette_score(clean_df.drop('Cluster', axis=1), clusters)
                            report_metrics['Silhouette Score'] = f"{sil_score:.3f}"
                            
                            c1, c2, c3 = st.columns(3)
                            c1.metric("Clusters Found", 3)
                            c2.metric("Silhouette Score", f"{sil_score:.3f}")
                            c3.success("Processing Complete")
                            
                            # Cluster Distribution
                            cluster_counts = clean_df['Cluster'].value_counts().reset_index()
                            cluster_counts.columns = ['Cluster', 'Count']
                            fig_dist = px.bar(cluster_counts, x='Cluster', y='Count', 
                                            title="<b>Cluster Size Distribution</b>",
                                            template="plotly_dark",
                                            color='Cluster')
                            fig_dist.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                            st.plotly_chart(fig_dist, use_container_width=True)
                            
                            # 3. Visuals (PCA for 2D projection)
                            pca_features = clean_df.drop('Cluster', axis=1)
                            if pca_features.shape[1] > 1:
                                pca = PCA(n_components=2)
                                components = pca.fit_transform(pca_features)
                                
                                fig_cluster = px.scatter(x=components[:,0], y=components[:,1], 
                                                       color=clean_df['Cluster'].astype(str),
                                                       title="<b>Cluster Segmentation Map</b> (PCA Projection)",
                                                       labels={'x': 'PCA Component 1', 'y': 'PCA Component 2'},
                                                       template="plotly_dark",
                                                       color_discrete_sequence=px.colors.qualitative.Bold)
                                fig_cluster.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                                st.plotly_chart(fig_cluster, use_container_width=True)
                            else:
                                st.warning("Not enough dimensions for PCA plot.")

                        except Exception as e:
                            st.error(f"Clustering failed: {e}")

                    elif task == "Regression":
                        st.info("Training predictive model for continuous values...")
                        
                        X = clean_df.drop(target, axis=1)
                        y = clean_df[target]
                        
                        # Check cardinality of target for Regression
                        if y.nunique() < 10:
                            st.warning(f"⚠️ Target variable '{target}' has very few unique values ({y.nunique()}). Consider 'Classification' instead.")

                        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                        
                        model = RandomForestRegressor(n_estimators=100, random_state=42)
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)
                        
                        r2 = r2_score(y_test, y_pred)
                        mse = mean_squared_error(y_test, y_pred)
                        mae = mean_absolute_error(y_test, y_pred)
                        rmse = np.sqrt(mse)
                        
                        report_metrics['R2 Score'] = f"{r2:.2%}"
                        report_metrics['MSE'] = f"{mse:.2f}"
                        report_metrics['MAE'] = f"{mae:.2f}"
                        report_metrics['RMSE'] = f"{rmse:.2f}"
                        
                        c1, c2, c3, c4 = st.columns(4)
                        c1.metric("R² Score", f"{r2:.2%}", help="Higher is better (max 100%)")
                        c2.metric("MAE", f"{mae:.2f}", help="Mean Absolute Error (Lower is better)")
                        c3.metric("MSE", f"{mse:.2f}", help="Mean Squared Error (Lower is better)")
                        c4.metric("RMSE", f"{rmse:.2f}", help="Root Mean Squared Error (Lower is better)")
                        
                        fig_reg = px.scatter(x=y_test, y=y_pred, 
                                           title="<b>Prediction Accuracy</b> (Actual vs Predicted)",
                                           labels={'x': 'Actual Values', 'y': 'Predicted Values'},
                                           template="plotly_dark",
                                           color_discrete_sequence=['#4f46e5'])
                        fig_reg.add_shape(type="line", line=dict(dash='dash', color='white'),
                            x0=y.min(), y0=y.min(), x1=y.max(), y1=y.max())
                        fig_reg.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                        st.plotly_chart(fig_reg, use_container_width=True)

                    elif task == "Classification":
                        st.info("Training class prediction model...")
                        
                        X = clean_df.drop([target], axis=1) # Target is already cleanly encoded in step 1
                        y = clean_df[target]
                        
                        if y.dtype == float:
                             y = y.astype(int)
                        
                        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                        
                        model = RandomForestClassifier(n_estimators=100, random_state=42)
                        try:
                            model.fit(X_train, y_train)
                            y_pred = model.predict(X_test)
                            
                            acc = accuracy_score(y_test, y_pred)
                            prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                            rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                            
                            report_metrics['Accuracy'] = f"{acc:.2%}"
                            report_metrics['Precision'] = f"{prec:.2%}"
                            report_metrics['Recall'] = f"{rec:.2%}"
                            report_metrics['F1 Score'] = f"{f1:.2%}"
                            
                            c1, c2, c3, c4 = st.columns(4)
                            c1.metric("Accuracy", f"{acc:.2%}")
                            c2.metric("Precision", f"{prec:.2%}")
                            c3.metric("Recall", f"{rec:.2%}")
                            c4.metric("F1 Score", f"{f1:.2%}")
                            
                            # Confusion Matrix
                            cm = confusion_matrix(y_test, y_pred)
                            fig_cm = px.imshow(cm, text_auto=True, 
                                             title="<b>Confusion Matrix</b>",
                                             labels=dict(x="Predicted Class", y="Actual Class"),
                                             template="plotly_dark",
                                             color_continuous_scale='Viridis')
                            fig_cm.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
                            st.plotly_chart(fig_cm, use_container_width=True)
                            
                        except Exception as e:
                            st.error(f"Training Failed: {str(e)}")

                    # --- Step 4: Reporting ---
                    st.markdown("---")
                    st.subheader("📝 Executive Summary")
                    with st.form("notes"):
                        user_notes = st.text_area("Analyst Observations", 
                                   placeholder="Noted correlations between X and Y...\nModel performance looks stable...",
                                   height=150)
                        submitted = st.form_submit_button("💾 Save Report")
                        
                        if submitted:
                            entry = {
                                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "dataset": selected_file,
                                "task": task,
                                "notes": user_notes,
                                "metrics": report_metrics
                            }
                            save_report(entry)
                            st.success("Report saved to History! Refreshing...")
                            import time
                            time.sleep(1)
                            st.rerun()
        except Exception as e:
            st.error(f"Error loading file: {e}")

if __name__ == "__main__":
    main()
