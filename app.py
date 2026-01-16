"""Streamlit app for Agentic Data Quality Manager."""

import streamlit as st
import pandas as pd
import os
import sys
import json

# #region agent log
# Use relative path that works in production
log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.cursor')
os.makedirs(log_dir, exist_ok=True)
log_path = os.path.join(log_dir, 'debug.log')
try:
    log_data = {'sessionId': 'debug-session', 'runId': 'run1', 'hypothesisId': 'C', 'location': 'app.py:11', 'message': 'Streamlit app startup - Python env check', 'data': {'python_executable': sys.executable, 'python_version': sys.version.split()[0], 'virtual_env': os.environ.get('VIRTUAL_ENV', 'None'), 'path_env': os.environ.get('PATH', '')[:200]}, 'timestamp': int(__import__('time').time() * 1000)}
    open(log_path, 'a').write(json.dumps(log_data) + '\n')
except Exception:
    pass  # Silently fail if logging doesn't work
# #endregion

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# #region agent log
try:
    log_data = {'sessionId': 'debug-session', 'runId': 'run1', 'hypothesisId': 'D', 'location': 'app.py:18', 'message': 'Before importing DataQualityAgent', 'data': {'sys_path_length': len(sys.path), 'project_root': os.path.dirname(os.path.abspath(__file__))}, 'timestamp': int(__import__('time').time() * 1000)}
    open(log_path, 'a').write(json.dumps(log_data) + '\n')
except Exception:
    pass
# #endregion
try:
    from agent.data_quality_agent import DataQualityAgent
    # #region agent log
    try:
        log_data = {'sessionId': 'debug-session', 'runId': 'run1', 'hypothesisId': 'D', 'location': 'app.py:21', 'message': 'DataQualityAgent import successful', 'data': {'imported': True}, 'timestamp': int(__import__('time').time() * 1000)}
        open(log_path, 'a').write(json.dumps(log_data) + '\n')
    except Exception:
        pass
    # #endregion
except Exception as e:
    # #region agent log
    try:
        log_data = {'sessionId': 'debug-session', 'runId': 'run1', 'hypothesisId': 'D', 'location': 'app.py:24', 'message': 'DataQualityAgent import failed', 'data': {'error': str(e), 'error_type': type(e).__name__, 'traceback': __import__('traceback').format_exc()[:500]}, 'timestamp': int(__import__('time').time() * 1000)}
        open(log_path, 'a').write(json.dumps(log_data) + '\n')
    except Exception:
        pass
    # #endregion
    raise
from data_quality.checkers import DataQualityChecker
from data_quality.correctors import DataCorrector
import json


st.set_page_config(
    page_title="Agentic Data Quality Manager",
    page_icon="🔍",
    layout="wide"
)

# Initialize session state
if 'agent' not in st.session_state:
    st.session_state.agent = None
if 'original_df' not in st.session_state:
    st.session_state.original_df = None
if 'corrected_df' not in st.session_state:
    st.session_state.corrected_df = None
if 'results' not in st.session_state:
    st.session_state.results = None


def main():
    st.title("🔍 Agentic Data Quality Manager")
    st.markdown("""
    An intelligent data quality management system powered by LangGraph and Streamlit.
    
    **Features:**
    - ✅ Null and missing value detection
    - ✅ Schema validation
    - ✅ Date format standardization
    - ✅ Email format correction
    - ✅ Phone number standardization
    - ✅ City/Country mapping verification
    - ✅ Semantic data correction
    - ✅ Height measurement standardization
    """)
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # OpenAI API Key (optional)
        openai_api_key = st.text_input(
            "OpenAI API Key (optional)",
            type="password",
            help="Enter your OpenAI API key to enable LLM-powered analysis. Leave empty to use rule-based corrections."
        )
        
        if openai_api_key:
            os.environ["OPENAI_API_KEY"] = openai_api_key
            st.success("✅ LLM features enabled")
        else:
            st.info("ℹ️ Using rule-based corrections (no LLM)")
        
        st.divider()
        
        st.header("📊 Data Upload")
        uploaded_file = st.file_uploader(
            "Upload CSV file",
            type=['csv'],
            help="Upload a CSV file to analyze and correct"
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.session_state.original_df = df
                st.success(f"✅ Loaded {len(df)} rows, {len(df.columns)} columns")
                st.dataframe(df.head(), width='stretch')
            except Exception as e:
                st.error(f"Error loading file: {str(e)}")
    
    # Main content area
    if st.session_state.original_df is not None:
        df = st.session_state.original_df
        
        # Tabs for different views
        tab1, tab2, tab3, tab4 = st.tabs(["📋 Overview", "🔍 Quality Check", "🔧 Corrections", "📊 Results"])
        
        with tab1:
            st.header("Data Overview")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Rows", len(df))
            with col2:
                st.metric("Total Columns", len(df.columns))
            with col3:
                st.metric("Missing Values", df.isnull().sum().sum())
            with col4:
                st.metric("Duplicate Rows", df.duplicated().sum())
            
            st.subheader("Data Preview")
            st.dataframe(df, width='stretch', height=400)
            
            st.subheader("Column Information")
            col_info = pd.DataFrame({
                'Column': df.columns,
                'Data Type': df.dtypes.values,
                'Non-Null Count': df.count().values,
                'Null Count': df.isnull().sum().values
            })
            st.dataframe(col_info, width='stretch')
        
        with tab2:
            st.header("Data Quality Check")
            
            if st.button("🔍 Run Quality Checks", type="primary"):
                with st.spinner("Running quality checks..."):
                    checker = DataQualityChecker()
                    check_results = checker.run_all_checks(df)
                    st.session_state.check_results = check_results
                
                st.success("✅ Quality checks completed!")
                
                # Display results
                st.subheader("Check Results Summary")
                st.metric("Total Issues Found", check_results['total_issues'])
                
                # Collect all row-level anomalies
                anomalies_by_row = {}  # {row_index: {column: [anomaly_info]}}
                
                for check_type, result in check_results['checks'].items():
                    for issue in result.get('issues', []):
                        if 'examples' in issue:
                            # Row-level issues (date, email, phone, city_country)
                            for example in issue.get('examples', []):
                                row_idx = example.get('row')
                                if row_idx is not None:
                                    if row_idx not in anomalies_by_row:
                                        anomalies_by_row[row_idx] = {}
                                    col = issue.get('column', '')
                                    if 'city' in example and 'country' in example:
                                        # City/Country mismatch - mark both columns
                                        # Try to find City and Country columns (case-insensitive)
                                        city_col = next((c for c in df.columns if c.lower() == 'city'), 'City')
                                        country_col = next((c for c in df.columns if c.lower() == 'country'), 'Country')
                                        if city_col in df.columns:
                                            if city_col not in anomalies_by_row[row_idx]:
                                                anomalies_by_row[row_idx][city_col] = []
                                            anomalies_by_row[row_idx][city_col].append({
                                                'type': issue.get('type', 'anomaly'),
                                                'reason': example.get('reason', ''),
                                                'value': example.get('city', '')
                                            })
                                        if country_col in df.columns:
                                            if country_col not in anomalies_by_row[row_idx]:
                                                anomalies_by_row[row_idx][country_col] = []
                                            anomalies_by_row[row_idx][country_col].append({
                                                'type': issue.get('type', 'anomaly'),
                                                'reason': example.get('reason', ''),
                                                'value': example.get('country', '')
                                            })
                                    else:
                                        if col and col in df.columns:
                                            if col not in anomalies_by_row[row_idx]:
                                                anomalies_by_row[row_idx][col] = []
                                            anomalies_by_row[row_idx][col].append({
                                                'type': issue.get('type', 'anomaly'),
                                                'value': example.get('value', '')
                                            })
                        elif 'column' in issue and issue.get('type') in ['null_or_missing']:
                            # Null/missing values - need to find which rows have nulls
                            col = issue.get('column')
                            null_mask = df[col].isnull() | (df[col] == '')
                            affected_rows = df[null_mask].index.tolist()
                            for row_idx in affected_rows:
                                if row_idx not in anomalies_by_row:
                                    anomalies_by_row[row_idx] = {}
                                if col not in anomalies_by_row[row_idx]:
                                    anomalies_by_row[row_idx][col] = []
                                anomalies_by_row[row_idx][col].append({
                                    'type': 'null_or_missing',
                                    'value': 'NULL or EMPTY'
                                })
                
                # Display anomalies in tabular format
                if anomalies_by_row:
                    st.subheader("🔴 Anomalies Detected")
                    st.info(f"Found {len(anomalies_by_row)} rows with anomalies. Affected cells are highlighted in red below.")
                    
                    # Create DataFrame with only affected rows
                    affected_indices = sorted(anomalies_by_row.keys())
                    anomalies_df = df.loc[affected_indices].copy()
                    
                    # Reset index to ensure we have a clean 0-based index for styling
                    anomalies_df = anomalies_df.reset_index(drop=True)
                    
                    # Add a row number column with original indices
                    anomalies_df.insert(0, 'Row #', affected_indices)
                    
                    # Create styled dataframe with highlighted anomalies
                    def highlight_cells(row):
                        """Highlight cells with anomalies."""
                        styles = [''] * len(row)
                        # Get the original row index from the 'Row #' column
                        row_idx_pos = row.name  # Position in the filtered dataframe (0-based)
                        if row_idx_pos < len(affected_indices):
                            original_row_idx = affected_indices[row_idx_pos]
                            
                            for i, col_name in enumerate(anomalies_df.columns):
                                if col_name == 'Row #':
                                    continue
                                if original_row_idx in anomalies_by_row and col_name in anomalies_by_row[original_row_idx]:
                                    styles[i] = 'background-color: #ffcccc; font-weight: bold; color: #cc0000'
                        return styles
                    
                    styled_df = anomalies_df.style.apply(highlight_cells, axis=1)
                    
                    # Display the styled dataframe
                    st.dataframe(styled_df, width='stretch', height=400)
                    
                    # Show anomaly details below the table
                    st.subheader("Anomaly Details")
                    for row_idx in sorted(anomalies_by_row.keys()):
                        with st.expander(f"Row {row_idx} - {len(anomalies_by_row[row_idx])} column(s) affected"):
                            for col, anomalies in anomalies_by_row[row_idx].items():
                                st.markdown(f"**Column: `{col}`**")
                                for anomaly in anomalies:
                                    anomaly_type = anomaly.get('type', 'unknown').replace('_', ' ').title()
                                    value = anomaly.get('value', 'N/A')
                                    reason = anomaly.get('reason', '')
                                    
                                    if reason:
                                        st.markdown(f"- **Type:** {anomaly_type}")
                                        st.markdown(f"- **Value:** `{value}`")
                                        st.markdown(f"- **Issue:** {reason}")
                                    else:
                                        st.markdown(f"- **Type:** {anomaly_type}")
                                        st.markdown(f"- **Value:** `{value}`")
                                st.markdown("---")
                else:
                    st.success("✅ No row-level anomalies found!")
                
                # Detailed results (collapsed by default)
                with st.expander("📊 Detailed Check Results (Technical)"):
                    for check_type, result in check_results['checks'].items():
                        with st.expander(f"📌 {check_type.replace('_', ' ').title()}"):
                            if result.get('total_issues', 0) > 0:
                                st.warning(f"Found {result['total_issues']} issues")
                                
                                for issue in result.get('issues', []):
                                    st.json(issue)
                            else:
                                st.success("✅ No issues found")
        
        with tab3:
            st.header("Apply Corrections")
            
            st.info("""
            The agent will automatically:
            1. Analyze all detected issues
            2. Create a correction plan
            3. Apply corrections
            4. Verify the results
            """)
            
            if st.button("🚀 Run Agentic Correction", type="primary"):
                with st.spinner("Agent is processing your data..."):
                    try:
                        agent = DataQualityAgent(openai_api_key=openai_api_key)
                        results = agent.process(df, openai_api_key=openai_api_key)
                        st.session_state.results = results
                        st.session_state.corrected_df = results['corrected_df']
                        st.session_state.agent = agent
                    except Exception as e:
                        st.error(f"Error during processing: {str(e)}")
                        st.exception(e)
                
                if st.session_state.results:
                    st.success("✅ Corrections applied successfully!")
                    
                    # Display summary
                    summary = st.session_state.results['summary']
                    st.subheader("Correction Summary")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Original Issues", summary['original_issues'])
                    with col2:
                        st.metric("Remaining Issues", summary['remaining_issues'])
                    with col3:
                        st.metric("Issues Fixed", summary['issues_fixed'])
                    with col4:
                        st.metric("Fix Rate", f"{summary['fix_rate']}%")
                    
                    # Display messages
                    st.subheader("Processing Messages")
                    for msg in st.session_state.results['messages']:
                        st.info(msg)
                    
                    # Display correction plan
                    if st.session_state.results.get('correction_plan'):
                        st.subheader("Correction Plan")
                        st.json(st.session_state.results['correction_plan'])
        
        with tab4:
            st.header("Results Comparison")
            
            if st.session_state.corrected_df is not None:
                original_df = st.session_state.original_df
                corrected_df = st.session_state.corrected_df
                
                st.subheader("Before vs After")
                st.info("🟢 Green highlighted cells in the corrected data show corrections made")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### 📄 Original Data")
                    st.dataframe(original_df, width='stretch', height=400)
                
                with col2:
                    st.markdown("### ✅ Corrected Data")
                    
                    # Find which cells were corrected by comparing original and corrected dataframes
                    corrected_cells = set()
                    for idx in original_df.index:
                        if idx in corrected_df.index:
                            for col in original_df.columns:
                                if col in corrected_df.columns:
                                    original_val = original_df.at[idx, col]
                                    corrected_val = corrected_df.at[idx, col]
                                    # Check if value changed (handling NaN and None)
                                    if pd.isna(original_val) and pd.isna(corrected_val):
                                        continue
                                    if str(original_val) != str(corrected_val):
                                        corrected_cells.add((idx, col))
                    
                    # Create styled dataframe with green highlighting for corrected cells
                    corrected_df_styled = corrected_df.copy()
                    # Keep track of original indices before resetting
                    original_indices = corrected_df.index.tolist()
                    corrected_df_styled = corrected_df_styled.reset_index(drop=True)
                    
                    def highlight_corrected_cells(row):
                        """Highlight cells that were corrected."""
                        styles = [''] * len(row)
                        row_pos = row.name  # Position in the reset dataframe (0-based)
                        
                        if row_pos < len(original_indices):
                            original_row_idx = original_indices[row_pos]
                            
                            for i, col_name in enumerate(corrected_df_styled.columns):
                                if (original_row_idx, col_name) in corrected_cells:
                                    styles[i] = 'background-color: #ccffcc; font-weight: bold; color: #006600'
                        return styles
                    
                    styled_corrected_df = corrected_df_styled.style.apply(highlight_corrected_cells, axis=1)
                    st.dataframe(styled_corrected_df, width='stretch', height=400)
                
                # Download corrected data
                st.subheader("Download Corrected Data")
                csv = corrected_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Corrected CSV",
                    data=csv,
                    file_name="corrected_data.csv",
                    mime="text/csv"
                )
                
                # Show differences
                st.subheader("Changes Made")
                if st.session_state.results:
                    corrections = st.session_state.agent.corrector.corrections_applied
                    if corrections:
                        st.json(corrections)
                    else:
                        st.info("No corrections were applied.")
            else:
                st.info("👆 Run corrections first to see results here.")
    
    else:
        st.info("👈 Please upload a CSV file using the sidebar to get started.")
        
        # Show example
        st.subheader("Example: Try with the sample data")
        if st.button("Load Sample Data (dirty.csv)"):
            try:
                df = pd.read_csv("dirty.csv")
                st.session_state.original_df = df
                st.success("✅ Sample data loaded!")
                st.rerun()
            except Exception as e:
                st.error(f"Error loading sample data: {str(e)}")


if __name__ == "__main__":
    main()
