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
                st.dataframe(df.head(), use_container_width=True)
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
            st.dataframe(df, use_container_width=True, height=400)
            
            st.subheader("Column Information")
            col_info = pd.DataFrame({
                'Column': df.columns,
                'Data Type': df.dtypes.values,
                'Non-Null Count': df.count().values,
                'Null Count': df.isnull().sum().values
            })
            st.dataframe(col_info, use_container_width=True)
        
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
                
                # Detailed results
                st.subheader("Detailed Results")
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
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### 📄 Original Data")
                    st.dataframe(original_df, use_container_width=True, height=400)
                
                with col2:
                    st.markdown("### ✅ Corrected Data")
                    st.dataframe(corrected_df, use_container_width=True, height=400)
                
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
