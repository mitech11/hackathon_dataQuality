"""LangGraph agent for orchestrating data quality checks and corrections."""

from typing import TypedDict, Annotated, Sequence
import operator
import logging
import time

logger = logging.getLogger(__name__)
# #region agent log
import json, sys, os
# Use relative path that works in production
log_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.cursor')
os.makedirs(log_dir, exist_ok=True)
log_path = os.path.join(log_dir, 'debug.log')
try:
    log_data = {'sessionId': 'debug-session', 'runId': 'run1', 'hypothesisId': 'A', 'location': 'data_quality_agent.py:5', 'message': 'Before langgraph import - checking Python env', 'data': {'python_executable': sys.executable, 'python_version': sys.version, 'sys_path': sys.path[:3], 'virtual_env': os.environ.get('VIRTUAL_ENV', 'None')}, 'timestamp': int(__import__('time').time() * 1000)}
    open(log_path, 'a').write(json.dumps(log_data) + '\n')
except Exception:
    pass  # Silently fail if logging doesn't work
# #endregion
try:
    from langgraph.graph import StateGraph, END
    # #region agent log
    try:
        log_data = {'sessionId': 'debug-session', 'runId': 'run1', 'hypothesisId': 'A', 'location': 'data_quality_agent.py:8', 'message': 'langgraph import successful', 'data': {'imported': True}, 'timestamp': int(__import__('time').time() * 1000)}
        open(log_path, 'a').write(json.dumps(log_data) + '\n')
    except Exception:
        pass
    # #endregion
except ModuleNotFoundError as e:
    # #region agent log
    try:
        log_data = {'sessionId': 'debug-session', 'runId': 'run1', 'hypothesisId': 'A', 'location': 'data_quality_agent.py:10', 'message': 'langgraph import failed', 'data': {'error': str(e), 'error_type': type(e).__name__}, 'timestamp': int(__import__('time').time() * 1000)}
        open(log_path, 'a').write(json.dumps(log_data) + '\n')
    except Exception:
        pass
    # #endregion
    # #region agent log
    try:
        import subprocess
        pip_list = subprocess.run([sys.executable, '-m', 'pip', 'list'], capture_output=True, text=True).stdout
        log_data = {'sessionId': 'debug-session', 'runId': 'run1', 'hypothesisId': 'B', 'location': 'data_quality_agent.py:12', 'message': 'Installed packages check', 'data': {'pip_list': pip_list[:500]}, 'timestamp': int(__import__('time').time() * 1000)}
        open(log_path, 'a').write(json.dumps(log_data) + '\n')
    except Exception:
        pass
    # #endregion
    raise
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
import pandas as pd
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_quality.checkers import DataQualityChecker, AgenticDataQualityChecker
from data_quality.correctors import DataCorrector


class AgentState(TypedDict):
    """State for the data quality agent."""
    df: pd.DataFrame
    check_results: dict
    correction_plan: dict
    corrected_df: pd.DataFrame
    summary: dict
    step: str
    messages: Annotated[Sequence[str], operator.add]


class DataQualityAgent:
    """Agentic data quality manager using LangGraph."""
    
    def __init__(self, openai_api_key: str = None, model: str = "gpt-4o-mini", use_agentic_detection: bool = True):
        """Initialize the data quality agent.
        
        Args:
            openai_api_key: OpenAI API key for LLM features
            model: LLM model to use
            use_agentic_detection: If True and API key provided, use agentic anomaly detection
        """
        self.llm = ChatOpenAI(
            model=model,
            temperature=0,
            openai_api_key=openai_api_key
        ) if openai_api_key else None
        
        # Use agentic checker if LLM is available and requested
        if use_agentic_detection and self.llm:
            self.checker = AgenticDataQualityChecker(llm=self.llm)
        else:
            self.checker = DataQualityChecker()
        
        self.corrector = DataCorrector()
        self.workflow = self._build_workflow()
        self.use_agentic_detection = use_agentic_detection and self.llm is not None
    
    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("check_data", self._check_data)
        workflow.add_node("analyze_issues", self._analyze_issues)
        workflow.add_node("plan_corrections", self._plan_corrections)
        workflow.add_node("apply_corrections", self._apply_corrections)
        workflow.add_node("verify_corrections", self._verify_corrections)
        
        # Define edges
        workflow.set_entry_point("check_data")
        workflow.add_edge("check_data", "analyze_issues")
        workflow.add_edge("analyze_issues", "plan_corrections")
        workflow.add_edge("plan_corrections", "apply_corrections")
        workflow.add_edge("apply_corrections", "verify_corrections")
        workflow.add_edge("verify_corrections", END)
        
        return workflow.compile()
    
    def _check_data(self, state: AgentState) -> AgentState:
        """Check data quality using multi-stage hybrid approach."""
        # If check_results already exist, skip detection
        if state.get("check_results") and state["check_results"].get("total_issues") is not None:
            logger.info("📋 Reusing existing check_results, skipping detection")
            state["messages"] = [f"✅ Using existing quality check results. Found {state['check_results']['total_issues']} total issues."]
            state["step"] = "check_data"
            return state
        
        df = state["df"]
        
        if self.use_agentic_detection:
            state["messages"] = ["🔍 Stage 1: Running rule-based checks..."]
            check_results = self.checker.run_all_checks(df)
            
            llm_issues = check_results.get('checks', {}).get('llm_discovered', {}).get('total_issues', 0)
            rule_issues = check_results['total_issues'] - llm_issues
            
            msg = f"✅ Data quality check completed.\n"
            msg += f"   - Rule-based: {rule_issues} issues found\n"
            if llm_issues > 0:
                msg += f"   - LLM-discovered: {llm_issues} additional issues found\n"
            msg += f"   - Total: {check_results['total_issues']} issues"
            state["messages"] = [msg]
        else:
            check_results = self.checker.run_all_checks(df)
            state["messages"] = [f"✅ Data quality check completed (rule-based only). Found {check_results['total_issues']} total issues."]
        
        state["check_results"] = check_results
        state["step"] = "check_data"
        
        return state
    
    def _analyze_issues(self, state: AgentState) -> AgentState:
        """Analyze issues - simplified since corrections come from detection."""
        check_results = state["check_results"]
        
        # Since we get corrections from detection, we can skip separate analysis
        # Just provide a summary
        llm_corrections = check_results.get('llm_corrections', {})
        total_issues = check_results.get('total_issues', 0)
        
        if llm_corrections:
            analysis = f"Found {total_issues} issues. LLM has suggested {len(llm_corrections)} corrections during detection."
        else:
            analysis = self._simple_analysis(check_results)
        
        logger.info(f"📊 Analysis: {total_issues} issues found, {len(llm_corrections)} LLM corrections available")
        state["messages"] = [f"Issue analysis: {analysis}"]
        state["step"] = "analyze_issues"
        
        return state
    
    def _simple_analysis(self, check_results: dict) -> str:
        """Simple analysis without LLM."""
        issues_by_severity = {"high": 0, "medium": 0, "low": 0}
        
        for check_type, result in check_results.get("checks", {}).items():
            for issue in result.get("issues", []):
                severity = issue.get("severity", "medium")
                issues_by_severity[severity] = issues_by_severity.get(severity, 0) + 1
        
        return f"Found {issues_by_severity['high']} high, {issues_by_severity['medium']} medium, and {issues_by_severity['low']} low severity issues."
    
    def _plan_corrections(self, state: AgentState) -> AgentState:
        """Plan corrections - simplified since corrections come from detection."""
        check_results = state["check_results"]
        
        # Since corrections come from detection, create a simple plan
        llm_corrections = check_results.get('llm_corrections', {})
        total_issues = check_results.get('total_issues', 0)
        
        if llm_corrections:
            plan = f"Apply {len(llm_corrections)} LLM-suggested corrections, then apply rule-based corrections for remaining issues."
        else:
            plan = self._default_correction_plan(check_results)
        
        correction_config = {
            'fix_nulls': True,
            'standardize_dates': True,
            'correct_emails': True,
            'fix_city_country': True,
            'standardize_heights': True,
            'correct_semantic': True,
            'standardize_phones': True
        }
        
        logger.info(f"📋 Correction plan: {len(llm_corrections)} LLM corrections + rule-based for remaining")
        
        state["correction_plan"] = {
            "description": plan,
            "config": correction_config
        }
        state["messages"] = [f"Correction plan: {plan}"]
        state["step"] = "plan_corrections"
        
        return state
    
    def _default_correction_plan(self, check_results: dict) -> str:
        """Default correction plan without LLM."""
        plan_items = []
        
        if check_results.get("checks", {}).get("nulls_and_missing", {}).get("total_issues", 0) > 0:
            plan_items.append("Fix null and missing values")
        
        if check_results.get("checks", {}).get("date_formats", {}).get("total_issues", 0) > 0:
            plan_items.append("Standardize date formats")
        
        if check_results.get("checks", {}).get("email_format", {}).get("total_issues", 0) > 0:
            plan_items.append("Correct email formats")
        
        if check_results.get("checks", {}).get("city_country_mapping", {}).get("total_issues", 0) > 0:
            plan_items.append("Fix city/country mappings")
        
        return "; ".join(plan_items) if plan_items else "No corrections needed"
    
    def _apply_corrections(self, state: AgentState) -> AgentState:
        """Apply corrections to the data."""
        df = state["df"]
        check_results = state["check_results"]
        correction_config = state["correction_plan"]["config"]
        
        # First apply LLM-suggested corrections (if available)
        llm_corrections = check_results.get('llm_corrections', {})
        if llm_corrections:
            logger.info(f"🔧 Applying {len(llm_corrections)} LLM-suggested corrections")
            corrected_df = self.corrector.apply_llm_corrections(df, llm_corrections)
            logger.info(f"   ✓ Applied {len(llm_corrections)} LLM corrections")
        else:
            corrected_df = df.copy()
        
        # Then apply rule-based corrections for remaining issues
        corrected_df = self.corrector.apply_all_corrections(corrected_df, correction_config)
        
        state["corrected_df"] = corrected_df
        state["messages"] = [f"Applied corrections. Rows: {len(df)} -> {len(corrected_df)}"]
        state["step"] = "apply_corrections"
        
        return state
    
    def _verify_corrections(self, state: AgentState) -> AgentState:
        """Verify that corrections were successful."""
        corrected_df = state["corrected_df"]
        
        # Use rule-based checker for verification (fast, no LLM calls)
        # We only need to check if the issues we already found were fixed
        from data_quality.checkers import DataQualityChecker
        rule_checker = DataQualityChecker()
        verification_results = rule_checker.run_all_checks(corrected_df)
        
        original_issues = state["check_results"]["total_issues"]
        remaining_issues = verification_results["total_issues"]
        issues_fixed = original_issues - remaining_issues
        
        summary = {
            "original_issues": original_issues,
            "remaining_issues": remaining_issues,
            "issues_fixed": issues_fixed,
            "fix_rate": round((issues_fixed / original_issues * 100) if original_issues > 0 else 0, 2),
            "verification_results": verification_results
        }
        
        state["summary"] = summary
        logger.info(f"✅ Verification complete (rule-based only) - Fixed {issues_fixed} issues ({summary['fix_rate']}% improvement)")
        state["messages"] = [f"Verification complete. Fixed {issues_fixed} issues ({summary['fix_rate']}% improvement)."]
        state["step"] = "verify_corrections"
        
        return state
    
    def process(self, df: pd.DataFrame, openai_api_key: str = None, use_agentic_detection: bool = True, check_results: dict = None) -> dict:
        """Process a dataframe through the data quality workflow.
        
        Args:
            df: DataFrame to process
            openai_api_key: OpenAI API key (if not provided during init)
            use_agentic_detection: Whether to use agentic detection (requires API key)
            check_results: Optional existing check results to reuse (skips detection if provided)
        
        Returns:
            Dictionary with results and metadata
        """
        # Update LLM if API key provided
        if openai_api_key and not self.llm:
            self.llm = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0,
                openai_api_key=openai_api_key
            )
            # Update checker if agentic detection is requested
            if use_agentic_detection:
                self.checker = AgenticDataQualityChecker(llm=self.llm)
                self.use_agentic_detection = True
        
        initial_state: AgentState = {
            "df": df,
            "check_results": check_results if check_results else {},
            "correction_plan": {},
            "corrected_df": pd.DataFrame(),
            "summary": {},
            "step": "initial",
            "messages": []
        }
        
        final_state = self.workflow.invoke(initial_state)
        
        return {
            "original_df": df,
            "corrected_df": final_state["corrected_df"],
            "check_results": final_state["check_results"],
            "correction_plan": final_state["correction_plan"],
            "summary": final_state["summary"],
            "messages": final_state["messages"],
            "agentic_detection_used": self.use_agentic_detection
        }
