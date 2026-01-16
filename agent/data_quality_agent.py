"""LangGraph agent for orchestrating data quality checks and corrections."""

from typing import TypedDict, Annotated, Sequence
import operator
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

from data_quality.checkers import DataQualityChecker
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
    
    def __init__(self, openai_api_key: str = None, model: str = "gpt-4o-mini"):
        """Initialize the data quality agent."""
        self.llm = ChatOpenAI(
            model=model,
            temperature=0,
            openai_api_key=openai_api_key
        ) if openai_api_key else None
        self.checker = DataQualityChecker()
        self.corrector = DataCorrector()
        self.workflow = self._build_workflow()
    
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
        """Check data quality."""
        df = state["df"]
        check_results = self.checker.run_all_checks(df)
        
        state["check_results"] = check_results
        state["step"] = "check_data"
        state["messages"] = [f"Data quality check completed. Found {check_results['total_issues']} total issues."]
        
        return state
    
    def _analyze_issues(self, state: AgentState) -> AgentState:
        """Analyze issues using LLM if available."""
        check_results = state["check_results"]
        
        if self.llm:
            # Use LLM to analyze and prioritize issues
            prompt = ChatPromptTemplate.from_messages([
                SystemMessage(content="You are a data quality expert. Analyze the data quality issues and provide insights."),
                HumanMessage(content=f"Data quality check results: {check_results}. Analyze the issues and suggest priorities for correction.")
            ])
            
            response = self.llm.invoke(prompt.format_messages())
            analysis = response.content
        else:
            # Fallback analysis without LLM
            analysis = self._simple_analysis(check_results)
        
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
        """Plan corrections using LLM if available."""
        check_results = state["check_results"]
        
        if self.llm:
            # Use LLM to plan corrections
            prompt = ChatPromptTemplate.from_messages([
                SystemMessage(content="You are a data quality expert. Create a correction plan based on the issues found."),
                HumanMessage(content=f"Data quality issues: {check_results}. Create a detailed correction plan.")
            ])
            
            response = self.llm.invoke(prompt.format_messages())
            plan = response.content
        else:
            # Default correction plan
            plan = self._default_correction_plan(check_results)
        
        correction_config = {
            'fix_nulls': True,
            'standardize_dates': True,
            'correct_emails': True,
            'fix_city_country': True,
            'standardize_heights': True,
            'correct_semantic': True
        }
        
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
        correction_config = state["correction_plan"]["config"]
        
        corrected_df = self.corrector.apply_all_corrections(df, correction_config)
        
        state["corrected_df"] = corrected_df
        state["messages"] = [f"Applied corrections. Rows: {len(df)} -> {len(corrected_df)}"]
        state["step"] = "apply_corrections"
        
        return state
    
    def _verify_corrections(self, state: AgentState) -> AgentState:
        """Verify that corrections were successful."""
        corrected_df = state["corrected_df"]
        
        # Re-run checks on corrected data
        verification_results = self.checker.run_all_checks(corrected_df)
        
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
        state["messages"] = [f"Verification complete. Fixed {issues_fixed} issues ({summary['fix_rate']}% improvement)."]
        state["step"] = "verify_corrections"
        
        return state
    
    def process(self, df: pd.DataFrame, openai_api_key: str = None) -> dict:
        """Process a dataframe through the data quality workflow."""
        if openai_api_key and not self.llm:
            self.llm = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0,
                openai_api_key=openai_api_key
            )
        
        initial_state: AgentState = {
            "df": df,
            "check_results": {},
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
            "messages": final_state["messages"]
        }
