"""Data quality checkers for detecting issues in datasets."""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from datetime import datetime
import re
import logging
import time

logger = logging.getLogger(__name__)


class DataQualityChecker:
    """Comprehensive data quality checker for various data issues."""
    
    def __init__(self):
        self.issues = []
    
    def check_nulls_and_missing(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Check for null values and missing data."""
        issues = []
        null_counts = df.isnull().sum()
        empty_strings = (df == '').sum()
        
        for col in df.columns:
            null_count = null_counts[col]
            empty_count = empty_strings[col]
            
            if null_count > 0 or empty_count > 0:
                issues.append({
                    'column': col,
                    'type': 'null_or_missing',
                    'null_count': int(null_count),
                    'empty_count': int(empty_count),
                    'total_issues': int(null_count + empty_count),
                    'severity': 'high' if (null_count + empty_count) > len(df) * 0.1 else 'medium'
                })
        
        return {
            'check_type': 'nulls_and_missing',
            'issues': issues,
            'total_issues': sum(issue['total_issues'] for issue in issues)
        }
    
    def check_schema(self, df: pd.DataFrame, expected_schema: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Check data schema and types."""
        issues = []
        actual_dtypes = df.dtypes.to_dict()
        
        if expected_schema:
            for col, expected_type in expected_schema.items():
                if col not in df.columns:
                    issues.append({
                        'column': col,
                        'type': 'missing_column',
                        'expected': expected_type,
                        'severity': 'high'
                    })
                elif str(actual_dtypes[col]) != expected_type:
                    issues.append({
                        'column': col,
                        'type': 'type_mismatch',
                        'expected': expected_type,
                        'actual': str(actual_dtypes[col]),
                        'severity': 'medium'
                    })
        
        # Check for unexpected columns
        if expected_schema:
            for col in df.columns:
                if col not in expected_schema:
                    issues.append({
                        'column': col,
                        'type': 'unexpected_column',
                        'severity': 'low'
                    })
        
        return {
            'check_type': 'schema',
            'issues': issues,
            'total_issues': len(issues),
            'actual_schema': {k: str(v) for k, v in actual_dtypes.items()}
        }
    
    def check_date_formats(self, df: pd.DataFrame, date_columns: Optional[List[str]] = None) -> Dict[str, Any]:
        """Check for inconsistent date formats."""
        issues = []
        
        if date_columns is None:
            # Auto-detect date columns
            date_columns = [col for col in df.columns if 'date' in col.lower() or 'birth' in col.lower()]
        
        for col in date_columns:
            if col not in df.columns:
                continue
                
            invalid_dates = []
            for idx, value in df[col].items():
                if pd.isna(value) or value == '':
                    continue
                    
                try:
                    # Try to parse as date
                    if isinstance(value, str):
                        datetime.strptime(value, '%Y-%m-%d')
                except (ValueError, TypeError):
                    invalid_dates.append({
                        'row': int(idx),
                        'value': str(value)
                    })
            
            if invalid_dates:
                issues.append({
                    'column': col,
                    'type': 'invalid_date_format',
                    'invalid_count': len(invalid_dates),
                    'examples': invalid_dates[:5],
                    'severity': 'medium'
                })
        
        return {
            'check_type': 'date_formats',
            'issues': issues,
            'total_issues': sum(issue['invalid_count'] for issue in issues)
        }
    
    def check_email_format(self, df: pd.DataFrame, email_column: str = 'Email') -> Dict[str, Any]:
        """Check email format validity."""
        issues = []
        
        if email_column not in df.columns:
            return {
                'check_type': 'email_format',
                'issues': [],
                'total_issues': 0
            }
        
        email_pattern = re.compile(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')
        invalid_emails = []
        
        for idx, email in df[email_column].items():
            if pd.isna(email) or email == '':
                continue
                
            if not email_pattern.match(str(email)):
                invalid_emails.append({
                    'row': int(idx),
                    'value': str(email)
                })
        
        if invalid_emails:
            issues.append({
                'column': email_column,
                'type': 'invalid_email_format',
                'invalid_count': len(invalid_emails),
                'examples': invalid_emails[:5],
                'severity': 'medium'
            })
        
        return {
            'check_type': 'email_format',
            'issues': issues,
            'total_issues': len(invalid_emails)
        }
    
    def check_city_country_mapping(self, df: pd.DataFrame, city_col: str = 'City', country_col: str = 'Country') -> Dict[str, Any]:
        """Check for mismatched city/country pairs."""
        issues = []
        
        if city_col not in df.columns or country_col not in df.columns:
            return {
                'check_type': 'city_country_mapping',
                'issues': [],
                'total_issues': 0
            }
        
        # Common city-country mismatches (this would be enhanced with a real database)
        known_mismatches = []
        
        for idx, row in df.iterrows():
            city = str(row[city_col]).strip() if pd.notna(row[city_col]) else ''
            country = str(row[country_col]).strip() if pd.notna(row[country_col]) else ''
            
            if not city or not country:
                continue
            
            # Simple heuristic checks
            suspicious = False
            reason = ''
            
            # Check for obvious mismatches
            if city == 'Paris' and country not in ['France', 'FR']:
                suspicious = True
                reason = f"Paris is typically in France, not {country}"
            elif city == 'Tokyo' and country not in ['Japan', 'JP']:
                suspicious = True
                reason = f"Tokyo is in Japan, not {country}"
            elif city == 'London' and country not in ['UK', 'United Kingdom', 'England']:
                suspicious = True
                reason = f"London is in UK, not {country}"
            elif city == 'New York' and country not in ['USA', 'United States', 'US']:
                suspicious = True
                reason = f"New York is in USA, not {country}"
            
            if suspicious:
                known_mismatches.append({
                    'row': int(idx),
                    'city': city,
                    'country': country,
                    'reason': reason
                })
        
        if known_mismatches:
            issues.append({
                'type': 'city_country_mismatch',
                'mismatch_count': len(known_mismatches),
                'examples': known_mismatches[:5],
                'severity': 'medium'
            })
        
        return {
            'check_type': 'city_country_mapping',
            'issues': issues,
            'total_issues': len(known_mismatches)
        }
    
    def check_phone_format(self, df: pd.DataFrame, phone_column: Optional[str] = None) -> Dict[str, Any]:
        """Check phone number format (basic check)."""
        issues = []
        
        if phone_column and phone_column not in df.columns:
            return {
                'check_type': 'phone_format',
                'issues': [],
                'total_issues': 0
            }
        
        # If no phone column specified, skip
        if not phone_column:
            return {
                'check_type': 'phone_format',
                'issues': [],
                'total_issues': 0
            }
        
        # Basic phone number pattern (will be enhanced in corrector)
        phone_pattern = re.compile(r'^[\d\s\-\+\(\)]+$')
        invalid_phones = []
        
        for idx, phone in df[phone_column].items():
            if pd.isna(phone) or phone == '':
                continue
            
            phone_str = str(phone).strip()
            if not phone_pattern.match(phone_str) or len(phone_str.replace(' ', '').replace('-', '').replace('(', '').replace(')', '').replace('+', '')) < 7:
                invalid_phones.append({
                    'row': int(idx),
                    'value': phone_str
                })
        
        if invalid_phones:
            issues.append({
                'column': phone_column,
                'type': 'invalid_phone_format',
                'invalid_count': len(invalid_phones),
                'examples': invalid_phones[:5],
                'severity': 'medium'
            })
        
        return {
            'check_type': 'phone_format',
            'issues': issues,
            'total_issues': len(invalid_phones)
        }
    
    def run_all_checks(self, df: pd.DataFrame, expected_schema: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Run all data quality checks."""
        results = {
            'nulls_and_missing': self.check_nulls_and_missing(df),
            'schema': self.check_schema(df, expected_schema),
            'date_formats': self.check_date_formats(df),
            'email_format': self.check_email_format(df),
            'city_country_mapping': self.check_city_country_mapping(df),
            'phone_format': self.check_phone_format(df)
        }
        
        total_issues = sum(result.get('total_issues', 0) for result in results.values())
        
        return {
            'checks': results,
            'total_issues': total_issues,
            'summary': {
                'total_rows': len(df),
                'total_columns': len(df.columns),
                'checks_performed': len(results)
            }
        }


class AgenticDataQualityChecker(DataQualityChecker):
    """Multi-stage hybrid agentic data quality checker using LLM for anomaly detection."""
    
    def __init__(self, llm=None):
        """Initialize the agentic checker.
        
        Args:
            llm: Optional LLM instance (ChatOpenAI) for agentic detection.
                 If None, falls back to rule-based only.
        """
        super().__init__()
        self.llm = llm
        self.llm_enabled = llm is not None
    
    def _extract_row_issues(self, check_results: Dict[str, Any]) -> Dict[int, List[Dict[str, Any]]]:
        """Extract row-level issues from check results."""
        row_issues = {}
        
        for check_type, result in check_results.get('checks', {}).items():
            for issue in result.get('issues', []):
                # Handle issues with examples (row-level)
                if 'examples' in issue:
                    for example in issue.get('examples', []):
                        row_idx = example.get('row')
                        if row_idx is not None:
                            if row_idx not in row_issues:
                                row_issues[row_idx] = []
                            row_issues[row_idx].append({
                                'check_type': check_type,
                                'column': issue.get('column', ''),
                                'issue_type': issue.get('type', 'unknown'),
                                'value': example.get('value', ''),
                                'severity': issue.get('severity', 'medium'),
                                'reason': example.get('reason', '')
                            })
                # Handle column-level issues (need to find affected rows)
                elif 'column' in issue and issue.get('type') == 'null_or_missing':
                    # This is handled separately, skip here
                    pass
        
        return row_issues
    
    def _llm_detect_anomalies(self, df: pd.DataFrame, exclude_rows: set, batch_size: int = 15):
        """LLM-based anomaly detection on batches of rows.
        
        Returns:
            Tuple of (issues_dict, corrections_dict) where:
            - issues_dict: {row_idx: [issue1, issue2, ...]}
            - corrections_dict: {(row_idx, column): corrected_value}
        """
        if not self.llm:
            return {}, {}
        
        logger.info(f"🤖 Starting LLM-based anomaly detection (Stage 2)")
        logger.info(f"   - Total rows: {len(df)}, Already detected: {len(exclude_rows)}, To analyze: {len(df) - len(exclude_rows)}")
        start_time = time.time()
        
        issues = {}
        corrections = {}  # {(row_idx, column): corrected_value}
        
        # Get rows to analyze (exclude already known problematic)
        rows_to_analyze = df[~df.index.isin(exclude_rows)]
        
        # Also include a random sample to catch edge cases
        if len(rows_to_analyze) > batch_size * 2:
            sample_size = min(20, max(5, len(df) // 10))
            if sample_size > 0:
                sample = df.sample(n=min(sample_size, len(df)))
                rows_to_analyze = pd.concat([rows_to_analyze, sample]).drop_duplicates()
                logger.info(f"   - Added {sample_size} random sample rows for coverage")
        
        if len(rows_to_analyze) == 0:
            logger.info("   - No rows to analyze with LLM")
            return issues, corrections
        
        total_batches = (len(rows_to_analyze) + batch_size - 1) // batch_size
        logger.info(f"   - Processing {len(rows_to_analyze)} rows in {total_batches} batch(es)")
        
        # Process in batches
        for i in range(0, len(rows_to_analyze), batch_size):
            batch = rows_to_analyze.iloc[i:i+batch_size]
            batch_num = (i // batch_size) + 1
            logger.info(f"   - Processing batch {batch_num}/{total_batches} ({len(batch)} rows)")
            
            batch_start = time.time()
            batch_issues, batch_corrections = self._llm_analyze_batch(batch, df.columns.tolist())
            batch_time = time.time() - batch_start
            
            logger.info(f"      ✓ Batch {batch_num} completed in {batch_time:.2f}s, found {len(batch_issues)} issues, {len(batch_corrections)} corrections")
            
            for issue in batch_issues:
                row_idx = issue['row_index']
                if row_idx not in issues:
                    issues[row_idx] = []
                # Ensure check_type is set for LLM-discovered issues
                issue['check_type'] = 'llm_discovered'
                issues[row_idx].append(issue)
            
            # Collect corrections
            corrections.update(batch_corrections)
        
        total_time = time.time() - start_time
        total_issues = sum(len(issues_list) for issues_list in issues.values())
        logger.info(f"✅ LLM detection completed in {total_time:.2f}s - discovered {total_issues} issues and {len(corrections)} corrections across {len(issues)} rows")
        
        return issues, corrections
    
    def _llm_analyze_batch(self, batch_df: pd.DataFrame, all_columns: List[str]):
        """Send batch to LLM for anomaly detection and correction suggestions.
        
        Returns:
            Tuple of (anomalies_list, corrections_dict) where:
            - anomalies_list: List of anomaly dicts
            - corrections_dict: {(row_idx, column): corrected_value}
        """
        import json
        
        # Prepare batch data
        batch_data = []
        for idx, row in batch_df.iterrows():
            batch_data.append({
                'row_index': int(idx),
                'data': row.to_dict()
            })
        
        prompt = f"""Analyze these {len(batch_df)} data rows for ANY anomalies or data quality issues AND provide corrections.

Data rows:
{json.dumps(batch_data, indent=2, default=str)}

Identify ALL issues including:
- Format inconsistencies
- Typos and misspellings
- Invalid values
- Logical inconsistencies
- Missing relationships
- Semantic errors
- Data type mismatches
- Outliers or unusual patterns

For EACH issue found, provide a suggested correction.

Return ONLY valid JSON in this exact format:
{{
    "anomalies": [
        {{
            "row_index": <original_row_index>,
            "column": "<column_name>",
            "value": "<problematic_value>",
            "issue_type": "<type_of_issue>",
            "description": "<detailed_description>",
            "severity": "high|medium|low",
            "suggested_correction": "<corrected_value>"
        }}
    ]
}}

IMPORTANT:
- For EVERY anomaly, provide a "suggested_correction" with the corrected value
- The correction should be the exact value to replace the problematic value
- If the value should be deleted/cleared, use empty string ""
- Only include rows that have actual issues. If a row is correct, omit it from the response.
- Be thorough but accurate. Focus on real data quality problems."""

        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            
            logger.debug(f"      → Sending LLM API request for {len(batch_df)} rows (detection + corrections)")
            llm_start = time.time()
            
            messages = [
                SystemMessage(content="You are a data quality expert. Analyze data for anomalies, provide corrections, and return structured JSON."),
                HumanMessage(content=prompt)
            ]
            
            response = self.llm.invoke(messages)
            llm_time = time.time() - llm_start
            
            logger.debug(f"      ← LLM API response received in {llm_time:.2f}s")
            
            content = response.content.strip()
            
            # Try to extract JSON if wrapped in markdown
            if '```json' in content:
                content = content.split('```json')[1].split('```')[0].strip()
            elif '```' in content:
                content = content.split('```')[1].split('```')[0].strip()
            
            result = json.loads(content)
            anomalies = result.get('anomalies', [])
            
            # Extract corrections from anomalies
            corrections = {}
            for anomaly in anomalies:
                row_idx = anomaly.get('row_index')
                column = anomaly.get('column')
                correction = anomaly.get('suggested_correction')
                
                if row_idx is not None and column and correction is not None:
                    corrections[(row_idx, column)] = correction
            
            logger.debug(f"      → Parsed {len(anomalies)} anomalies and {len(corrections)} corrections from LLM response")
            return anomalies, corrections
            
        except json.JSONDecodeError as e:
            logger.warning(f"      ⚠️ Failed to parse LLM response as JSON: {e}")
            return [], {}
        except Exception as e:
            logger.warning(f"      ⚠️ LLM analysis failed: {e}")
            return [], {}
    
    def _merge_issues(self, rule_issues: Dict[int, List[Dict]], llm_issues: Dict[int, List[Dict]]) -> Dict[int, List[Dict]]:
        """Merge rule-based and LLM-discovered issues."""
        all_issues = rule_issues.copy()
        
        for row_idx, llm_row_issues in llm_issues.items():
            if row_idx in all_issues:
                # Merge, avoiding duplicates
                existing_types = {(i.get('check_type'), i.get('column'), i.get('issue_type')) 
                                 for i in all_issues[row_idx]}
                for issue in llm_row_issues:
                    key = ('llm_discovered', issue.get('column'), issue.get('issue_type'))
                    if key not in existing_types:
                        all_issues[row_idx].append(issue)
            else:
                all_issues[row_idx] = llm_row_issues
        
        return all_issues
    
    def _convert_to_check_results_format(self, all_issues: Dict[int, List[Dict]], df: pd.DataFrame) -> Dict[str, Any]:
        """Convert row-level issues back to check_results format."""
        # Group issues by type
        issues_by_type = {}
        
        for row_idx, row_issues in all_issues.items():
            for issue in row_issues:
                issue_type = issue.get('check_type', 'llm_discovered')
                if issue_type not in issues_by_type:
                    issues_by_type[issue_type] = []
                
                # Convert to examples format
                example = {
                    'row': row_idx,
                    'value': issue.get('value', ''),
                    'reason': issue.get('description', issue.get('reason', ''))
                }
                
                # Check if we already have this issue type
                found = False
                for existing_issue in issues_by_type[issue_type]:
                    if (existing_issue.get('column') == issue.get('column') and 
                        existing_issue.get('type') == issue.get('issue_type')):
                        existing_issue['examples'].append(example)
                        found = True
                        break
                
                if not found:
                    issues_by_type[issue_type].append({
                        'column': issue.get('column', ''),
                        'type': issue.get('issue_type', 'unknown'),
                        'severity': issue.get('severity', 'medium'),
                        'examples': [example]
                    })
        
        # Convert to check_results format
        checks = {}
        for issue_type, issues in issues_by_type.items():
            total_issues = sum(len(issue.get('examples', [])) for issue in issues)
            checks[issue_type] = {
                'check_type': issue_type,
                'issues': issues,
                'total_issues': total_issues
            }
        
        # Add LLM discovered as a separate check type
        if 'llm_discovered' in checks:
            llm_issues = checks['llm_discovered']['issues']
            total_llm_issues = checks['llm_discovered']['total_issues']
            checks['llm_discovered'] = {
                'check_type': 'llm_discovered',
                'issues': llm_issues,
                'total_issues': total_llm_issues
            }
        
        total_issues = sum(check.get('total_issues', 0) for check in checks.values())
        
        return {
            'checks': checks,
            'total_issues': total_issues,
            'summary': {
                'total_rows': len(df),
                'total_columns': len(df.columns),
                'checks_performed': len(checks),
                'llm_enabled': self.llm_enabled
            }
        }
    
    def run_all_checks(self, df: pd.DataFrame, expected_schema: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
        """Run multi-stage hybrid agentic data quality checks."""
        overall_start = time.time()
        logger.info(f"🔍 Starting multi-stage hybrid data quality checks on {len(df)} rows")
        
        # Stage 1: Rule-based detection (fast, catches obvious issues)
        logger.info("📋 Stage 1: Running rule-based checks...")
        stage1_start = time.time()
        rule_results = super().run_all_checks(df, expected_schema)
        rule_issues = self._extract_row_issues(rule_results)
        known_problematic = set(rule_issues.keys())
        stage1_time = time.time() - stage1_start
        logger.info(f"   ✓ Stage 1 completed in {stage1_time:.2f}s - found {len(known_problematic)} problematic rows")
        
        # Stage 2: LLM discovery (finds what rules missed) + corrections
        llm_issues = {}
        llm_corrections = {}
        if self.llm:
            try:
                llm_issues, llm_corrections = self._llm_detect_anomalies(
                    df,
                    exclude_rows=known_problematic,
                    batch_size=15
                )
                # Store corrections for later use
                self.llm_corrections = llm_corrections
            except Exception as e:
                logger.error(f"   ❌ LLM detection failed: {e}")
                llm_issues = {}
                llm_corrections = {}
                self.llm_corrections = {}
        else:
            logger.info("   ⏭️  Skipping Stage 2 (LLM not available)")
            self.llm_corrections = {}
        
        # Merge and convert to check_results format
        all_issues = self._merge_issues(rule_issues, llm_issues)
        check_results = self._convert_to_check_results_format(all_issues, df)
        
        # Merge with original rule-based results for consistency
        check_results['checks'].update(rule_results['checks'])
        
        # Store corrections in check_results for later use
        check_results['llm_corrections'] = llm_corrections
        
        # Recalculate total
        check_results['total_issues'] = sum(
            check.get('total_issues', 0) 
            for check in check_results['checks'].values()
        )
        
        overall_time = time.time() - overall_start
        logger.info(f"✅ All checks completed in {overall_time:.2f}s - Total issues: {check_results['total_issues']}, LLM corrections: {len(llm_corrections)}")
        
        return check_results
