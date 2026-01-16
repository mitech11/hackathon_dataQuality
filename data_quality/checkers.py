"""Data quality checkers for detecting issues in datasets."""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from datetime import datetime
import re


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
