"""Data quality correctors for fixing identified issues."""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
from datetime import datetime
import re
import phonenumbers
from phonenumbers import geocoder, carrier
import pycountry


class DataCorrector:
    """Comprehensive data corrector for fixing data quality issues."""
    
    def __init__(self):
        self.corrections_applied = []
    
    def correct_nulls_and_missing(self, df: pd.DataFrame, strategy: str = 'drop') -> pd.DataFrame:
        """Correct null and missing values."""
        df_corrected = df.copy()
        
        if strategy == 'drop':
            df_corrected = df_corrected.dropna()
        elif strategy == 'fill_forward':
            df_corrected = df_corrected.fillna(method='ffill')
        elif strategy == 'fill_backward':
            df_corrected = df_corrected.fillna(method='bfill')
        elif strategy == 'fill_empty_string':
            df_corrected = df_corrected.fillna('')
        
        self.corrections_applied.append({
            'type': 'nulls_and_missing',
            'strategy': strategy,
            'rows_affected': len(df) - len(df_corrected)
        })
        
        return df_corrected
    
    def standardize_phone_numbers(self, df: pd.DataFrame, phone_column: str, default_country: str = 'US') -> pd.DataFrame:
        """Standardize phone numbers to E.164 format."""
        if phone_column not in df.columns:
            return df
        
        df_corrected = df.copy()
        corrected_count = 0
        
        for idx, phone in df_corrected[phone_column].items():
            if pd.isna(phone) or phone == '':
                continue
            
            phone_str = str(phone).strip()
            
            try:
                # Try to parse the phone number
                parsed = phonenumbers.parse(phone_str, default_country)
                if phonenumbers.is_valid_number(parsed):
                    standardized = phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
                    df_corrected.at[idx, phone_column] = standardized
                    corrected_count += 1
            except:
                # If parsing fails, try to clean and parse again
                cleaned = re.sub(r'[^\d+]', '', phone_str)
                if cleaned.startswith('+'):
                    try:
                        parsed = phonenumbers.parse(cleaned, None)
                        if phonenumbers.is_valid_number(parsed):
                            standardized = phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
                            df_corrected.at[idx, phone_column] = standardized
                            corrected_count += 1
                    except:
                        pass
        
        self.corrections_applied.append({
            'type': 'phone_standardization',
            'column': phone_column,
            'corrected_count': corrected_count
        })
        
        return df_corrected
    
    def correct_email_format(self, df: pd.DataFrame, email_column: str = 'Email') -> pd.DataFrame:
        """Correct email format issues."""
        if email_column not in df.columns:
            return df
        
        df_corrected = df.copy()
        corrected_count = 0
        email_pattern = re.compile(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$')
        
        for idx, email in df_corrected[email_column].items():
            if pd.isna(email) or email == '':
                continue
            
            email_str = str(email).strip()
            
            # Fix common email issues
            if ' at ' in email_str.lower() or ' dot ' in email_str.lower():
                # Replace " at " with "@" and " dot " with "."
                corrected_email = email_str.lower().replace(' at ', '@').replace(' dot ', '.')
                if email_pattern.match(corrected_email):
                    df_corrected.at[idx, email_column] = corrected_email
                    corrected_count += 1
            elif not email_pattern.match(email_str):
                # Try to fix other common issues
                if '@' not in email_str:
                    # Try to infer email format
                    parts = email_str.split()
                    if len(parts) >= 2:
                        potential_email = f"{parts[0]}@{'.'.join(parts[1:])}"
                        if email_pattern.match(potential_email):
                            df_corrected.at[idx, email_column] = potential_email
                            corrected_count += 1
        
        self.corrections_applied.append({
            'type': 'email_correction',
            'column': email_column,
            'corrected_count': corrected_count
        })
        
        return df_corrected
    
    def correct_city_country_mapping(self, df: pd.DataFrame, city_col: str = 'City', country_col: str = 'Country') -> pd.DataFrame:
        """Correct city/country mismatches."""
        if city_col not in df.columns or country_col not in df.columns:
            return df
        
        df_corrected = df.copy()
        corrected_count = 0
        
        # City to country mapping (simplified - in production, use a proper geocoding service)
        city_country_map = {
            'Paris': 'France',
            'Tokyo': 'Japan',
            'London': 'UK',
            'New York': 'USA',
            'Cupertino': 'USA',
            'Sydney': 'Australia',
            'Toronto': 'Canada',
            'Berlin': 'Germany',
            'Miami': 'USA',
            'Chicago': 'USA'
        }
        
        # Country name normalization
        country_normalization = {
            'United States': 'USA',
            'US': 'USA',
            'United Kingdom': 'UK',
            'England': 'UK',
            'Unted States': 'USA',  # Typo fix
            'JP': 'Japan',
            'FR': 'France',
            'DE': 'Germany',
            'AU': 'Australia',
            'CA': 'Canada'
        }
        
        for idx, row in df_corrected.iterrows():
            city = str(row[city_col]).strip() if pd.notna(row[city_col]) else ''
            country = str(row[country_col]).strip() if pd.notna(row[country_col]) else ''
            
            if not city or not country:
                continue
            
            # Normalize country name
            if country in country_normalization:
                df_corrected.at[idx, country_col] = country_normalization[country]
                corrected_count += 1
                country = country_normalization[country]
            
            # Fix city-country mismatches
            if city in city_country_map:
                expected_country = city_country_map[city]
                if country != expected_country:
                    df_corrected.at[idx, country_col] = expected_country
                    corrected_count += 1
        
        self.corrections_applied.append({
            'type': 'city_country_correction',
            'corrected_count': corrected_count
        })
        
        return df_corrected
    
    def standardize_date_formats(self, df: pd.DataFrame, date_columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Standardize date formats to YYYY-MM-DD."""
        if date_columns is None:
            date_columns = [col for col in df.columns if 'date' in col.lower() or 'birth' in col.lower()]
        
        df_corrected = df.copy()
        corrected_count = 0
        
        date_formats = [
            '%Y-%m-%d',
            '%m/%d/%Y',
            '%d/%m/%Y',
            '%Y/%m/%d',
            '%d-%m-%Y',
            '%m-%d-%Y',
            '%B %d, %Y',
            '%b %d, %Y',
            '%d %B %Y',
            '%d %b %Y',
            '%Y-%m-%d %H:%M:%S',
            '%m/%d/%Y %H:%M:%S'
        ]
        
        for col in date_columns:
            if col not in df_corrected.columns:
                continue
            
            for idx, date_value in df_corrected[col].items():
                if pd.isna(date_value) or date_value == '':
                    continue
                
                if isinstance(date_value, str):
                    date_str = date_value.strip()
                    parsed = False
                    
                    for fmt in date_formats:
                        try:
                            dt = datetime.strptime(date_str, fmt)
                            standardized = dt.strftime('%Y-%m-%d')
                            df_corrected.at[idx, col] = standardized
                            corrected_count += 1
                            parsed = True
                            break
                        except ValueError:
                            continue
                    
                    # Try to parse with dateutil as fallback
                    if not parsed:
                        try:
                            from dateutil import parser
                            dt = parser.parse(date_str)
                            standardized = dt.strftime('%Y-%m-%d')
                            df_corrected.at[idx, col] = standardized
                            corrected_count += 1
                        except:
                            pass
        
        self.corrections_applied.append({
            'type': 'date_standardization',
            'columns': date_columns,
            'corrected_count': corrected_count
        })
        
        return df_corrected
    
    def correct_semantic_data(self, df: pd.DataFrame, column: str, corrections: Optional[Dict[str, str]] = None) -> pd.DataFrame:
        """Correct semantic issues in data (typos, standardizations)."""
        if column not in df.columns:
            return df
        
        df_corrected = df.copy()
        corrected_count = 0
        
        # Default corrections (can be extended)
        default_corrections = {
            'AAPL': 'Apple Inc.',
            'Amazn': 'Amazon',
            'Apple': 'Apple Inc.',
            'Google': 'Google LLC',
            'Microsoft': 'Microsoft Corporation',
            'Netflix': 'Netflix Inc.',
            'Tesla': 'Tesla Inc.',
            'Amazon': 'Amazon.com Inc.'
        }
        
        if corrections:
            default_corrections.update(corrections)
        
        for idx, value in df_corrected[column].items():
            if pd.isna(value) or value == '':
                continue
            
            value_str = str(value).strip()
            if value_str in default_corrections:
                df_corrected.at[idx, column] = default_corrections[value_str]
                corrected_count += 1
        
        self.corrections_applied.append({
            'type': 'semantic_correction',
            'column': column,
            'corrected_count': corrected_count
        })
        
        return df_corrected
    
    def standardize_height(self, df: pd.DataFrame, height_column: str = 'Height') -> pd.DataFrame:
        """Standardize height measurements to cm."""
        if height_column not in df.columns:
            return df
        
        df_corrected = df.copy()
        corrected_count = 0
        
        for idx, height in df_corrected[height_column].items():
            if pd.isna(height) or height == '':
                continue
            
            height_str = str(height).strip()
            
            # Check if already in cm
            if 'cm' in height_str.lower():
                continue
            
            # Convert from feet and inches
            if 'ft' in height_str.lower() or 'in' in height_str.lower():
                try:
                    # Extract feet and inches
                    feet_match = re.search(r'(\d+)\s*ft', height_str.lower())
                    inches_match = re.search(r'(\d+)\s*in', height_str.lower())
                    
                    feet = int(feet_match.group(1)) if feet_match else 0
                    inches = int(inches_match.group(1)) if inches_match else 0
                    
                    total_inches = feet * 12 + inches
                    cm = round(total_inches * 2.54)
                    
                    df_corrected.at[idx, height_column] = f"{cm} cm"
                    corrected_count += 1
                except:
                    pass
        
        self.corrections_applied.append({
            'type': 'height_standardization',
            'column': height_column,
            'corrected_count': corrected_count
        })
        
        return df_corrected
    
    def apply_all_corrections(self, df: pd.DataFrame, corrections_config: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
        """Apply all corrections based on configuration."""
        if corrections_config is None:
            corrections_config = {
                'fix_nulls': True,
                'standardize_dates': True,
                'correct_emails': True,
                'fix_city_country': True,
                'standardize_heights': True,
                'correct_semantic': True
            }
        
        df_corrected = df.copy()
        
        if corrections_config.get('fix_nulls', False):
            df_corrected = self.correct_nulls_and_missing(df_corrected, strategy='fill_empty_string')
        
        if corrections_config.get('standardize_dates', False):
            df_corrected = self.standardize_date_formats(df_corrected)
        
        if corrections_config.get('correct_emails', False):
            df_corrected = self.correct_email_format(df_corrected)
        
        if corrections_config.get('fix_city_country', False):
            df_corrected = self.correct_city_country_mapping(df_corrected)
        
        if corrections_config.get('standardize_heights', False):
            df_corrected = self.standardize_height(df_corrected)
        
        if corrections_config.get('correct_semantic', False):
            df_corrected = self.correct_semantic_data(df_corrected, 'Company')
        
        return df_corrected
