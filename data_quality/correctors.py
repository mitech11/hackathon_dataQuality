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
    
    def apply_llm_corrections(self, df: pd.DataFrame, llm_corrections: Dict[tuple[int, str], str]) -> pd.DataFrame:
        """Apply LLM-suggested corrections to the dataframe.
        
        Args:
            df: DataFrame to correct
            llm_corrections: Dictionary mapping (row_index, column) -> corrected_value
        
        Returns:
            Corrected DataFrame
        """
        if not llm_corrections:
            return df
        
        df_corrected = df.copy()
        corrected_count = 0
        
        for (row_idx, column), corrected_value in llm_corrections.items():
            if row_idx in df_corrected.index and column in df_corrected.columns:
                original_value = df_corrected.at[row_idx, column]
                df_corrected.at[row_idx, column] = corrected_value
                corrected_count += 1
        
        self.corrections_applied.append({
            'type': 'llm_corrections',
            'corrected_count': corrected_count,
            'total_corrections': len(llm_corrections)
        })
        
        return df_corrected
    
    def correct_nulls_and_missing(self, df: pd.DataFrame, strategy: str = 'drop') -> pd.DataFrame:
        """Correct null and missing values."""
        df_corrected = df.copy()
        
        if strategy == 'drop':
            df_corrected = df_corrected.dropna()
        elif strategy == 'fill_forward':
            df_corrected = df_corrected.ffill()
        elif strategy == 'fill_backward':
            df_corrected = df_corrected.bfill()
        elif strategy == 'fill_empty_string':
            df_corrected = df_corrected.fillna('')
        
        self.corrections_applied.append({
            'type': 'nulls_and_missing',
            'strategy': strategy,
            'rows_affected': len(df) - len(df_corrected)
        })
        
        return df_corrected
    
    def standardize_phone_numbers(self, df: pd.DataFrame, phone_column: str = 'Phone_Number', country_column: str = 'Country') -> pd.DataFrame:
        """Standardize phone numbers to E.164 format with proper country code handling."""
        if phone_column not in df.columns:
            return df
        
        df_corrected = df.copy()
        corrected_count = 0
        
        # Country to ISO country code mapping
        country_to_iso = {
            'USA': 'US',
            'US': 'US',
            'United States': 'US',
            'Unted States': 'US',  # Typo variant
            'UK': 'GB',
            'United Kingdom': 'GB',
            'England': 'GB',
            'Canada': 'CA',
            'Australia': 'AU',
            'Japan': 'JP',
            'Germany': 'DE',
            'France': 'FR'
        }
        
        def clean_phone_number(phone_str: str) -> tuple:
            """Clean phone number and extract extension if present."""
            if not phone_str or pd.isna(phone_str):
                return None, None
            
            phone_str = str(phone_str).strip()
            
            # Remove common extra text patterns
            extra_text_patterns = [
                r'\s*\(cell\)',
                r'\s*\(home\)',
                r'\s*\(work\)',
                r'\s*\(mobile\)',
                r'\s*\(office\)',
                r'\s*\(fax\)',
                r'\s*\(direct\)',
                r'\s*\(main\)',
                r'\s*\(toll-free\)',
                r'\s*\(voicemail\)',
                r'\s*\(pager\)',
                r'\s*\(emergency\)',
                r'\s*\(after hours\)',
                r'\s*\(24/7\)',
                r'\s*\(hotline\)',
                r'\s*\(support\)',
                r'\s*\(sales\)',
                r'\s*\(service\)',
                r'\s*\(help\)',
                r'\s*\(info\)',
                r'\s*\(contact\)',
                r'\s*\(reach\)',
                r'\s*\(call\)',
                r'\s*\(phone\)',
                r'\s*\(tel\)',
                r'\s*\(number\)',
                r'\s*\(line\)',
                r'\s*\(office line\)',
                r'\s*\(direct line\)',
                r'\s*\(main line\)',
                r'\s*\(business\)',
                r'\s*\(personal\)',
                r'\s*\(private\)',
                r'\s*\(public\)',
                r'\s*\(shared\)',
                r'\s*\(common\)',
                r'\s*\(general\)',
                r'\s*\(specific\)',
                r'\s*\(unique\)',
                r'\s*\(primary\)',
                r'\s*\(secondary\)',
                r'\s*\(backup\)',
                r'\s*\(alternate\)',
                r'\s*\(other\)',
                r'\s*\(additional\)',
                r'\s*\(extra\)',
                r'\s*\(spare\)',
                r'\s*\(reserve\)',
                r'\s*\(temporary\)',
                r'\s*\(permanent\)',
                r'\s*\(current\)',
                r'\s*\(old\)',
                r'\s*\(new\)',
                r'\s*\(updated\)',
                r'\s*\(changed\)',
                r'\s*\(modified\)',
                r'\s*\(edited\)',
                r'\s*\(corrected\)',
                r'\s*\(fixed\)',
                r'\s*\(verified\)',
                r'\s*\(confirmed\)',
                r'\s*\(validated\)',
                r'\s*\(checked\)',
                r'\s*\(reviewed\)',
                r'\s*\(approved\)',
                r'\s*\(rejected\)',
                r'\s*\(pending\)',
                r'\s*\(active\)',
                r'\s*\(inactive\)',
                r'\s*\(disabled\)',
                r'\s*\(enabled\)',
                r'\s*\(on\)',
                r'\s*\(off\)',
                r'\s*\(yes\)',
                r'\s*\(no\)',
                r'\s*\(true\)',
                r'\s*\(false\)',
                r'\s*\([0-9]+\)',  # Remove trailing numbers in parentheses
                r'\s*tel:',
                r'\s*phone:',
                r'\s*call me at',
                r'@',  # Remove @ symbols
            ]
            
            for pattern in extra_text_patterns:
                phone_str = re.sub(pattern, '', phone_str, flags=re.IGNORECASE)
            
            # Extract extension if present
            extension = None
            ext_patterns = [
                r'\s+ext\.?\s*(\d+)',
                r'\s+extension\s*(\d+)',
                r'\s+x\.?\s*(\d+)',
                r'\s+ext\s*(\d+)',
                r'x(\d+)',
                r'ext(\d+)',
            ]
            
            for pattern in ext_patterns:
                match = re.search(pattern, phone_str, re.IGNORECASE)
                if match:
                    extension = match.group(1)
                    phone_str = re.sub(pattern, '', phone_str, flags=re.IGNORECASE)
                    break
            
            # Remove letters (except in country codes which we'll handle separately)
            # First, try to preserve + and country codes
            phone_str = phone_str.strip()
            
            # Remove letters that aren't part of country codes
            phone_str = re.sub(r'[a-zA-Z]', '', phone_str)
            
            # Clean up multiple spaces, dashes, dots, slashes
            phone_str = re.sub(r'[\s\.\/]+', '', phone_str)
            
            # Remove invalid characters but keep + and digits
            phone_str = re.sub(r'[^\d+]', '', phone_str)
            
            # Handle multiple + signs (take the first one and remove duplicates)
            if '+' in phone_str:
                parts = phone_str.split('+')
                # Remove empty strings and take the first non-empty part after +
                non_empty_parts = [p for p in parts if p]
                if non_empty_parts:
                    phone_str = '+' + non_empty_parts[0]  # Take first country code
                else:
                    phone_str = phone_str.replace('+', '')
            
            # Handle 00 prefix (international format) - convert to +
            if phone_str.startswith('00') and not phone_str.startswith('+'):
                phone_str = '+' + phone_str[2:]
            
            # Remove leading zeros after country code
            if phone_str.startswith('+'):
                # Remove leading zeros after the +
                phone_str = '+' + phone_str[1:].lstrip('0')
            else:
                phone_str = phone_str.lstrip('0')
            
            return phone_str if phone_str else None, extension
        
        for idx, row in df_corrected.iterrows():
            phone = row[phone_column] if phone_column in row else None
            
            if pd.isna(phone) or phone == '':
                continue
            
            # Get country from row
            country = None
            if country_column in df_corrected.columns:
                country_val = row[country_column]
                if pd.notna(country_val):
                    country = country_to_iso.get(str(country_val).strip(), 'US')
            
            default_country = country if country else 'US'
            
            # Clean the phone number
            cleaned_phone, extension = clean_phone_number(str(phone))
            
            if not cleaned_phone:
                continue
            
            standardized = None
            
            # Try parsing with different strategies
            strategies = [
                # Strategy 1: Parse as-is with country context
                lambda p, c: phonenumbers.parse(p, c),
                # Strategy 2: If it starts with +, parse without country
                lambda p, c: phonenumbers.parse(p, None) if p.startswith('+') else None,
                # Strategy 3: Add country code if missing
                lambda p, c: phonenumbers.parse(f"+{p}", None) if not p.startswith('+') and len(p) >= 10 else None,
                # Strategy 4: Try with 00 prefix (international format)
                lambda p, c: phonenumbers.parse(p.replace('00', '+', 1), None) if p.startswith('00') else None,
            ]
            
            for strategy in strategies:
                try:
                    parsed = strategy(cleaned_phone, default_country)
                    if parsed and phonenumbers.is_valid_number(parsed):
                        standardized = phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
                        break
                except (phonenumbers.NumberParseException, Exception):
                    continue
            
            # If still not parsed, try to extract digits and reconstruct
            digits_only = None
            if not standardized:
                # Extract all digits
                digits_only = re.sub(r'[^\d]', '', cleaned_phone)
                
                # If we have a country, try to construct a valid number
                if digits_only and len(digits_only) >= 10:
                    try:
                        # Try different lengths for local vs international
                        if len(digits_only) == 10 and default_country:
                            # Assume it's a local number, add country code
                            country_code_map = {
                                'US': '1', 'CA': '1', 'GB': '44', 'AU': '61',
                                'JP': '81', 'DE': '49', 'FR': '33'
                            }
                            country_code = country_code_map.get(default_country, '1')
                            full_number = f"+{country_code}{digits_only}"
                            parsed = phonenumbers.parse(full_number, None)
                            if phonenumbers.is_valid_number(parsed):
                                standardized = phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
                        elif len(digits_only) > 10:
                            # Might have country code already
                            # Try with + prefix
                            try:
                                parsed = phonenumbers.parse(f"+{digits_only}", None)
                                if phonenumbers.is_valid_number(parsed):
                                    standardized = phonenumbers.format_number(parsed, phonenumbers.PhoneNumberFormat.E164)
                            except:
                                pass
                    except:
                        pass
            
            # If we got a standardized number, update the dataframe
            if standardized:
                df_corrected.at[idx, phone_column] = standardized
                corrected_count += 1
            # If we couldn't parse but have digits, try one more time with default country
            elif digits_only and len(digits_only) >= 10:
                try:
                    # Last resort: try with default country code
                    if default_country == 'US' or default_country == 'CA':
                        if len(digits_only) == 10:
                            full_number = f"+1{digits_only}"
                            parsed = phonenumbers.parse(full_number, None)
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
                            from dateutil import parser as date_parser
                            dt = date_parser.parse(date_str)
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
                'correct_semantic': True,
                'standardize_phones': True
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
        
        if corrections_config.get('standardize_phones', False):
            df_corrected = self.standardize_phone_numbers(df_corrected)
        
        return df_corrected
