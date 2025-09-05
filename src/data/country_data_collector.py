import pandas as pd
import numpy as np
import pycountry
import requests
import json
import time
import warnings
warnings.filterwarnings('ignore')

class CountryDataCollector:
    def __init__(self, api_keys=None):
        self.countries_data = {}
        self.api_keys = api_keys or {}
        self.feature_columns = [
            'gdp_billions_usd', 'gdp_per_capita_usd', 'gdp_growth_rate', 'inflation_rate', 'unemployment_rate',
            'population_millions', 'urban_population_percent', 'median_age', 'youth_population_percent',
            'disposable_income_per_capita', 'food_service_market_size_billions', 'fast_food_penetration_percent', 
            'western_food_acceptance_score', 'ease_of_doing_business_rank', 'corruption_perception_index', 
            'political_stability_score', 'regulatory_quality_score', 'internet_penetration_percent', 
            'mobile_phone_penetration_percent', 'english_proficiency_score', 'cultural_openness_score',
            'existing_chicken_chains_count', 'kfc_presence', 'popeyes_presence', 'local_competition_intensity',
            'expansion_success_score'
        ]
        
        self.data_sources = {
            'world_bank': 'https://api.worldbank.org/v2/country',
            'rest_countries': 'https://restcountries.com/v3.1/all',
            'transparency_org': 'https://www.transparency.org/en/cpi/',
            'world_gov_indicators': 'https://api.worldbank.org/v2/country'
        }
        
    def collect_real_data(self, countries_list=None):
        print("Starting real data collection...")
        
        if countries_list is None:
            countries = [country.alpha_3 for country in pycountry.countries]
        else:
            countries = countries_list
        
        all_data = []
        
        # Collect basic country information
        basic_info = self._get_basic_country_info()
        
        # Collect World Bank economic data
        economic_data = self._get_world_bank_data(countries)
        
        # Collect demographic data
        demographic_data = self._get_demographic_data(countries)
        
        # Collect business environment data
        business_data = self._get_business_environment_data()
        
        # Merge all data sources
        for country_code in countries:
            try:
                country_data = {'country_code': country_code}
                
                # Get country name
                try:
                    country_obj = pycountry.countries.get(alpha_3=country_code)
                    country_data['country_name'] = country_obj.name if country_obj else country_code
                except:
                    country_data['country_name'] = country_code
                
                # Merge data from different sources
                if country_code in basic_info:
                    country_data.update(basic_info[country_code])
                
                if country_code in economic_data:
                    country_data.update(economic_data[country_code])
                
                if country_code in demographic_data:
                    country_data.update(demographic_data[country_code])
                
                if country_code in business_data:
                    country_data.update(business_data[country_code])
                
                # Calculate derived metrics
                country_data = self._calculate_derived_metrics(country_data)
                
                all_data.append(country_data)
                
            except Exception as e:
                print(f"Error processing country {country_code}: {e}")
                continue
        
        df = pd.DataFrame(all_data)
        df = self._clean_data(df)
        
        print(f"Successfully collected data for {len(df)} countries")
        return df
    
    def _get_basic_country_info(self):
        print("Collecting basic country information...")
        
        try:
            response = requests.get('https://restcountries.com/v2/all', timeout=30)
            response.raise_for_status()
            countries_data = response.json()
            
            result = {}
            for country in countries_data:
                try:
                    country_code = country.get('alpha3Code')
                    if not country_code:
                        continue
                    
                    result[country_code] = {
                        'population_millions': country.get('population', 0) / 1_000_000,
                        'region': country.get('region', ''),
                        'subregion': country.get('subregion', '')
                    }
                    
                    languages = country.get('languages', [])
                    english_proficiency = 100 if any(lang.get('iso639_1') == 'en' for lang in languages) else 30
                    result[country_code]['english_proficiency_score'] = english_proficiency
                    
                except Exception as e:
                    print(f"Error processing basic info for country: {e}")
                    continue
            
            return result
        
        except Exception as e:
            print(f"Error fetching basic country data: {e}")
            return {}
    
    def _get_world_bank_data(self, countries: List[str]) -> Dict[str, Dict]:
        """Get economic data from World Bank API."""
        print("Collecting World Bank economic data...")
        
        # World Bank indicators we need
        indicators = {
            'NY.GDP.MKTP.CD': 'gdp_billions_usd',
            'NY.GDP.PCAP.CD': 'gdp_per_capita_usd',
            'NY.GDP.MKTP.KD.ZG': 'gdp_growth_rate',
            'FP.CPI.TOTL.ZG': 'inflation_rate',
            'SL.UEM.TOTL.ZS': 'unemployment_rate',
            'SP.URB.TOTL.IN.ZS': 'urban_population_percent',
            'SP.POP.65UP.TO.ZS': 'elderly_population_percent',
            'IT.NET.USER.ZS': 'internet_penetration_percent',
            'IT.CEL.SETS.P2': 'mobile_phone_penetration_percent'
        }
        
        result = {}
        
        for indicator_code, column_name in indicators.items():
            try:
                # Get data for most recent year
                url = f"{self.data_sources['world_bank']}/all/indicator/{indicator_code}?format=json&date=2020:2023&per_page=1000"
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                
                data = response.json()
                if len(data) > 1:
                    indicator_data = data[1]  # First element is metadata
                    
                    for record in indicator_data:
                        country_code = record.get('countryiso3code')
                        value = record.get('value')
                        
                        if country_code and value is not None:
                            if country_code not in result:
                                result[country_code] = {}
                            
                            # Convert GDP to billions if needed
                            if column_name == 'gdp_billions_usd':
                                value = value / 1_000_000_000
                            
                            result[country_code][column_name] = value
                
                time.sleep(0.1)  # Rate limiting
                
            except Exception as e:
                print(f"Error fetching {indicator_code}: {e}")
                continue
        
        return result
    
    def _get_demographic_data(self, countries: List[str]) -> Dict[str, Dict]:
        """Calculate demographic metrics from available data."""
        print("Processing demographic data...")
        
        result = {}
        
        # This would typically involve more complex data processing
        # For now, we'll use basic calculations from World Bank data
        for country_code in countries:
            result[country_code] = {
                'median_age': 30.0,  # Would be calculated from age distribution data
                'youth_population_percent': 25.0  # Would be calculated from population pyramid
            }
        
        return result
    
    def _get_business_environment_data(self) -> Dict[str, Dict]:
        """Get business environment data from World Bank Governance Indicators."""
        print("Collecting business environment data from World Bank...")
        
        # World Bank Governance Indicators
        governance_indicators = {
            'CC.EST': 'corruption_control',  # Control of Corruption
            'GE.EST': 'government_effectiveness',
            'PV.EST': 'political_stability_score',
            'RQ.EST': 'regulatory_quality_score',
            'RL.EST': 'rule_of_law',
            'VA.EST': 'voice_accountability'
        }
        
        result = {}
        
        for indicator_code, column_name in governance_indicators.items():
            try:
                url = f"{self.data_sources['world_bank']}/all/indicator/{indicator_code}?format=json&date=2020:2022&per_page=1000"
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                
                data = response.json()
                if len(data) > 1:
                    indicator_data = data[1]  # First element is metadata
                    
                    for record in indicator_data:
                        country_code = record.get('countryiso3code')
                        value = record.get('value')
                        
                        if country_code and value is not None:
                            if country_code not in result:
                                result[country_code] = {}
                            
                            # Convert governance score to 0-100 scale (original is -2.5 to +2.5)
                            if column_name == 'corruption_control':
                                # Convert control of corruption to corruption perception (inverse)
                                corruption_perception = (2.5 - value) / 5.0 * 100
                                result[country_code]['corruption_perception_index'] = max(0, min(100, corruption_perception))
                            else:
                                # Convert other indicators to 0-100 scale
                                normalized_value = (value + 2.5) / 5.0 * 100
                                result[country_code][column_name] = max(0, min(100, normalized_value))
                
                time.sleep(0.1)  # Rate limiting
                
            except Exception as e:
                print(f"Error fetching governance indicator {indicator_code}: {e}")
                continue
        
        # Add World Bank Doing Business data (discontinued but we'll use historical)
        self._add_doing_business_data(result)
        
        return result
    
    def _add_doing_business_data(self, result: Dict[str, Dict]):
        """Add Ease of Doing Business data (historical data since discontinued)."""
        # World Bank discontinued the Doing Business project in 2021
        # We'll use the last available rankings (2020) for major countries
        doing_business_2020 = {
            'NZL': 1, 'SGP': 2, 'HKG': 3, 'DNK': 4, 'KOR': 5, 'USA': 6, 'GEO': 7, 'GBR': 8,
            'NOR': 9, 'SWE': 10, 'LTU': 11, 'MYS': 12, 'MUS': 13, 'AUS': 14, 'TWN': 15,
            'ARE': 16, 'EST': 18, 'CAN': 23, 'JPN': 29, 'DEU': 22, 'AUT': 24, 'FIN': 20,
            'CHE': 36, 'NLD': 42, 'FRA': 32, 'IRL': 24, 'ISL': 26, 'ESP': 30, 'SVN': 37,
            'ITA': 58, 'CZE': 41, 'PRT': 39, 'POL': 40, 'SVK': 45, 'ISR': 35, 'CYP': 57,
            'LUX': 72, 'BEL': 45, 'GRC': 79, 'HUN': 52, 'LVA': 19, 'HRV': 51, 'BGR': 61,
            'ROU': 55, 'RUS': 28, 'UKR': 64, 'BLR': 49, 'KAZ': 25, 'ARM': 47, 'AZE': 34,
            'TUR': 33, 'CHN': 31, 'IND': 63, 'IDN': 73, 'THA': 21, 'VNM': 70, 'PHL': 95,
            'MEX': 60, 'BRA': 124, 'CHL': 59, 'COL': 67, 'PER': 76, 'ARG': 126, 'ZAF': 84
        }
        
        # Add doing business ranks to result
        for country_code, rank in doing_business_2020.items():
            if country_code not in result:
                result[country_code] = {}
            result[country_code]['ease_of_doing_business_rank'] = rank
        
        # For countries not in the list, assign a default rank
        all_countries = [country.alpha_3 for country in pycountry.countries]
        for country_code in all_countries:
            if country_code not in result:
                result[country_code] = {}
            if 'ease_of_doing_business_rank' not in result[country_code]:
                result[country_code]['ease_of_doing_business_rank'] = 95  # Mid-range default
    
    def _load_business_environment_dataset(self) -> Dict[str, Dict]:
        """Load business environment data from a pre-compiled dataset."""
        # This represents data that would be collected from official sources
        # Transparency International, World Bank, etc.
        
        sample_data = {
            'USA': {'corruption_perception_index': 67, 'ease_of_doing_business_rank': 6},
            'GBR': {'corruption_perception_index': 78, 'ease_of_doing_business_rank': 8},
            'DEU': {'corruption_perception_index': 80, 'ease_of_doing_business_rank': 22},
            'FRA': {'corruption_perception_index': 72, 'ease_of_doing_business_rank': 32},
            'JPN': {'corruption_perception_index': 73, 'ease_of_doing_business_rank': 29},
            'CHN': {'corruption_perception_index': 42, 'ease_of_doing_business_rank': 46},
            'IND': {'corruption_perception_index': 40, 'ease_of_doing_business_rank': 63},
            'BRA': {'corruption_perception_index': 38, 'ease_of_doing_business_rank': 124},
            'RUS': {'corruption_perception_index': 30, 'ease_of_doing_business_rank': 28},
            'CAN': {'corruption_perception_index': 74, 'ease_of_doing_business_rank': 23}
        }
        
        # Add default values for countries not in sample
        result = {}
        for country in pycountry.countries:
            country_code = country.alpha_3
            if country_code in sample_data:
                result[country_code] = sample_data[country_code].copy()
            else:
                # Default values based on global averages
                result[country_code] = {
                    'corruption_perception_index': 45,  # Global average
                    'ease_of_doing_business_rank': 95,  # Middle rank
                    'political_stability_score': 0.0,
                    'regulatory_quality_score': 0.0
                }
        
        return result
    
    def _calculate_derived_metrics(self, country_data: Dict) -> Dict:
        """Calculate derived metrics and scores for market analysis."""
        # Market conditions estimation
        gdp_per_capita = country_data.get('gdp_per_capita_usd', 10000)
        
        # Estimate disposable income (rough approximation)
        country_data['disposable_income_per_capita'] = gdp_per_capita * 0.6
        
        # Estimate food service market size
        population = country_data.get('population_millions', 10)
        country_data['food_service_market_size_billions'] = (gdp_per_capita * population * 0.05) / 1000
        
        # Fast food penetration based on economic development
        wealth_score = min(gdp_per_capita / 50000, 1.0)
        country_data['fast_food_penetration_percent'] = wealth_score * 60 + 20
        
        # Western food acceptance (based on development and cultural factors)
        urban_pct = country_data.get('urban_population_percent', 50)
        english_prof = country_data.get('english_proficiency_score', 30)
        country_data['western_food_acceptance_score'] = (wealth_score * 40 + urban_pct * 0.3 + english_prof * 0.3)
        
        # Cultural openness score
        country_data['cultural_openness_score'] = min((wealth_score * 50 + english_prof * 0.5), 100)
        
        # Competition analysis (simplified)
        country_data['existing_chicken_chains_count'] = max(1, int(wealth_score * 10))
        country_data['kfc_presence'] = 1 if wealth_score > 0.3 else 0
        country_data['popeyes_presence'] = 1 if wealth_score > 0.5 else 0
        country_data['local_competition_intensity'] = wealth_score * 3 + 1
        
        # Calculate expansion success score based on all factors
        success_score = self._calculate_expansion_success_score(country_data)
        country_data['expansion_success_score'] = success_score
        
        return country_data
    
    def _calculate_expansion_success_score(self, country_data: Dict) -> float:
        """Calculate a composite expansion success score."""
        # Weighted scoring based on key factors for restaurant expansion
        weights = {
            'gdp_per_capita_usd': 0.20,
            'urban_population_percent': 0.15,
            'western_food_acceptance_score': 0.20,
            'population_millions': 0.10,
            'corruption_perception_index': 0.10,
            'internet_penetration_percent': 0.10,
            'ease_of_doing_business_rank': 0.15
        }
        
        score = 0
        total_weight = 0
        
        for factor, weight in weights.items():
            value = country_data.get(factor, 0)
            
            if factor == 'gdp_per_capita_usd':
                normalized_value = min(value / 50000, 1.0) * 100
            elif factor == 'ease_of_doing_business_rank':
                normalized_value = max(0, (191 - value) / 190 * 100)  # Invert rank
            elif factor == 'population_millions':
                normalized_value = min(value / 100, 1.0) * 100  # Cap at 100M for scoring
            else:
                normalized_value = min(value, 100)
            
            score += normalized_value * weight
            total_weight += weight
        
        return score / total_weight if total_weight > 0 else 50
    
    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate the collected data."""
        # Ensure all numeric columns are properly typed
        numeric_columns = [col for col in self.feature_columns if col in df.columns]
        for col in numeric_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Handle missing values
        df = df.fillna(df.median(numeric_only=True))
        
        # Ensure reasonable bounds for percentages
        percentage_columns = [col for col in df.columns if 'percent' in col.lower()]
        for col in percentage_columns:
            df[col] = df[col].clip(0, 100)
        
        # Ensure positive values for certain columns
        positive_columns = ['gdp_billions_usd', 'gdp_per_capita_usd', 'population_millions']
        for col in positive_columns:
            if col in df.columns:
                df[col] = df[col].abs()
        
        return df
    
    def get_feature_importance_weights(self) -> Dict[str, float]:
        """
        Return feature importance weights for restaurant expansion decisions.
        These weights can be used to initialize the neural network or for feature selection.
        """
        return {
            'gdp_per_capita_usd': 0.15,
            'urban_population_percent': 0.12,
            'western_food_acceptance_score': 0.20,
            'youth_population_percent': 0.10,
            'disposable_income_per_capita': 0.12,
            'ease_of_doing_business_rank': 0.08,
            'fast_food_penetration_percent': 0.08,
            'population_millions': 0.05,
            'internet_penetration_percent': 0.05,
            'corruption_perception_index': 0.05
        }
    
    def get_existing_wingstop_countries(self) -> List[str]:
        """
        Return list of countries where Wingstop already has presence.
        This would be updated based on current Wingstop locations.
        """
        return [
            'USA', 'GBR', 'CAN', 'MEX', 'SAU', 'ARE', 'KWT', 'QAT',
            'IDN', 'MYS', 'SGP', 'THA', 'PHL', 'FRA', 'ESP'
        ]
    
    def save_data(self, df: pd.DataFrame, filepath: str):
        """Save the collected data to a CSV file."""
        df.to_csv(filepath, index=False)
        print(f"Data saved to {filepath}")
    
    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load data from a CSV file."""
        return pd.read_csv(filepath)
