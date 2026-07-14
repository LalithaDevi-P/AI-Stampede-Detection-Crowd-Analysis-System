import numpy as np
from typing import Dict, Any

class FeatureFusionEngine:
    """
    Compresses high-dimensional raw crowd analytics into 4 Master Indices
    to prevent Machine Learning overfitting on small datasets.
    """
    
    def __init__(self):
        # Base weights for fusing metrics. 
        # These represent the relative importance of each sub-feature.
        self.weights = {
            'density': {'avg': 0.4, 'max': 0.4, 'high_ratio': 0.2},
            'kinetic': {'mild': 0.1, 'moderate': 0.3, 'severe': 0.4, 'speed': 0.2},
            'turbulence': {'opposing': 0.3, 'variance': 0.2, 'mod_turb': 0.2, 'high_turb': 0.3},
            'hazard': {'mod_bottleneck': 0.2, 'high_bottleneck': 0.4, 'fall_rate': 0.4}
        }

    def _normalize_value(self, value: float, max_expected: float = 1.0) -> float:
        """Safely normalizes a value between 0.0 and 1.0 to prevent mathematical explosion."""
        if value is None or np.isnan(value):
            return 0.0
        return float(np.clip(value / max_expected, 0.0, 1.0))

    def calculate_density_index(self, raw_features: Dict[str, float]) -> float:
        """
        Fuses spatial volume metrics.
        Answers: 'Is the physical space reaching critical mass?'
        """
        avg_occ = self._normalize_value(raw_features.get('AvgOccupancy', 0))
        max_occ = self._normalize_value(raw_features.get('MaxOccupancy', 0))
        high_ratio = self._normalize_value(raw_features.get('HighDensityRatio', 0))
        
        density_idx = (
            (avg_occ * self.weights['density']['avg']) +
            (max_occ * self.weights['density']['max']) +
            (high_ratio * self.weights['density']['high_ratio'])
        )
        return round(density_idx, 4)

    def calculate_kinetic_energy_index(self, raw_features: Dict[str, float]) -> float:
        """
        Fuses velocity and surge metrics.
        Answers: 'How fast and aggressively is the crowd moving?'
        """
        mild_surge = self._normalize_value(raw_features.get('MildSurgeRate', 0))
        mod_surge = self._normalize_value(raw_features.get('ModerateSurgeRate', 0))
        sev_surge = self._normalize_value(raw_features.get('SevereSurgeRate', 0))
        avg_speed = self._normalize_value(raw_features.get('AvgSpeedRatio', 0))
        
        kinetic_idx = (
            (mild_surge * self.weights['kinetic']['mild']) +
            (mod_surge * self.weights['kinetic']['moderate']) +
            (sev_surge * self.weights['kinetic']['severe']) +
            (avg_speed * self.weights['kinetic']['speed'])
        )
        return round(kinetic_idx, 4)

    def calculate_turbulence_index(self, raw_features: Dict[str, float]) -> float:
        """
        Fuses directional chaos metrics.
        Answers: 'Are movement vectors aligned, or is there a chaotic crush?'
        """
        opposing = self._normalize_value(raw_features.get('OpposingRate', 0))
        variance = self._normalize_value(raw_features.get('AvgVariance', 0))
        mod_turb = self._normalize_value(raw_features.get('ModerateTurbulenceRate', 0))
        high_turb = self._normalize_value(raw_features.get('HighTurbulenceRate', 0))
        
        turbulence_idx = (
            (opposing * self.weights['turbulence']['opposing']) +
            (variance * self.weights['turbulence']['variance']) +
            (mod_turb * self.weights['turbulence']['mod_turb']) +
            (high_turb * self.weights['turbulence']['high_turb'])
        )
        return round(turbulence_idx, 4)

    def calculate_critical_hazard_index(self, raw_features: Dict[str, float]) -> float:
        """
        Fuses localized danger events.
        Answers: 'Are there physical collapses or wall-crush bottlenecks occurring?'
        """
        mod_bottle = self._normalize_value(raw_features.get('ModerateBottleneckRate', 0))
        high_bottle = self._normalize_value(raw_features.get('HighBottleneckRate', 0))
        fall_rate = self._normalize_value(raw_features.get('FallEventRate', 0))
        
        hazard_idx = (
            (mod_bottle * self.weights['hazard']['mod_bottleneck']) +
            (high_bottle * self.weights['hazard']['high_bottleneck']) +
            (fall_rate * self.weights['hazard']['fall_rate'])
        )
        return round(hazard_idx, 4)

    def generate_master_indices(self, raw_features: Dict[str, float]) -> Dict[str, float]:
        """
        Main pipeline method to convert 21 raw features into 4 Master Indices.
        """
        return {
            'Density_Index': self.calculate_density_index(raw_features),
            'Kinetic_Energy_Index': self.calculate_kinetic_energy_index(raw_features),
            'Turbulence_Index': self.calculate_turbulence_index(raw_features),
            'Critical_Hazard_Index': self.calculate_critical_hazard_index(raw_features)
        }

# ==========================================
# Example Usage / Unit Test
# ==========================================
if __name__ == "__main__":
    # Simulated output from your current 21-feature extraction pipeline
    sample_raw_data = {
        'AvgOccupancy': 0.85, 'MaxOccupancy': 0.95, 'HighDensityRatio': 0.70,
        'MildSurgeRate': 0.20, 'ModerateSurgeRate': 0.40, 'SevereSurgeRate': 0.15,
        'OpposingRate': 0.60, 'AvgVariance': 0.55, 'ModerateTurbulenceRate': 0.50,
        'HighTurbulenceRate': 0.80, 'HighBottleneckRate': 0.65, 'ModerateBottleneckRate': 0.40,
        'AvgSpeedRatio': 0.50, 'FallEventRate': 0.10
    }
    
    fusion_engine = FeatureFusionEngine()
    master_indices = fusion_engine.generate_master_indices(sample_raw_data)
    
    print("--- RAW 21 FEATURES COMPRESSED TO 4 MASTER INDICES ---")
    for key, val in master_indices.items():
        print(f"{key}: {val}")