"""
ASSISTments dataset loader.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import List, Dict, Any
import warnings

from .data_structures import Interaction, StudentTrajectory, ActionType


class ASSISTmentsLoader:
    """Load and parse ASSISTments skill builder dataset."""
    
    def __init__(self):
        self.metadata = {}
    
    def load(self, filepath: str, max_students: int = None) -> List[StudentTrajectory]:
        """
        Load ASSISTments dataset from CSV.
        
        Args:
            filepath: Path to CSV file
            max_students: Maximum number of students to load (for speed)
            
        Returns:
            List of StudentTrajectory objects
        """
        print(f"Loading ASSISTments data from {filepath}...")
        
        # Read CSV
        try:
            df = pd.read_csv(filepath)
        except Exception as e:
            raise ValueError(f"Failed to load CSV: {e}")
        
        # Validate required columns
        required_cols = ['user_id', 'correct']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            # Try alternative column names
            col_mapping = {
                'Anon Student Id': 'user_id',
                'Problem Name': 'problem_id',
                'Correct First Attempt': 'correct',
                'First Transaction Time': 'ms_first_response'
            }
            df = df.rename(columns=col_mapping)
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Add missing columns with defaults
        if 'problem_id' not in df.columns:
            if 'log_id' in df.columns:
                df['problem_id'] = df['log_id'].astype(str)
            elif 'sequence_id' in df.columns:
                df['problem_id'] = df['sequence_id'].astype(str)
            else:
                df['problem_id'] = df.index.astype(str)
        
        if 'ms_first_response' not in df.columns:
            # Generate synthetic timestamps based on row order
            df['ms_first_response'] = df.groupby('user_id').cumcount() * 60000  # 1 minute apart
        
        # Drop rows with missing critical data
        df = df.dropna(subset=['user_id', 'problem_id', 'correct'])
        
        # Limit students if requested
        if max_students:
            unique_students = df['user_id'].unique()[:max_students]
            df = df[df['user_id'].isin(unique_students)]
        
        # Group by student
        trajectories = []
        for student_id, group in df.groupby('user_id'):
            trajectory = self._parse_student_trajectory(student_id, group)
            if len(trajectory.interactions) > 0:
                trajectories.append(trajectory)
        
        # Store metadata
        self.metadata = {
            'n_students': len(trajectories),
            'n_interactions': sum(len(t) for t in trajectories),
            'n_problems': df['problem_id'].nunique(),
            'avg_trajectory_length': np.mean([len(t) for t in trajectories])
        }
        
        print(f"Loaded {len(trajectories)} students with {self.metadata['n_interactions']} interactions")
        
        return trajectories
    
    def _parse_student_trajectory(self, student_id: str, group: pd.DataFrame) -> StudentTrajectory:
        """Parse interactions for a single student."""
        interactions = []
        
        for idx, row in group.iterrows():
            try:
                interaction = self._parse_interaction(row)
                interactions.append(interaction)
            except Exception as e:
                warnings.warn(f"Failed to parse interaction for student {student_id}: {e}")
                continue
        
        # Create trajectory
        trajectory = StudentTrajectory(
            student_id=str(student_id),
            interactions=interactions,
            metadata={}
        )
        
        # Sort by timestamp
        trajectory.sort_by_time()
        
        return trajectory
    
    def _parse_interaction(self, row: pd.Series) -> Interaction:
        """Parse a single interaction from CSV row."""
        # Parse timestamp
        timestamp = self._parse_timestamp(row.get('ms_first_response', 0))
        
        # Parse correctness
        correct = bool(row['correct']) if pd.notna(row['correct']) else False
        
        # Parse hint count
        hint_count = int(row.get('hint_count', 0)) if pd.notna(row.get('hint_count')) else 0
        
        # Parse attempt count
        attempt_count = int(row.get('attempt_count', 1)) if pd.notna(row.get('attempt_count')) else 1
        
        # Parse response time
        response_time = float(row.get('ms_first_response', 0)) if pd.notna(row.get('ms_first_response')) else 0.0
        
        # Map to action type
        action_type = self._map_action_type(row, hint_count, attempt_count)
        
        # Get skill ID
        skill_id = str(row.get('skill_id', row.get('skill_name', 'unknown')))
        
        return Interaction(
            timestamp=timestamp,
            problem_id=str(row['problem_id']),
            skill_id=skill_id,
            action_type=action_type,
            correctness=correct,
            response_time_ms=response_time,
            hint_count=hint_count,
            attempt_count=attempt_count,
            metadata={}
        )
    
    def _parse_timestamp(self, ms_value) -> datetime:
        """Parse timestamp from milliseconds or datetime string."""
        if pd.isna(ms_value):
            return datetime.now()
        
        if isinstance(ms_value, str):
            try:
                return pd.to_datetime(ms_value)
            except:
                return datetime.now()
        
        try:
            # Assume milliseconds since epoch
            return datetime.fromtimestamp(float(ms_value) / 1000.0)
        except:
            return datetime.now()
    
    def _map_action_type(self, row: pd.Series, hint_count: int, attempt_count: int) -> ActionType:
        """
        Map interaction to action type.
        
        Rules:
        - First attempt → TEACH_CONCEPT
        - Repeat attempt → PRACTICE_PROBLEM
        - Hint requested → GIVE_HINT
        - Default → PRACTICE_PROBLEM
        """
        if hint_count > 0:
            return ActionType.GIVE_HINT
        elif attempt_count == 1:
            return ActionType.TEACH_CONCEPT
        else:
            return ActionType.PRACTICE_PROBLEM
    
    def get_metadata(self) -> Dict[str, Any]:
        """Return dataset metadata."""
        return self.metadata
