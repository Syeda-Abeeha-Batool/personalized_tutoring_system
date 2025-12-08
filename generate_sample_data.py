"""
Generate synthetic ASSISTments-style data for testing.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os


def generate_sample_assistments_data(
    n_students: int = 100,
    problems_per_student: int = 50,
    output_path: str = 'data/sample_assistments.csv'
):
    """
    Generate synthetic data in ASSISTments format.
    
    Args:
        n_students: Number of students
        problems_per_student: Average problems per student
        output_path: Where to save CSV
    """
    print(f"Generating sample data for {n_students} students...")
    
    data = []
    base_time = datetime.now()
    
    for student_id in range(1, n_students + 1):
        # Student characteristics
        student_type = np.random.choice(['slow', 'fast', 'forgetful', 'resistant'])
        
        if student_type == 'slow':
            learning_rate = 0.05
            base_correctness = 0.4
        elif student_type == 'fast':
            learning_rate = 0.15
            base_correctness = 0.6
        elif student_type == 'forgetful':
            learning_rate = 0.1
            base_correctness = 0.5
        else:  # resistant
            learning_rate = 0.02
            base_correctness = 0.3
        
        # Generate trajectory
        mastery = 0.0
        n_problems = int(np.random.normal(problems_per_student, 10))
        n_problems = max(20, min(100, n_problems))
        
        for problem_idx in range(n_problems):
            # Update mastery
            mastery = min(1.0, mastery + learning_rate * np.random.uniform(0.5, 1.5))
            
            # Forgetful students lose mastery
            if student_type == 'forgetful' and np.random.random() < 0.2:
                mastery *= 0.8
            
            # Determine correctness
            correctness_prob = base_correctness + mastery * 0.5
            correctness_prob = np.clip(correctness_prob, 0.1, 0.95)
            correct = np.random.random() < correctness_prob
            
            # Response time (faster with higher mastery)
            base_time_ms = 15000
            response_time = base_time_ms * (1.5 - mastery * 0.5) * np.random.uniform(0.8, 1.2)
            
            # Hints (more hints when struggling)
            hint_prob = 0.3 * (1 - mastery)
            hint_count = np.random.poisson(hint_prob)
            
            # Attempts
            if correct:
                attempt_count = 1
            else:
                attempt_count = np.random.randint(1, 4)
            
            # Timestamp
            timestamp = base_time + timedelta(seconds=problem_idx * 60)
            
            # Problem and skill IDs
            problem_id = f"P{np.random.randint(1, 200)}"
            skill_id = f"S{np.random.randint(1, 20)}"
            
            data.append({
                'user_id': f"student_{student_id}",
                'problem_id': problem_id,
                'skill_id': skill_id,
                'correct': int(correct),
                'hint_count': hint_count,
                'attempt_count': attempt_count,
                'ms_first_response': int(response_time),
                'timestamp': timestamp.isoformat()
            })
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Save to CSV
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print(f"Generated {len(df)} interactions for {n_students} students")
    print(f"Saved to {output_path}")
    print(f"\nDataset statistics:")
    print(f"  Total interactions: {len(df)}")
    print(f"  Unique students: {df['user_id'].nunique()}")
    print(f"  Unique problems: {df['problem_id'].nunique()}")
    print(f"  Unique skills: {df['skill_id'].nunique()}")
    print(f"  Average correctness: {df['correct'].mean():.2%}")
    print(f"  Average hints per problem: {df['hint_count'].mean():.2f}")
    
    return df


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate sample ASSISTments data')
    parser.add_argument('--students', type=int, default=100, help='Number of students')
    parser.add_argument('--problems', type=int, default=50, help='Avg problems per student')
    parser.add_argument('--output', type=str, default='data/sample_assistments.csv', help='Output path')
    
    args = parser.parse_args()
    
    generate_sample_assistments_data(
        n_students=args.students,
        problems_per_student=args.problems,
        output_path=args.output
    )
