"""
Flask backend API for the tutoring system frontend.
"""

import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, jsonify, request, session
from flask_cors import CORS
import numpy as np
import threading
from envs.tutoring_env import TutoringEnv
from envs.student_simulator import StudentType
from agents.q_learning import QLearningAgent
from agents.meta_q_learning import MetaQLearningAgent

app = Flask(__name__)
app.secret_key = 'meta-q-learning-secret-key-change-in-production'
CORS(app)

def to_json_serializable(value):
    """Convert numpy types to Python native types for JSON serialization."""
    # Handle NumPy integers
    if isinstance(value, (np.integer, np.int_, np.intc, np.intp, np.int8,
                         np.int16, np.int32, np.int64, np.uint8, np.uint16,
                         np.uint32, np.uint64)):
        return int(value)
    # Handle NumPy floats (np.float_ removed in NumPy 2.0)
    elif isinstance(value, (np.floating, np.float16, np.float32, np.float64)):
        return float(value)
    # Handle NumPy booleans (np.bool removed in NumPy 2.0)
    elif isinstance(value, np.bool_):
        return bool(value)
    # Handle NumPy arrays
    elif isinstance(value, np.ndarray):
        return value.tolist()
    # Handle Python bool (in case it's already a bool but from numpy context)
    elif isinstance(value, bool):
        return bool(value)
    # Try to convert if it's a numpy scalar type
    elif hasattr(value, 'item'):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    return value

# Global variables for loaded agents
q_agent = None
meta_q_agent = None

# Session storage (thread-safe)
sessions = {}
session_lock = threading.Lock()
session_counter = 0

# Initialize agents
def load_agents():
    """Load trained agents."""
    global q_agent, meta_q_agent
    
    state_dim = 11
    n_actions = 5
    
    # Load Q-learning agent
    q_agent = QLearningAgent(state_dim=state_dim, n_actions=n_actions)
    q_path = 'models/q_learning_agent.pkl'
    if os.path.exists(q_path):
        q_agent.load(q_path)
        print(f"✓ Loaded Q-learning agent from {q_path}")
    else:
        print(f"⚠ Q-learning agent not found at {q_path}")
    
    # Load Meta-Q-learning agent
    meta_q_agent = MetaQLearningAgent(state_dim=state_dim, n_actions=n_actions)
    meta_path = 'models/meta_q_learning_agent.pkl'
    if os.path.exists(meta_path):
        meta_q_agent.load(meta_path)
        print(f"✓ Loaded Meta-Q-learning agent from {meta_path}")
    else:
        print(f"⚠ Meta-Q-learning agent not found at {meta_path}")

# Load agents on startup
load_agents()

@app.route('/api/student-types', methods=['GET'])
def get_student_types():
    """Get list of available student types."""
    types = [
        {
            'value': st.value,
            'label': st.value.replace('_', ' ').title(),
            'description': get_student_description(st)
        }
        for st in StudentType
    ]
    return jsonify(types)

def get_student_description(student_type):
    """Get description for student type."""
    descriptions = {
        StudentType.SLOW_LEARNER: "Improves gradually, needs more time to master concepts",
        StudentType.FAST_LEARNER: "Quickly adapts and learns new concepts rapidly",
        StudentType.FORGETFUL: "Tends to lose past learning, needs reinforcement",
        StudentType.RESISTANT: "Low engagement, harder to teach effectively"
    }
    return descriptions.get(student_type, "Unknown student type")

@app.route('/api/agent-types', methods=['GET'])
def get_agent_types():
    """Get list of available agent types."""
    return jsonify([
        {'value': 'q_learning', 'label': 'Q-Learning (Baseline)'},
        {'value': 'meta_q_learning', 'label': 'Meta-Q-Learning (Adaptive)'}
    ])

@app.route('/api/start-session', methods=['POST'])
def start_session():
    """Start a new tutoring session."""
    global session_counter
    
    data = request.json or {}
    student_type_str = data.get('student_type', 'fast_learner')
    agent_type = data.get('agent_type', 'q_learning')
    
    # Convert string to StudentType
    try:
        student_type = StudentType(student_type_str)
    except ValueError:
        return jsonify({'error': f'Invalid student type: {student_type_str}'}), 400
    
    # Select agent
    if agent_type == 'q_learning':
        agent = q_agent
    elif agent_type == 'meta_q_learning':
        agent = meta_q_agent
    else:
        return jsonify({'error': f'Invalid agent type: {agent_type}'}), 400
    
    if agent is None:
        return jsonify({'error': f'{agent_type} agent not loaded. Please train the model first.'}), 400
    
    # Create environment
    env = TutoringEnv(student_type=student_type, seed=np.random.randint(0, 10000))
    state = env.reset()
    
    # Get initial Q-values
    q_values = get_q_values(agent, state)
    
    # Store session
    with session_lock:
        session_counter += 1
        session_id = f'session_{session_counter}'
        sessions[session_id] = {
            'env': env,
            'agent_type': agent_type,
            'student_type': student_type.value
        }
    
    return jsonify({
        'session_id': session_id,
        'state': {
            'mastery': to_json_serializable(env.student.mastery),
            'engagement': to_json_serializable(env.student.engagement),
            'step': to_json_serializable(env.current_step),
            'student_type': str(student_type.value)
        },
        'q_values': q_values,
        'actions': get_action_names(),
        'message': 'Session started successfully'
    })

@app.route('/api/step', methods=['POST'])
def step():
    """Execute one step in the tutoring session."""
    data = request.json or {}
    session_id = data.get('session_id')
    
    if not session_id:
        return jsonify({'error': 'Session ID required. Please start a session first.'}), 400
    
    # Get session
    with session_lock:
        if session_id not in sessions:
            return jsonify({'error': 'Session not found. Please start a new session.'}), 400
        session_data = sessions[session_id]
        env = session_data['env']
        agent_type = session_data['agent_type']
    
    # Get agent
    agent = q_agent if agent_type == 'q_learning' else meta_q_agent
    if agent is None:
        return jsonify({'error': f'{agent_type} agent not loaded.'}), 400
    
    # Get action
    action = data.get('action')
    if action is None:
        # Auto-select action using agent
        state = env._get_state()
        action = agent.select_action(state, training=False)
    else:
        try:
            action = int(action)
            if action < 0 or action >= 5:
                return jsonify({'error': f'Invalid action: {action}. Must be 0-4.'}), 400
        except (ValueError, TypeError):
            return jsonify({'error': f'Invalid action: {action}'}), 400
    
    # Execute step
    state = env._get_state()
    next_state, reward, done, info = env.step(action)
    
    # Get Q-values for next state
    q_values = get_q_values(agent, next_state)
    
    # Get recommended action
    recommended_action = agent.select_action(next_state, training=False)
    
    return jsonify({
        'session_id': session_id,
        'action_taken': int(action),
        'action_name': get_action_names()[action],
        'reward': to_json_serializable(reward),
        'correct': to_json_serializable(info['correct']),
        'done': to_json_serializable(done),
        'state': {
            'mastery': to_json_serializable(info['mastery']),
            'engagement': to_json_serializable(info['engagement']),
            'step': to_json_serializable(info['step']),
            'student_type': str(info['student_type'])
        },
        'q_values': q_values,
        'recommended_action': int(recommended_action),
        'recommended_action_name': get_action_names()[recommended_action],
        'message': get_action_feedback(action, to_json_serializable(info['correct']), reward)
    })

@app.route('/api/reset', methods=['POST'])
def reset():
    """Reset the current session."""
    data = request.json or {}
    session_id = data.get('session_id')
    
    if not session_id:
        return jsonify({'error': 'Session ID required.'}), 400
    
    # Get session
    with session_lock:
        if session_id not in sessions:
            return jsonify({'error': 'Session not found. Please start a new session.'}), 400
        session_data = sessions[session_id]
        env = session_data['env']
        agent_type = session_data['agent_type']
    
    # Get agent
    agent = q_agent if agent_type == 'q_learning' else meta_q_agent
    if agent is None:
        return jsonify({'error': f'{agent_type} agent not loaded.'}), 400
    
    # Reset environment
    state = env.reset()
    q_values = get_q_values(agent, state)
    
    return jsonify({
        'session_id': session_id,
        'state': {
            'mastery': to_json_serializable(env.student.mastery),
            'engagement': to_json_serializable(env.student.engagement),
            'step': to_json_serializable(env.current_step),
            'student_type': str(env.student_type.value)
        },
        'q_values': q_values,
        'message': 'Session reset successfully'
    })

@app.route('/api/q-values', methods=['GET'])
def get_q_values_endpoint():
    """Get Q-values for current state."""
    session_id = request.args.get('session_id')
    
    if not session_id:
        return jsonify({'error': 'Session ID required.'}), 400
    
    # Get session
    with session_lock:
        if session_id not in sessions:
            return jsonify({'error': 'Session not found.'}), 400
        session_data = sessions[session_id]
        env = session_data['env']
        agent_type = session_data['agent_type']
    
    # Get agent
    agent = q_agent if agent_type == 'q_learning' else meta_q_agent
    if agent is None:
        return jsonify({'error': f'{agent_type} agent not loaded.'}), 400
    
    state = env._get_state()
    q_values = get_q_values(agent, state)
    
    return jsonify({
        'q_values': q_values,
        'state': {
            'mastery': to_json_serializable(env.student.mastery),
            'engagement': to_json_serializable(env.student.engagement),
            'step': to_json_serializable(env.current_step)
        }
    })

def get_q_values(agent, state):
    """Get Q-values for a state."""
    if isinstance(agent, QLearningAgent):
        q_vals = agent._get_q_values(state)
    else:  # MetaQLearningAgent
        q_vals = agent._get_q_values(state)
        bias = agent._get_action_bias(state)
        q_vals = q_vals + bias  # Include bias for Meta-Q-learning
    
    return {
        'values': [float(v) for v in q_vals],
        'action_names': get_action_names(),
        'max_action': int(np.argmax(q_vals)),
        'max_value': float(np.max(q_vals))
    }

def get_action_names():
    """Get list of action names."""
    return [
        'Teach Concept',
        'Practice Problem',
        'Give Hint',
        'Advanced Question',
        'Skip/Reinforce'
    ]

def get_action_feedback(action, correct, reward):
    """Generate feedback message for action."""
    action_names = get_action_names()
    action_name = action_names[action]
    
    if reward > 1.0:
        return f"Great! {action_name} was very effective. Student showed strong improvement."
    elif reward > 0.5:
        return f"Good! {action_name} was effective. Student is learning."
    elif reward > 0:
        return f"Okay. {action_name} had some positive effect."
    else:
        return f"{action_name} didn't work well. Consider trying a different approach."

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'q_agent_loaded': q_agent is not None,
        'meta_q_agent_loaded': meta_q_agent is not None
    })

if __name__ == '__main__':
    print("Starting Flask backend server...")
    print("Make sure you have trained the models first!")
    # Disable debug mode to prevent reload issues with global state
    app.run(debug=False, port=5000, host='0.0.0.0', use_reloader=False)

