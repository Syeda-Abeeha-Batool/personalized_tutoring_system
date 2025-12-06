import React, { useState, useEffect } from 'react';
import axios from 'axios';
import './App.css';
import StudentSelector from './components/StudentSelector';
import TutoringView from './components/TutoringView';
import QValueChart from './components/QValueChart';
import SessionStats from './components/SessionStats';

const API_BASE = process.env.REACT_APP_API_URL || 'http://localhost:5000/api';

function App() {
  const [studentTypes, setStudentTypes] = useState([]);
  const [agentTypes, setAgentTypes] = useState([]);
  const [selectedStudent, setSelectedStudent] = useState(null);
  const [selectedAgent, setSelectedAgent] = useState('meta_q_learning');
  const [session, setSession] = useState(null);
  const [sessionId, setSessionId] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    // Load student types and agent types
    Promise.all([
      axios.get(`${API_BASE}/student-types`),
      axios.get(`${API_BASE}/agent-types`),
      axios.get(`${API_BASE}/health`)
    ])
      .then(([studentRes, agentRes, healthRes]) => {
        setStudentTypes(studentRes.data);
        setAgentTypes(agentRes.data);
        
        if (!healthRes.data.q_agent_loaded || !healthRes.data.meta_q_agent_loaded) {
          setError('Warning: Some agents are not loaded. Please train the models first.');
        }
      })
      .catch(err => {
        setError(`Failed to connect to backend: ${err.message}`);
        console.error(err);
      });
  }, []);

  const startSession = async () => {
    if (!selectedStudent) {
      setError('Please select a student type');
      return;
    }

    setLoading(true);
    setError(null);
    setHistory([]);
    setSessionId(null);
    setSession(null);

    try {
      const response = await axios.post(`${API_BASE}/start-session`, {
        student_type: selectedStudent,
        agent_type: selectedAgent
      });
      setSessionId(response.data.session_id);
      setSession(response.data);
      setHistory([{
        step: 0,
        action: null,
        reward: 0,
        state: response.data.state,
        message: 'Session started'
      }]);
    } catch (err) {
      setError(err.response?.data?.error || err.message);
    } finally {
      setLoading(false);
    }
  };

  const takeStep = async (action = null) => {
    if (!session || !sessionId) return;

    setLoading(true);
    setError(null);

    try {
      const response = await axios.post(`${API_BASE}/step`, { 
        action,
        session_id: sessionId
      });
      const newState = {
        step: response.data.state.step,
        action: response.data.action_taken,
        action_name: response.data.action_name,
        reward: response.data.reward,
        correct: response.data.correct,
        state: response.data.state,
        q_values: response.data.q_values,
        message: response.data.message
      };
      
      setHistory(prev => [...prev, newState]);
      setSession({
        ...session,
        state: response.data.state,
        q_values: response.data.q_values,
        done: response.data.done
      });

      // Don't show error for completion - it's a normal state
      // The UI will show completion message instead
    } catch (err) {
      setError(err.response?.data?.error || err.message);
    } finally {
      setLoading(false);
    }
  };

  const resetSession = async () => {
    if (!sessionId) return;
    
    setLoading(true);
    setError(null);

    try {
      const response = await axios.post(`${API_BASE}/reset`, {
        session_id: sessionId
      });
      setSession(response.data);
      setHistory([{
        step: 0,
        action: null,
        reward: 0,
        state: response.data.state,
        message: 'Session reset'
      }]);
    } catch (err) {
      setError(err.response?.data?.error || err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="App">
      <header className="App-header">
        <h1>🎓 Meta-Q-Learning Tutoring System</h1>
        <p>Personalized Intelligent Tutoring with Adaptive Learning</p>
      </header>

      <div className="App-container">
        {error && (
          <div className={`error-message ${error.includes('Warning') ? 'warning' : ''}`}>
            {error}
          </div>
        )}

        <div className="control-panel">
          <StudentSelector
            studentTypes={studentTypes}
            agentTypes={agentTypes}
            selectedStudent={selectedStudent}
            selectedAgent={selectedAgent}
            onStudentChange={setSelectedStudent}
            onAgentChange={setSelectedAgent}
            onStart={startSession}
            onReset={resetSession}
            loading={loading}
            sessionActive={session !== null}
          />
        </div>

        {session && (
          <div className="main-content">
            <div className="left-panel">
              <TutoringView
                session={session}
                history={history}
                onStep={takeStep}
                loading={loading}
              />
              <SessionStats session={session} history={history} />
            </div>

            <div className="right-panel">
              <QValueChart
                qValues={session.q_values}
                title="Q-Values by Action"
              />
            </div>
          </div>
        )}

        {!session && (
          <div className="welcome-message">
            <h2>Welcome to the Tutoring System!</h2>
            <p>Select a student type and agent, then click "Start Session" to begin.</p>
            <div className="info-box">
              <h3>Student Types:</h3>
              <ul>
                <li><strong>Slow Learner:</strong> Improves gradually, needs more time</li>
                <li><strong>Fast Learner:</strong> Quickly adapts and learns rapidly</li>
                <li><strong>Forgetful:</strong> Tends to lose past learning</li>
                <li><strong>Resistant:</strong> Low engagement, harder to teach</li>
              </ul>
              <h3>Agent Types:</h3>
              <ul>
                <li><strong>Q-Learning:</strong> Baseline agent with fixed learning rate</li>
                <li><strong>Meta-Q-Learning:</strong> Adaptive agent that learns optimal learning rates</li>
              </ul>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;

