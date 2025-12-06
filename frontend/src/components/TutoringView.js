import React from 'react';
import './TutoringView.css';

const ACTION_NAMES = [
  'Teach Concept',
  'Practice Problem',
  'Give Hint',
  'Advanced Question',
  'Skip/Reinforce'
];

function TutoringView({ session, history, onStep, loading }) {
  const latestEntry = history[history.length - 1];
  const isDone = session?.done;

  return (
    <div className="tutoring-view">
      <div className="tutoring-header">
        <h2>📚 Tutoring Session</h2>
        <div className="session-info">
          <span>Step: {session?.state?.step || 0} {isDone ? '(Completed)' : '/ 50'}</span>
          <span className={`status ${isDone ? 'done' : 'active'}`}>
            {isDone ? '✓ Completed' : '● Active'}
          </span>
        </div>
      </div>

      <div className="current-state">
        <div className="state-card">
          <div className="state-label">Mastery Level</div>
          <div className="state-value">
            <div className="progress-bar">
              <div
                className="progress-fill"
                style={{ width: `${(session?.state?.mastery || 0) * 100}%` }}
              />
            </div>
            <span className="percentage">
              {(session?.state?.mastery || 0) * 100}%
            </span>
          </div>
        </div>

        <div className="state-card">
          <div className="state-label">Engagement</div>
          <div className="state-value">
            <div className="progress-bar">
              <div
                className="progress-fill engagement"
                style={{ width: `${(session?.state?.engagement || 0) * 100}%` }}
              />
            </div>
            <span className="percentage">
              {(session?.state?.engagement || 0) * 100}%
            </span>
          </div>
        </div>
      </div>

      {latestEntry && latestEntry.action !== null && (
        <div className="last-action">
          <h3>Last Action</h3>
          <div className="action-card">
            <div className="action-name">{latestEntry.action_name}</div>
            <div className="action-details">
              <span className={`reward ${latestEntry.reward > 0 ? 'positive' : 'negative'}`}>
                Reward: {latestEntry.reward.toFixed(2)}
              </span>
              <span className={`correctness ${latestEntry.correct ? 'correct' : 'incorrect'}`}>
                {latestEntry.correct ? '✓ Correct' : '✗ Incorrect'}
              </span>
            </div>
            {latestEntry.message && (
              <div className="action-message">{latestEntry.message}</div>
            )}
          </div>
        </div>
      )}

      {isDone && (
        <div className="completion-message">
          <h3>🎉 Session Completed!</h3>
          <p>
            {session?.state?.mastery >= 0.95 
              ? `Student has reached ${(session.state.mastery * 100).toFixed(1)}% mastery!`
              : `Reached maximum steps (${session?.state?.step || 0}/50).`
            }
          </p>
          <p className="completion-note">
            You can continue to see how the student performs, or reset to start a new session.
          </p>
        </div>
      )}

      <div className="action-buttons">
        <h3>Take Action</h3>
        <div className="button-grid">
          {ACTION_NAMES.map((name, idx) => (
            <button
              key={idx}
              className="action-btn"
              onClick={() => onStep(idx)}
              disabled={loading}
            >
              {name}
            </button>
          ))}
        </div>
        <button
          className="action-btn auto"
          onClick={() => onStep(null)}
          disabled={loading}
        >
          🤖 Auto (Recommended)
        </button>
      </div>

      {session?.q_values && (
        <div className="recommendation">
          <h3>💡 Recommendation</h3>
          <p>
            The agent recommends: <strong>{session.q_values.action_names[session.q_values.max_action]}</strong>
          </p>
        </div>
      )}
    </div>
  );
}

export default TutoringView;

