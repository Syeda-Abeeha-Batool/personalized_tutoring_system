import React from 'react';
import './SessionStats.css';

function SessionStats({ session, history }) {
  if (!session || history.length === 0) {
    return null;
  }

  const totalReward = history.reduce((sum, entry) => sum + (entry.reward || 0), 0);
  const avgReward = totalReward / (history.length - 1) || 0;
  const correctCount = history.filter(entry => entry.correct).length;
  const totalActions = history.filter(entry => entry.action !== null).length;
  const correctnessRate = totalActions > 0 ? (correctCount / totalActions) * 100 : 0;

  return (
    <div className="session-stats">
      <h2>📊 Session Statistics</h2>
      <div className="stats-grid">
        <div className="stat-card">
          <div className="stat-label">Total Reward</div>
          <div className="stat-value">{totalReward.toFixed(2)}</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Average Reward</div>
          <div className="stat-value">{avgReward.toFixed(2)}</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Correctness Rate</div>
          <div className="stat-value">{correctnessRate.toFixed(1)}%</div>
        </div>
        <div className="stat-card">
          <div className="stat-label">Actions Taken</div>
          <div className="stat-value">{totalActions}</div>
        </div>
      </div>
    </div>
  );
}

export default SessionStats;

