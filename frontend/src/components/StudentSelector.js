import React from 'react';
import './StudentSelector.css';

function StudentSelector({
  studentTypes,
  agentTypes,
  selectedStudent,
  selectedAgent,
  onStudentChange,
  onAgentChange,
  onStart,
  onReset,
  loading,
  sessionActive
}) {
  return (
    <div className="student-selector">
      <div className="selector-row">
        <div className="selector-group">
          <label htmlFor="student-type">Student Type:</label>
          <select
            id="student-type"
            value={selectedStudent || ''}
            onChange={(e) => onStudentChange(e.target.value)}
            disabled={sessionActive || loading}
          >
            <option value="">Select a student type...</option>
            {studentTypes.map(type => (
              <option key={type.value} value={type.value}>
                {type.label}
              </option>
            ))}
          </select>
          {selectedStudent && (
            <span className="description">
              {studentTypes.find(t => t.value === selectedStudent)?.description}
            </span>
          )}
        </div>

        <div className="selector-group">
          <label htmlFor="agent-type">Agent Type:</label>
          <select
            id="agent-type"
            value={selectedAgent}
            onChange={(e) => onAgentChange(e.target.value)}
            disabled={sessionActive || loading}
          >
            {agentTypes.map(type => (
              <option key={type.value} value={type.value}>
                {type.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="button-group">
        <button
          className="btn btn-primary"
          onClick={onStart}
          disabled={!selectedStudent || loading || sessionActive}
        >
          {loading ? 'Loading...' : 'Start Session'}
        </button>
        {sessionActive && (
          <button
            className="btn btn-secondary"
            onClick={onReset}
            disabled={loading}
          >
            Reset Session
          </button>
        )}
      </div>
    </div>
  );
}

export default StudentSelector;

