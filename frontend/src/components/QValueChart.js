import React from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import './QValueChart.css';

function QValueChart({ qValues, title }) {
  if (!qValues || !qValues.values) {
    return (
      <div className="q-value-chart">
        <h2>{title}</h2>
        <p>No Q-values available</p>
      </div>
    );
  }

  const data = qValues.action_names.map((name, idx) => ({
    action: name,
    value: qValues.values[idx],
    isMax: idx === qValues.max_action
  }));

  return (
    <div className="q-value-chart">
      <h2>{title}</h2>
      <div className="chart-info">
        <p>Max Q-value: <strong>{qValues.max_value.toFixed(3)}</strong></p>
        <p>Recommended: <strong>{qValues.action_names[qValues.max_action]}</strong></p>
      </div>
      <ResponsiveContainer width="100%" height={300}>
        <BarChart data={data} margin={{ top: 20, right: 30, left: 20, bottom: 60 }}>
          <CartesianGrid strokeDasharray="3 3" />
          <XAxis
            dataKey="action"
            angle={-45}
            textAnchor="end"
            height={100}
            interval={0}
          />
          <YAxis label={{ value: 'Q-Value', angle: -90, position: 'insideLeft' }} />
          <Tooltip
            formatter={(value) => value.toFixed(3)}
            labelStyle={{ color: '#333' }}
          />
          <Legend />
          <Bar
            dataKey="value"
            fill="#667eea"
            name="Q-Value"
            radius={[8, 8, 0, 0]}
          >
            {data.map((entry, index) => (
              <Bar
                key={`cell-${index}`}
                fill={entry.isMax ? '#764ba2' : '#667eea'}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <div className="chart-legend">
        <span className="legend-item">
          <span className="legend-color" style={{ background: '#667eea' }}></span>
          Q-Value
        </span>
        <span className="legend-item">
          <span className="legend-color" style={{ background: '#764ba2' }}></span>
          Recommended Action
        </span>
      </div>
    </div>
  );
}

export default QValueChart;

