# Starting the Frontend Demo

## Prerequisites

1. **Train the models first:**
   ```bash
   python demo.py
   ```
   This will create the trained model files in `models/` directory.

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Install Node.js dependencies:**
   ```bash
   cd frontend
   npm install
   cd ..
   ```

## Running the Frontend

### Option 1: Manual (Two Terminals)

**Terminal 1 - Start Backend:**
```bash
python backend/app.py
```
The backend will run on `http://localhost:5000`

**Terminal 2 - Start Frontend:**
```bash
cd frontend
npm start
```
The frontend will open at `http://localhost:3000`

### Option 2: Using the Scripts

**Windows:**
```bash
# Terminal 1
python backend/app.py

# Terminal 2
cd frontend && npm start
```

**Linux/Mac:**
```bash
# Terminal 1
python backend/app.py &

# Terminal 2
cd frontend && npm start
```

## Usage

1. Open `http://localhost:3000` in your browser
2. Select a student type (e.g., "Fast Learner")
3. Select an agent type (Q-Learning or Meta-Q-Learning)
4. Click "Start Session"
5. Either:
   - Click action buttons manually, or
   - Use "Auto" mode to let the agent decide
6. Watch the real-time updates:
   - Mastery and engagement progress bars
   - Q-value charts
   - Session statistics
   - Action feedback

## Troubleshooting

- **Backend not connecting**: Make sure the backend is running on port 5000
- **Models not found**: Run `python demo.py` first to train the models
- **CORS errors**: Make sure `flask-cors` is installed: `pip install flask-cors`
- **Port already in use**: Change the port in `backend/app.py` or kill the process using port 5000/3000

