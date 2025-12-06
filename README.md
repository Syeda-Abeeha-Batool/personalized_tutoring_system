# Meta-Q-Learning for Personalized Tutoring System

A Complete Architecture, Implementation Guide, and Demo Instructions

------------------------------------------------------------------------

## 📌 Overview

This project implements **Meta-Q-Learning** in a **Personalized
Intelligent Tutoring System (ITS)**.\
The goal is to adapt teaching strategies dynamically using meta-learning
on top of classical Q-learning to estimate optimal pedagogical actions
for individual students.

------------------------------------------------------------------------

## 🎯 Objective

-   Build a **synthetic student simulator** with multiple learning
    profiles\
-   Train:
    -   **Baseline Q-learning tutor**
    -   **Meta-Q-learning tutor** (learns learning rates + state-action
        shaping)
-   Build a **tutoring environment**\
-   Compare both models\
-   Provide a minimal **React frontend** for a demo\
-   Prepare results suitable for a **research paper**

------------------------------------------------------------------------

## 📁 Project Structure

    implementation/
    │
    ├── envs/                      # Tutoring environment
    │   ├── __init__.py
    │   ├── tutoring_env.py
    │   └── student_simulator.py
    │
    ├── agents/                    # RL agents
    │   ├── __init__.py
    │   ├── q_learning.py
    │   └── meta_q_learning.py
    │
    ├── training/                  # Training and evaluation
    │   ├── __init__.py
    │   ├── train_q.py
    │   ├── train_meta_q.py
    │   └── evaluate.py
    │
    ├── backend/                   # Flask API server
    │   └── app.py
    │
    ├── frontend/                  # React frontend
    │   ├── public/
    │   ├── src/
    │   │   ├── components/
    │   │   ├── App.js
    │   │   └── index.js
    │   ├── package.json
    │   └── README.md
    │
    ├── models/                    # Saved trained models
    │
    ├── results/                   # Results and plots
    │
    ├── demo.py                    # Quick demo script
    ├── requirements.txt
    └── README.md

------------------------------------------------------------------------

## 🧠 1. Synthetic Student Simulator

We simulate 4 student types:

  Type                         Description           Behavior
  ---------------------------- --------------------- -------------------------
  Slow Learner                 Improves gradually    Reward increases slowly
  Fast Learner                 Quickly adapts        High early rewards
  Forgetful                    Loses past learning   Reward fluctuates
  Resistant / Low Engagement   Hard to teach         Reward stays low

Simulator outputs: - Reward\
- Updated mastery\
- Stochastic response

------------------------------------------------------------------------

## 🏫 2. Tutoring Environment

State features: - Mastery level\
- Engagement\
- Learning profile estimate\
- Last action

Actions: - Teach concept\
- Give practice problem\
- Give hint\
- Give advanced question\
- Skip or reinforce

Reward: - Based on correctness\
- + small shaping reward for engagement

------------------------------------------------------------------------

## 🤖 3. Baseline Q-Learning Agent

Standard Q-table:

    Q[s,a] ← Q[s,a] + α * ( r + γ max(Q[s’, :]) − Q[s,a] )

------------------------------------------------------------------------

## ⚡ 4. Meta-Q-Learning Agent

Learns: - Learning rate **α** per state\
- Action bias using meta-gradient:

    α ← α + β * ∂Loss/∂α

The meta-learner tunes the base Q-learner online.

------------------------------------------------------------------------

## 🏋️ 5. Training Scripts

### Quick Demo (Train both and compare):

    python demo.py

### Train baseline Q-learning:

    python training/train_q.py

### Train meta-Q-learning:

    python training/train_meta_q.py

### Evaluate and generate plots:

    python training/evaluate.py

------------------------------------------------------------------------

## 📊 6. Research Paper Results

The system will automatically produce:

-   Learning curves\
-   Reward progression\
-   Performance across student types\
-   Comparative table between Q-learning and Meta-Q-learning

------------------------------------------------------------------------

## 🌐 7. React Frontend (Real-time Demo)

A complete React frontend for real-time interaction with the tutoring system.

**Features:**
- Student profile selection
- Real-time tutoring steps with visual feedback
- Interactive Q-value graphs
- Session statistics and recommendations
- Auto-action mode using agent recommendations

**To run the frontend:**

1. **Start the backend server:**
   ```bash
   python backend/app.py
   ```

2. **In a new terminal, start the React frontend:**
   ```bash
   cd frontend
   npm install
   npm start
   ```

3. **Open your browser:**
   Navigate to `http://localhost:3000`

The frontend will connect to the backend API and allow you to:
- Select different student types and agents
- Watch real-time tutoring sessions
- See Q-values update as actions are taken
- View session statistics and recommendations

------------------------------------------------------------------------

## 🧪 8. Demo Flow

1.  Train both agents (or use `python demo.py`)\
2.  Run evaluation to see comparison results\
3.  Launch backend: `python backend/app.py`\
4.  Launch frontend: `cd frontend && npm start`\
5.  Interactively show how the meta-agent adapts in real-time

------------------------------------------------------------------------

## 🚀 Quick Start

### Training and Evaluation

1. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the complete demo (trains both agents and compares):**
   ```bash
   python demo.py
   ```
   This will train both agents and generate comparison results.

3. **Or train/evaluate separately:**
   ```bash
   # Train Q-learning
   python training/train_q.py --episodes 500
   
   # Train Meta-Q-learning
   python training/train_meta_q.py --episodes 500
   
   # Evaluate and compare
   python training/evaluate.py
   ```

### Running the Frontend (Real-time Demo)

1. **Make sure models are trained** (run `python demo.py` first)

2. **Install Node.js dependencies:**
   ```bash
   cd frontend
   npm install
   cd ..
   ```

3. **Start the backend server** (Terminal 1):
   ```bash
   python backend/app.py
   ```

4. **Start the React frontend** (Terminal 2):
   ```bash
   cd frontend
   npm start
   ```

5. **Open your browser** to `http://localhost:3000`

See `START_FRONTEND.md` for detailed instructions.

## 📝 Citation (if needed)

    This project uses classical Q-learning and meta-gradient methods
    applied to personalized tutoring environments.

------------------------------------------------------------------------

## 👩‍💻 Contact

For improvements, feel free to ask for extensions.
