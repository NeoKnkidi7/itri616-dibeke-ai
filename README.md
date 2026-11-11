\# Smart Dibeke AI



\## Overview

Smart Dibeke AI is a reinforcement learning system that plays a simplified version of the traditional Southern African game Dibeke. The AI learns through repeated gameplay using Q-learning and improves its performance over time.



\## Game Context

The game is based on:

Dibeke — a traditional Southern African field game where attackers try to reach a safe zone while defenders attempt to stop them.



\## Features

\- Reinforcement Learning (Q-Learning)

\- Self-play training environment

\- Human vs AI gameplay mode

\- Graphical interface using Pygame

\- Performance evaluation and training graphs

\- Save/load trained AI model



\## Machine Learning Concept

The system demonstrates:

\- Task: Decision making in a grid environment

\- Experience: Self-play episodes

\- Performance: Win rate improvement over time



\## Algorithm

Q-learning update rule:

Q(s,a) = Q(s,a) + α \[r + γ max Q(s',a') - Q(s,a)]



\## Project Structure

\- game/ → Game engine

\- ai/ → Q-learning agent + training

\- interface/ → GUI and human gameplay

\- experiments/ → graphs and evaluation

\- saved\_model/ → trained Q-table



\## How to Run



\### 1. Install dependencies

pip install -r requirements.txt



\### 2. Train AI

python ai/train\_agent.py



\### 3. Play Game

python main.py



\### 4. View Graphs

python experiments/graphs.py



\## Requirements

\- Python 3.10+

\- numpy

\- pygame

\- matplotlib

\- pandas



\## Outcome

The AI improves its performance over time, proving that experience enhances decision-making ability.

# Dibeke AI - DQN



\## Install

pip install -r requirements.txt



\## Train

python train\_dqn.py



\## Run AI

python main.py



\## Human vs AI

python interface/human\_vs\_ai.py



\## Author

Neo Nkidi

