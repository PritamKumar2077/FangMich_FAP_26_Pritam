import gymnasium as gym
from gymnasium.envs.toy_text.frozen_lake import generate_random_map
import numpy as np
import matplotlib.pyplot as plt
#imp variables
map_size = 6
l_rate = 2
gamma = 0.95
episodes = 1000
max_steps = 2 * map_size
total_reward = np.zeros(episodes)
cumulated_reward = np.zeros(episodes)
epsilon = 0.9
e_min = 0.05
e_decay = 0.995
desc =generate_random_map(size=map_size)
lake = gym.make(
    'FrozenLake-v1',
    desc=desc,
    is_slippery=False,
    reward_schedule=(map_size*2, -5, -0.5),
    #render_mode = 'human'
)

q_table = np.zeros((lake.observation_space.n, lake.action_space.n))

print("Training started...")

for episode in range(episodes):

    state, info = lake.reset()

    for step in range(max_steps):

        # epsilon...
        if np.random.random() < epsilon:
            action = lake.action_space.sample()
        else:
            action = np.argmax(q_table[state])

        next_state, reward, terminated, truncated, info = lake.step(action)
        #reward += int((int(next_state/map_size) + next_state%map_size)/10)
        total_reward[episode] += reward
        
        if (terminated or truncated):
            t = reward
        else:
            t = reward + gamma * np.max(q_table[next_state])

        q_table[state, action] += l_rate * (t - q_table[state, action])

        state = next_state
        if terminated or truncated:
            break
    cumulated_reward[episode] = total_reward[episode] + cumulated_reward[episode-1]
    epsilon = max(e_min, epsilon * e_decay)

print("\nTraining completed!")

lake.close()
x = np.arange(1, episodes+1)
plt.plot(x,total_reward)
plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Q-Learning: FrozenLake Training Progress")
plt.grid(True)
plt.plot(x,cumulated_reward)
plt.show()