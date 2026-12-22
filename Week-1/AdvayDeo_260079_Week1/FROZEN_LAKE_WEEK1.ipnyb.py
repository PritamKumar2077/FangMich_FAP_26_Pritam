import gymnasium as gym 
import random
import matplotlib.pyplot as plt

env = gym.make(
    'FrozenLake-v1',
    desc=None,
    map_name="4x4",
    is_slippery=False,
    success_rate=1.0/3.0,
    reward_schedule=(1, 0, 0),
    render_mode = None
)

#playing around
# state,info = env.reset()
# print(env.observation_space)  
# print(env.action_space)
# print(env.step(1))

q_table = [[0.0 for _ in range(4)] for _ in range(16)]

gamma = 0.99
alpha = 0.15
epsilon = 1
epsilon_min=0.05
epsilon_decay=0.9
num_action=4
num_episodes = 5000
decay_steps = 2500

def choose_action(state, epsilon):
    if random.random() < epsilon:
        return random.randrange(num_action)

    best = max(q_table[state])
    best_actions = []
    for a in range(len(q_table[state])):
        val = q_table[state][a]

        if val == best:
            best_actions.append(a)
    return random.choice(best_actions)

reward_cumulative = []
sma_100 = []
sma_episodes = []
temp = 0
for episode in range(num_episodes+1):
    total_reward = 0
    state, info = env.reset()

    for step in range(101):
        action = choose_action(state,epsilon)
        next_state, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = truncated or terminated 

        if done:
            best_next_q = 0.0
        else:
            best_next_q = max(q_table[next_state])

        td_target = reward + gamma*best_next_q
        td_error = td_target - q_table[state][action]
        q_table[state][action] += alpha*td_error
        state = next_state

        if done:
            break

    epsilon = max(epsilon_min,epsilon*epsilon_decay)
    #epsilon = max(epsilon_min, epsilon - (1-epsilon_min)/decay_steps)

    if(episode%100 == 0 and episode!=0):
        temp2 = reward_cumulative[-1] - reward_cumulative[-100]
        sma_100.append(temp2/100)
        sma_episodes.append(episode)

    temp+=total_reward
    reward_cumulative.append(temp)




fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

ax1.plot(reward_cumulative, label="Cumulative Reward")
ax1.set_title("Cumulative Reward")
ax1.set_xlabel("Episodes")
ax1.set_ylabel("Total Wins")
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2.plot(sma_episodes, sma_100, label="100-Ep Win Rate", color="hotpink")
ax2.set_title("Simple Moving Average (100 Episodes)")
ax2.set_xlabel("Episodes")
ax2.set_ylabel("Win Rate (0 to 1)")
ax2.set_ylim(-0.05, 1.05)
ax2.grid(True, alpha=0.3)
ax2.legend()

fig.suptitle(
    f"FrozenLake-v1 (4x4, slippery)  |  alpha={alpha}, gamma={gamma},"
    f" epsilon_decay={epsilon_decay}, eps_min={epsilon_min}, linear decay, decay_steps={decay_steps}",
    fontsize=11,
    y=0.99,
)
plt.tight_layout()
plt.show()

plt.show()

env.close()

eval_env = gym.make(
    "FrozenLake-v1",
    desc=None,
    map_name="4x4",
    is_slippery=True,
    success_rate=1.0 / 3.0,
    reward_schedule=(1, 0, 0),
    render_mode="human",
)

for _ in range(50):
  state, info = eval_env.reset()
  done = False
  while not done:
    action = choose_action(state, epsilon=0.0)
    next_state, reward, terminated, truncated, info = eval_env.step(action)
    state = next_state
    done = terminated or truncated
   

eval_env.close()      





        







