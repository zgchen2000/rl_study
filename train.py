import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
from dqn_network import DQN
import ale_py

gym.register_envs(ale_py)

class TetrisRewardShaping(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # 重新定义奖励规则，帮助 AI 度过极其困难的“新手期”
        shaped_reward = 0.0

        if reward > 0:
            # 1. 巨大正反馈：如果 AI 真的瞎猫碰上死耗子消除了行 (得分了)，给予极高奖励！
            # Atari 的 reward 通常是分数的差值，我们将其规范化为巨大的正信号
            shaped_reward = 10.0 
        elif terminated:
            # 2. 死亡惩罚：游戏结束（方块堆到顶了），给予严厉的负反馈
            shaped_reward = -1.0
        else:
            # 3. 生存奖励：只要没死，每走一步给一点点微小的正向奖励 (0.01)
            # 这会鼓励 AI 尽可能把方块放平，拖延死亡时间，从而增加意外消行的概率
            shaped_reward = 0.01 
            
        return obs, shaped_reward, terminated, truncated, info

def make_env(env_name="ALE/Tetris-v5"):
    # 初始化环境
    env = gym.make(env_name, frameskip=1)
    
    # ⚠️ 必须在图像处理之前，先套上我们的自定义奖励规则
    env = TetrisRewardShaping(env)
    
    # 标准 Atari 预处理
    env = AtariPreprocessing(env, frame_skip=4, screen_size=84, grayscale_obs=True, scale_obs=True)
    env = FrameStackObservation(env, stack_size=4)
    
    return env

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        # 将 Gym 返回的 LazyFrames 转换为 numpy array
        state = np.array(state, copy=False)
        next_state = np.array(next_state, copy=False)
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size))
        return np.array(state), action, reward, np.array(next_state), done

    def __len__(self):
        return len(self.buffer)

def train():
    # --- 超参数设置 ---
    ENV_NAME = "ALE/MarioBros-v5"
    BATCH_SIZE = 32
    GAMMA = 0.99
    EPSILON_START = 1.0
    EPSILON_END = 0.02
    EPSILON_DECAY = 1000000
    TARGET_UPDATE = 1000
    MEMORY_SIZE = 100000
    LR = 1e-4
    NUM_FRAMES = 2000000 # 总训练步数
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available(): # 专为 Apple Silicon 准备的加速
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    env = make_env(ENV_NAME)
    
    # 动作空间和状态空间
    num_actions = env.action_space.n
    obs_shape = env.observation_space.shape # (4, 84, 84)

    # 初始化策略网络和目标网络
    policy_net = DQN(obs_shape, num_actions).to(device)
    target_net = DQN(obs_shape, num_actions).to(device)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=LR)
    memory = ReplayBuffer(MEMORY_SIZE)

    state, _ = env.reset()
    episode_reward = 0

    # 在循环外初始化一个全局最高分记录
    best_reward = -float('inf')
    
    for frame_idx in range(1, NUM_FRAMES + 1):
        # 1. 探索与利用 (Epsilon-Greedy)
        epsilon = EPSILON_END + (EPSILON_START - EPSILON_END) * np.exp(-1. * frame_idx / EPSILON_DECAY)
        
        if random.random() > epsilon:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(np.array(state)).unsqueeze(0).to(device)
                q_value = policy_net(state_tensor)
                action = q_value.max(1)[1].item()
        else:
            action = env.action_space.sample()

        # 2. 与环境交互
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        episode_reward += reward

        clipped_reward = np.sign(reward)

        # 3. 保存经验
        memory.push(state, action, clipped_reward, next_state, done)
        state = next_state

        if done:
            print(f"Frame: {frame_idx} | Episode Reward: {episode_reward} | Epsilon: {epsilon:.3f}")

            if episode_reward > best_reward:
                best_reward = episode_reward
                torch.save(policy_net.state_dict(), "tetris_dqn.pth")
                print(f"🌟 新纪录！最高分更新为: {best_reward}，已保存最佳模型！")
            state, _ = env.reset()
            episode_reward = 0

        # 4. 经验回放与网络更新
        if len(memory) > BATCH_SIZE:
            states, actions, rewards, next_states, dones = memory.sample(BATCH_SIZE)

            states = torch.FloatTensor(states).to(device)
            actions = torch.LongTensor(actions).unsqueeze(1).to(device)
            rewards = torch.FloatTensor(rewards).unsqueeze(1).to(device)
            next_states = torch.FloatTensor(next_states).to(device)
            dones = torch.FloatTensor(dones).unsqueeze(1).to(device)

            # 计算当前 Q 值
            current_q_values = policy_net(states).gather(1, actions)

            # 计算目标 Q 值 (Double DQN 或标准 DQN，这里使用标准 DQN)
            with torch.no_grad():
                max_next_q_values = target_net(next_states).max(1)[0].unsqueeze(1)
                target_q_values = rewards + (GAMMA * max_next_q_values * (1 - dones))

            # 计算损失并优化
            loss = nn.MSELoss()(current_q_values, target_q_values)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if frame_idx % TARGET_UPDATE == 0:
            target_net.load_state_dict(policy_net.state_dict())


    env.close()
    print("Finished!")

if __name__ == '__main__':
    train()