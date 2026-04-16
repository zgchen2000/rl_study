import gymnasium as gym
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
import torch
import numpy as np
import time
from dqn_network import DQN  # 假设你的网络结构写在 dqn_network.py 中
import ale_py

gym.register_envs(ale_py)

# ==========================================
# 1. 创建演示环境 (开启 render_mode，不加奖励塑形)
# ==========================================
def make_demo_env(env_name):
    # 加入 render_mode="human" 以显示游戏窗口
    env = gym.make(env_name, frameskip=1, render_mode="human")
    
    # ⚠️ 注意：这里故意去掉了 TetrisRewardShaping！
    # 因为我们想在演示中看到 AI 真实的消行得分，而不是训练用的辅助奖励
    
    env = AtariPreprocessing(env, frame_skip=4, screen_size=84, grayscale_obs=True, scale_obs=True)
    env = FrameStackObservation(env, stack_size=4)
    return env

# ==========================================
# 2. 演示主循环
# ==========================================
def play_demo(model_path="tetris_dqn.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # ⚠️ 修改为俄罗斯方块的环境名字
    ENV_NAME = "ALE/Tetris-v5"
    env = make_demo_env(ENV_NAME)
    
    num_actions = env.action_space.n
    obs_shape = env.observation_space.shape

    # 初始化网络并加载训练好的权重
    policy_net = DQN(obs_shape, num_actions).to(device)
    
    try:
        policy_net.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
        print(f"Successfully loaded model weights from {model_path}")
    except FileNotFoundError:
        print(f"Error: Could not find '{model_path}'. Please ensure the training finished and saved the model.")
        return

    policy_net.eval()

    state, _ = env.reset()
    episode_reward = 0
    done = False

    print("Starting Tetris demo... Watch the AI play!")
    
    # 开始游戏循环
    while not done:
        with torch.no_grad():
            state_tensor = torch.FloatTensor(np.array(state)).unsqueeze(0).to(device)
            q_values = policy_net(state_tensor)
            action = q_values.max(1)[1].item()

        # 与环境交互
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        episode_reward += reward  # 这里累加的是纯正的消除得分 (如果没有消除就是 0)
        state = next_state
        
        # 俄罗斯方块可以稍微加快一点演示速度
        time.sleep(0.005)

    print(f"Demo Finished! Real Game Score achieved: {episode_reward}")
    
    time.sleep(2)
    env.close()

if __name__ == '__main__':
    play_demo()