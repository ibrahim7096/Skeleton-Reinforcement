from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO
import gymnasium as gym
import os
# The only backend both Gymnasium and Windows MuJoCo accept!
os.environ["MUJOCO_GL"] = "glfw"


# 1. Create environment
env = gym.make("Humanoid-v4", render_mode="rgb_array")

# 2. Wrap to record video
env = RecordVideo(env, video_folder="video_output",
                  episode_trigger=lambda x: True)

# 3. Load model and run simulation
model = PPO.load("my_walking_brain")
obs, info = env.reset()

print("Recording video... please wait.")

for _ in range(1000):
    action, _states = model.predict(obs)
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        break

env.close()
print("Video saved! Check the video_output folder.")
