import gymnasium as gym
from stable_baselines3 import PPO

# Create the world, but turn graphics OFF so it trains faster
env = gym.make("Humanoid-v4", render_mode=None)

# Create an empty AI "brain" using the PPO algorithm
print("Creating the brain...")
model = PPO("MlpPolicy", env, verbose=1)

# Tell the brain to practice for 500,000 steps
print("Training... (This will take a few minutes. Go grab a coffee!)")
model.learn(total_timesteps=500_000)

# Save the trained brain to a file
model.save("my_walking_brain")
print("Brain saved successfully!")

env.close()
