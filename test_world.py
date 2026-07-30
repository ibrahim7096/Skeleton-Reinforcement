import gymnasium as gym

# Create the 3D world with graphics turned on ("human" mode)
env = gym.make("Humanoid-v4", render_mode="human")

# Reset the world to put the skeleton at the starting position
env.reset()

# Run the simulation for 1000 frames
for _ in range(1000):
    # Pick a completely random movement
    random_movement = env.action_space.sample()
    
    # Apply that random movement to the skeleton
    env.step(random_movement)

env.close()