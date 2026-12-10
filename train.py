from mall_env import MallEnv
from mappo import MAPPO


def main():

    #Create the mall environment
    env = MallEnv(
        num_robots=3,
        num_drones=3,
        mess_frequency=10,
        max_steps=300,
        seed=42,
        shared_reward=0.5 #how much of the cleaning reward is shared between cleaners
    )

    #Initialize MAPPO
    mappo = MAPPO(env)

    #Train the agents for 1000 episodes, save every 50 episodes and save the best model to mappo_best.pt
    mappo.train(1000, checkpoint_path="mappo_model.pt")

    #Save the trained neural networks
    mappo.save("mappo_model.pt")


if __name__ == "__main__":
    main()