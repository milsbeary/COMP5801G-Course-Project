"""
Defines the function for the trained MAPPO policy simulation
Used the model that went through the whole training process

Last modified on December 2nd, 2026 by M. H. Kent
"""

#Import needed general libraries
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from pathlib import Path
import copy

#Import functions and classes from scripts I have built
from mall_env import MallEnv
from mappo import MAPPO
from general_statistics import mess_count_func, ind_mess_stats


#Define our main function to run the simulation

def mappo_total_sim(timesteps, seed, mess_frequency, mess_count, num_robots, num_drones, gen_vid=True):
    """
    Runs our simulation using a trained MAPPO policy

    timesteps: The amount of timesteps we want in the simulation
    seed: What seed we set for reproducibility
    mess_frequency: How often messes happen
    mess_count: The maximum amount of messes generated
    num_robots: The number of cleaning robots
    num_drones: The number of surveillance drones
    gen_vid: Determines if we want to generate video frames
    """
     #Create the environment
    env = MallEnv(num_robots=num_robots, num_drones=num_drones, mess_frequency=mess_frequency, max_steps=timesteps, seed=seed)

    #Create MAPPO and load trained weights
    mappo = MAPPO(env)

    #Set our paths
    base_dir = Path(__file__).resolve().parent
    mappo.load(base_dir / "mappo_model.pt")

    #Set seed for Torch
    torch.manual_seed(seed)

    #Reset the environment
    observations = env.reset(seed=seed)

    print(f"Mall generated successfully! Mall dimensions: {env.mall.shape}")

    #Setting up the simulation 
    the_frames = []
    count_dict = {}
    total_reward = 0
    act_mess = pd.DataFrame(columns=["ID", "row", "col", "Start_Time", "Time_In_Mall", "End_Time", "Agent"])
    inact_mess = pd.DataFrame(columns=["ID", "row", "col", "Start_Time", "Time_In_Mall", "End_Time", "Agent"])

    #Run the simulation
    for i in tqdm(range(timesteps), desc="Running MAPPO Simulation"):

        #Let the trained actors select actions
        with torch.no_grad():
            actions, _ = mappo.select_actions(observations)

        #Execute the actions
        observations, rewards, done = env.step(actions)

        #Keep track of the total reward
        total_reward += sum(rewards)

        #Keep track of the number of messes
        count_dict = mess_count_func(i, env.messes, 1, count_dict)

        #Keep track of individual mess statistics
        act_mess, inact_mess = ind_mess_stats( i, env.messes, 1, act_mess, inact_mess)

        #Save copies of the environment and agents for this frame
        if gen_vid:
            the_frames.append([i, env.messes.copy(), env.spotted_messes.copy(), copy.deepcopy(env.cleaning_robots), copy.deepcopy(env.surv_drones)])

        #End the simulation if the environment is done
        if done:
            break

    #Processing results
    print("Concatenating tables")
    mess_stats = pd.concat([act_mess, inact_mess], ignore_index=True)
    mess_stats["Policy"] = "Total_MAPPO"
    tot_mess_stats = pd.DataFrame(list(count_dict.items()), columns=["Time", "Number_Of_Messes"])
    tot_mess_stats["Policy"] = "Total_MAPPO"

    #Print general simulation statistics
    print(f"Total reward: {total_reward:.2f}")
    print(f"Messes cleaned: {env.cleaned_messes}")

    #Return the dataframes so we can process them in the main function
    return mess_stats, tot_mess_stats, the_frames, env.mall