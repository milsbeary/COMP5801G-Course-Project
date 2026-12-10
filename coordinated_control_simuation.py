"""
Defines the function for the coordinated control policy simulation

Last modified on November 26th, 2026 by M. H. Kent 
"""

#Define needed general libraries
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import argparse
from tqdm import tqdm
import copy
#from pathlib import Path

#Import functions from scripts I have built
from mall_wing_left import build_mall_wing_left
from mess_generators import random_mess_generator
from mall_renderer import save_simulation_video
from general_statistics import mess_count_func, ind_mess_stats
from robot import CleaningRobot


#Define our main function to run the simulation

def coordinated_control_sim(timesteps, seed, mess_frequency, mess_count, num_robots, num_drones, gen_vid = True):
    """
    Runs our simulation 

    timesteps: The amount of timesteps we want in the simulation 
    seed: What seed we set for reproducability 
    mess_frequency: How often messes happen 
    mess_count: The amount of messes that are made in each run
    num_robots: The number of cleaning robots we want in the simulation 
    num_drones: The number of surveillance drones we want in the simulation
    gen_vid: Determines if we want to generate a video
    """

    #Set the seed
    rng = np.random.default_rng(seed=seed)

    #Generate the mall with the robots and drones
    mall, messes, cleaning_robots, surv_drones = build_mall_wing_left(num_robots, num_drones, rng=rng)
    print(f"Mall generated successfully! Mall dimensions: {mall.shape}")
    #print("Mall dimensions:", mall.shape)

    #Setting up the simulation 
    open_spots = np.argwhere((mall == 0)) #Finding the spots in the mess where the robots can move into
    messes_made = 0 #Keeping track of how many messes are made 
    spotted_messes = [] #Keeping track of the messes spotted
    seen_cells = set() #Keeping track of the messeses that the servalence drones have covered 
    unseen_cells = set(map(tuple, open_spots)) #Keeping track of the messeses that the servalence drones have not covered 
    robot_targets = {} #Keeping track of the robot targets 
    drone_targets = {} #Keeping track of the drone targets
    the_frames = [] #Keeping track of the frames
    count_dict = {} #Setting up a dictionary for how many messes are on the board at a time
    act_mess = pd.DataFrame(columns=["ID", "row", "col", "Start_Time", "Time_In_Mall", "End_Time", "Agent"])
    inact_mess = pd.DataFrame(columns=["ID", "row", "col", "Start_Time", "Time_In_Mall", "End_Time", "Agent"])

    #Run the simulations 
    for i in tqdm(range(timesteps), desc = "Running Simulation"): 

        #Find open spots that robots can move into
        #open_spots = np.argwhere((mall == 0))

        #Let cleaning robots choose an action
        for cleaning_robot in cleaning_robots:
            #if i % 2 == 0:
                #cleaning_robot.steps(open_spots,messes,rng,spotted_messes)
            cleaning_robot.coord_control_steps(open_spots, messes, rng, spotted_messes, robot_targets)

        #Let surveillance drones choose an action
        for surv_drone in surv_drones:
            #surv_drone.steps(open_spots,rng,messes,spotted_messes)
            surv_drone.coord_control_steps(open_spots, rng, messes, spotted_messes, seen_cells, unseen_cells, drone_targets, 3)

        #If we are under the specified amount of messes we want to make, then keep making them 
        if messes_made < mess_count: 
            mall, messes, new_mess = random_mess_generator(mall, messes, i, mess_frequency, rng)
            if new_mess: #Add another mess if 
                messes_made = messes_made + 1

        count_dict = mess_count_func(i, messes, 1, count_dict)
        act_mess, inact_mess = ind_mess_stats(i, messes, 1, act_mess, inact_mess)

        #the_frames.append([i, messes.copy(), cleaning_robots.copy(), surv_drones.copy()])
        #Save copies of the robot agents for this frame
        if gen_vid:
            the_frames.append([i, messes.copy(), spotted_messes.copy(), copy.deepcopy(cleaning_robots), copy.deepcopy(surv_drones)])

    #Processing and exporting results
    #if gen_vid:
    #    print("Generating and exporting simulation video")
    #    save_simulation_video(mall, the_frames, "coordinated_control_simulation.mp4", 20, 1) #Save the simulation video 
    print("Concatinating dataframes")
    mess_stats = pd.concat([act_mess, inact_mess], ignore_index=True) 
    mess_stats["Policy"] = "Coordinated_Control" #Specifies what simulation we are running 
    #mess_stats.to_csv("simple_control_individual_mess_data.csv", index=False)
    tot_mess_stats = pd.DataFrame(list(count_dict.items()), columns=["Time", "Number_Of_Messes"])
    tot_mess_stats["Policy"] = "Coordinated_Control"
    #tot_mess_stats.to_csv("simple_control_total_mess_data.csv", index=False)

    #Return the dataframes so we can process them dirrectly in the main function
    return mess_stats, tot_mess_stats, the_frames, mall
    
if __name__ == "__main__":
    mess_stats, tot_mess_stats, the_frames, mall = coordinated_control_sim(timesteps, seed, mess_frequency, mess_count, num_robots, num_drones)