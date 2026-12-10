"""
The main script that runs all simulations and generates figures
This script puts all results into a folder that is labled by the seeds, mess counts, ect 

Last modified on November 27th, 2026 by M. H. Kent

SOME THINGS TO CONCIDER
When I start establishing paths and drawing from different folders, I need to use relitive paths with pathlib 
I will need to make sure I can use git and have everything be transferable onto whatever computer I need it to be transerable to
"""

#Import needed libraries
from pathlib import Path
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import argparse
from tqdm import tqdm
import copy

#Import functions from scripts I have built
from mall_wing_left import build_mall_wing_left
from mess_generators import random_mess_generator
from mall_renderer import save_simulation_video
from general_statistics import mess_count_func, ind_mess_stats, mess_cleanup_stats, add_simulation_parameters
from robot import CleaningRobot
from plotting_and_results import plot_mess_count

#Import our simulations
from simple_control_simulation import simple_control_sim
from random_action_simuation import random_action_sim
from coordinated_control_simuation import coordinated_control_sim
from mappo_best_simulation import mappo_best_sim
from mappo_total_simulation import mappo_total_sim

def main(timesteps, seed, mess_frequency, mess_count, num_robots, num_drones, gen_vid = True):
    """
    Define the main function that executes the simulations
    The export is simulation videos and the results we need

    """
    #Set up all needed path shit
    base_dir = Path(__file__).resolve().parent #Find the directory containing main.py
    folder_name = f"{timesteps}_{seed}_{mess_frequency}_{mess_count}_{num_robots}_{num_drones}" #Name the folder
    output_dir = base_dir / folder_name
    output_dir.mkdir(parents=True, exist_ok=True)

    
    #Running the coordinated control simulation
    print("RUNNING THE COORDINATED CONTROL SIMULATION")
    coord_mess_stats, coord_tot_mess_stats, coord_tot_frames, mall = coordinated_control_sim(timesteps, seed, mess_frequency, mess_count, num_robots, num_drones, gen_vid = True)
    if gen_vid:
        print("Generating and exporting simulation video")
        save_simulation_video(mall, coord_tot_frames, output_dir, "coordinated_control_simulation.mp4", 20, 1) #Save the simulation video 
    #print("Exporting tables and figures")
    #coord_mess_stats.to_csv(output_dir / "coordinated_control_individual_mess_data.csv", index=False)
    #coord_tot_mess_stats.to_csv(output_dir / "coordinated_control_total_mess_data.csv", index=False)
    
    #Running the simple control simulation
    print("RUNNING THE SIMPLE CONTROL SIMULATION")
    simp_mess_stats, simp_tot_mess_stats, simp_tot_frames, mall = simple_control_sim(timesteps, seed, mess_frequency, mess_count, num_robots, num_drones, gen_vid = True)
    if gen_vid:
        print("Generating and exporting simulation video")
        save_simulation_video(mall, simp_tot_frames, output_dir, "simple_control_simulation.mp4", 20, 1) #Save the simulation video 
    #print("Exporting tables and figures")
    #simp_mess_stats.to_csv(output_dir / "simple_control_individual_mess_data.csv", index=False)
    #simp_tot_mess_stats.to_csv(output_dir / "simple_control_total_mess_data.csv", index=False)

    #Running random action simulation 
    print("RUNNING THE RANDOM ACTION SIMULATION")
    rand_mess_stats, rand_tot_mess_stats, rand_tot_frames, mall = random_action_sim(timesteps, seed, mess_frequency, mess_count, num_robots, num_drones, gen_vid = True)
    if gen_vid:
        print("Generating and exporting simulation video")
        save_simulation_video(mall, rand_tot_frames, output_dir, "random_action_simulation.mp4", 20, 1) #Save the simulation video 
    #print("Exporting tables and figures")
    #rand_mess_stats.to_csv(output_dir / "random_action_individual_mess_data.csv", index=False)
    #rand_tot_mess_stats.to_csv(output_dir / "ramdom_action_total_mess_data.csv", index=False)

    #Running best mappo simulation 
    print("RUNNING THE BEST MAPPO SIMULATION")
    best_mess_stats, best_tot_mess_stats, best_tot_frames, mall = mappo_best_sim(timesteps, seed, mess_frequency, mess_count, num_robots, num_drones, gen_vid = True)
    if gen_vid:
        print("Generating and exporting simulation video")
        save_simulation_video(mall, best_tot_frames, output_dir, "mappo_best_simulation.mp4", 20, 1) #Save the simulation video 
    #print("Exporting tables and figures")
    #best_mess_stats.to_csv(output_dir / "best_mappo_individual_mess_data.csv", index=False)
    #best_tot_mess_stats.to_csv(output_dir / "best_mappo_total_mess_data.csv", index=False)

    print("RUNNING THE TOTAL MAPPO SIMULATION")
    total_mess_stats, total_tot_mess_stats, total_tot_frames, mall = mappo_total_sim(timesteps, seed, mess_frequency, mess_count, num_robots, num_drones, gen_vid = True, )
    if gen_vid:
        print("Generating and exporting simulation video")
        save_simulation_video(mall, total_tot_frames, output_dir, "mappo_total_simulation.mp4", 20, 1) #Save the simulation video 
    #print("Exporting tables and figures")
    #best_mess_stats.to_csv(output_dir / "best_mappo_individual_mess_data.csv", index=False)
    #best_tot_mess_stats.to_csv(output_dir / "best_mappo_total_mess_data.csv", index=False)


    print("Processing and exporting compiled trial results")
    combined_mess_stats = pd.concat([rand_mess_stats, simp_mess_stats, coord_mess_stats, best_mess_stats, total_mess_stats], ignore_index = True)
    
    general_mess_stats = mess_cleanup_stats(combined_mess_stats, "Policy")
    general_mess_stats = add_simulation_parameters(general_mess_stats, timesteps, seed, mess_frequency, mess_count, num_robots, num_drones)
    general_mess_stats.to_csv(output_dir / "general_total_mess_data.csv", index=False)
    
    combined_mess_stats = add_simulation_parameters(combined_mess_stats, timesteps, seed, mess_frequency, mess_count, num_robots, num_drones)
    combined_mess_stats.to_csv(output_dir / "combined_mess_data.csv", index=False)
    
    #combined_tot_mess_stats = pd.concat([rand_tot_mess_stats, simp_tot_mess_stats, coord_tot_mess_stats, best_tot_mess_stats, total_mess_stats], ignore_index = True)
    combined_tot_mess_stats = pd.concat([rand_tot_mess_stats, simp_tot_mess_stats, coord_tot_mess_stats, best_tot_mess_stats, total_tot_mess_stats], ignore_index=True)
    combined_tot_mess_stats = add_simulation_parameters(combined_tot_mess_stats, timesteps, seed, mess_frequency, mess_count, num_robots, num_drones)
    combined_tot_mess_stats.to_csv(output_dir / "combined_total_mess_data.csv", index=False)

    print("Building Plots")
    plot_mess_count(combined_tot_mess_stats, "Policy", output_dir, filename="mess_count_comparison.png")

if __name__ == "__main__":

    #Set up our inputs such that they can be run through the comand line or another script
    parser = argparse.ArgumentParser(description="Multi-Agent Mall Cleaning Simulation")

    #Amount of timesteps we want to run for 
    parser.add_argument("--timesteps", type=int, default=1000, help="Number of simulation timesteps")

    #The seed we want to set for reproducability
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    #The amount of timesteps that we want to go by between each mess
    parser.add_argument("--mess-frequency", type=int, default=10, help="The amount of timesteps between each mess")

    #The amount of messes we want to be made durring each simula
    parser.add_argument("--mess-count", type=int, default=np.inf, help="The amount messes made in each simulation run")

    #The amount of cleaning robots we want in the simulation
    parser.add_argument("--robot-count", type=int, default=3, help="The number of cleaning robots in the simulation")

    #The amount of messes we want to be made durring each simulation
    parser.add_argument("--drone-count", type=int, default=3, help="The number of surveillance drones in the simulation")

    #Specify if we want to generate a video
    parser.add_argument("--gen-video", type=int, default=True, help="Specifies if we want to generate videos of each simulation")

    #Initiallize
    args = parser.parse_args()

    #Call main and start running the simulation
    main(timesteps=args.timesteps, seed=args.seed, mess_frequency=args.mess_frequency, mess_count=args.mess_count, num_robots=args.robot_count, num_drones=args.drone_count, gen_vid=args.gen_video)
