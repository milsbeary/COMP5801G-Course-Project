"""
The script that generates all final results 
We go through each folder and combine all of the dataframes and make the tables and figures that are needed
It is assumed that we have the same number of everything exept seeds 

Last modified on November 28th by M. H. Kent
"""

#Import needed libraries 
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

#Import all needed functions from our scripts
from plotting_and_results import combine_dataframes, plot_mess_count_trials, plot_summary_boxplots, compute_summary_statistics

def generate_all_results():
    """
    Generates all of the nessisary tables and results for all simulations ran
    """
    #Set up all needed path shit
    base_dir = Path(__file__).resolve().parent
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = base_dir / f"results_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    #Upload all of the relivant dataframes and export a copy 
    general_total_cmb = combine_dataframes(base_dir, "general_total_mess_data.csv")
    general_total_cmb.to_csv(out_dir / "general_total_cmb.csv", index=False)
    combined_mess_cmb = combine_dataframes(base_dir, "combined_mess_data.csv")
    combined_mess_cmb.to_csv(out_dir / "combined_mess_cmb.csv", index=False)
    combined_total_cmb = combine_dataframes(base_dir, "combined_total_mess_data.csv")
    combined_total_cmb.to_csv(out_dir / "combined_total_cmb.csv", index=False)

    #Start generating plots and tables, and exporting  
    plot_mess_count_trials(combined_total_cmb, "Policy", out_dir, "mess_count_comparison_trials.png")
    combined_mess_statistics = compute_summary_statistics(general_total_cmb, ["Policy"])
    combined_mess_statistics.to_csv(out_dir / "summary_statistics.csv", index=False)
    boxplots = plot_summary_boxplots(combined_mess_statistics, "Policy", out_dir)


if __name__ == "__main__":
    generate_all_results()