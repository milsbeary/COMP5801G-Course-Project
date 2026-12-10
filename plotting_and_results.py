"""
Defines all needed functions for generating our plots and final results 

Last modified on Nov 28th by M. H. Kent
"""

#Import needed libraries 
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

def plot_mess_count(df, legend_col, out_dir=None, filename="mess_count_comparison.png"):
    """
    Plots the number of messes on the board over time for each one of our groups

    df: DataFrame containing the simulation results
    legend_col: Column used to group and label the lines
    out_dir: Directory to save the figure (optional)
    filename: Name of the exported figure
    """

    #Initialize the figure
    fig, ax = plt.subplots(figsize=(10, 6))
    #Iterate through each unique value in the legend column
    for label, group in df.groupby(legend_col):
        #Sort the data by timestep
        group = group.sort_values("Time")
        #Plot the data
        ax.plot(group["Time"], group["Number_Of_Messes"], label=str(label))

    #Define the labels and title
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Number of Messes")
    ax.set_title("Number of Messes on the Board vs. Timestep")

    #Generate the legend and grid
    ax.legend(title=legend_col)
    ax.grid(alpha=0.3)
    fig.tight_layout() #Make the format tigght

    #Export the figure if an output directory is provided
    if out_dir is not None:
        fig.savefig(out_dir / filename, dpi=300, bbox_inches="tight")
    #plt.show() #Show the figure
    #plt.close(fig) #Close the figure 

    return fig, ax

def plot_mess_count_trials(df, legend_col, out_dir=None, filename="mess_count_comparison.png"):
    """
    Plots the average number of messes on the board over time for each group across multiple trials
    The shaded region represents the minimum and maximum values observed across trials

    df: DataFrame containing the simulation results
    legend_col: Column used to group and label the lines
    out_dir: Directory to save the figure (optional)
    filename: Name of the exported figure
    """
    #Initialize the figure
    fig, ax = plt.subplots(figsize=(10, 6))
    #Iterate through each unique value in the legend column
    for label, group in df.groupby(legend_col):
        #Compute statistics across trials for each timestep
        stats = (group.groupby("Time")["Number_Of_Messes"].agg(["mean", "min", "max"]).reset_index().sort_values("Time"))
        
        #Plot the average
        line, = ax.plot(stats["Time"], stats["mean"], label=str(label))
        #Plot the range around the average
        ax.fill_between(stats["Time"], stats["min"], stats["max"], color=line.get_color(), alpha=0.2)

    #Define the labels and title
    ax.set_xlabel("Timestep")
    ax.set_ylabel("Number of Messes")
    ax.set_title("Average Number of Messes on the Board vs. Timestep")

    #Generate the legend and grid
    ax.legend(title=legend_col)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    #Export the figure if an output directory is provided
    if out_dir is not None:
        fig.savefig(Path(out_dir) / filename, dpi=300, bbox_inches="tight")

    #plt.show()
    #plt.close(fig)
    return fig, ax


def combine_dataframes(results_dir, filename):
    """
    Goes through each folder that we need to extract tables from and concatinates those tables

    results_dir: The path to the set of folders we want to itterate through 
    filename: The name of the file in each folder that we want to extract and combine with the others 
    """
    dataframes = []
    #Itterate through each 
    for file in Path(results_dir).rglob(filename):
        #Skip Python cache folders
        if "__pycache__" in file.parts:
            continue
        #Load and append dataframe
        dataframes.append(pd.read_csv(file))
    #Combine all dataframes and return 
    return pd.concat(dataframes, ignore_index=True)


def compute_summary_statistics(df, group_cols):
    """
    Computes summary statistics across simulation trials
    Returns a dataframe containing summary statistics for each performance metric within each group

    df: Combined dataframe containing all simulation trials
    group_cols: Columns used to group the simulation results
    """

    #Define the statistics to summarize
    stat_cols = ["Total_Messes", "Messes_Cleaned", "Messes_Uncleaned", "Average_Cleanup_Time", "Average_Uncleaned_Age", "Cleanup_Percentage"]

    #Iterate through each group
    results = []
    for group_name, group in df.groupby(group_cols):

        #Ensure group name is a tuple
        if not isinstance(group_name, tuple):
            group_name = (group_name,)

        #Iterate through each performance statistic
        for stat in stat_cols:

            #Remove missing values
            values = group[stat].dropna()

            #Compute summary statistics and append the results 
            result = {**dict(zip(group_cols, group_name)), "Statistic": stat, "Total_Trials": len(group), "Valid_Trials": len(values), "Mean": values.mean(), "Std": values.std(), "SEM": values.sem(), "Min": values.min(), "Q1": values.quantile(0.25), "Median": values.median(), "Q3": values.quantile(0.75), "Max": values.max(), "IQR": (values.quantile(0.75) - values.quantile(0.25))}
            results.append(result)

    #Convert the results into a dataframe and return 
    return pd.DataFrame(results)


def plot_summary_boxplots(summary_df, legend_col, out_dir=None):
    """
    Generates a box plot for each performance statistic comparing the different groups
    Note that we use the grouped statitics and computed five number summary instead of building it from scratch from all of the figures. This is to make figure generation faster. We are also more concerned about grouped preformaces instead of individual outliers 

    summary_df: DataFrame containing computed summary statistics
    legend_col: Column identifying the groups being compared
    out_dir: Directory to export figures 
    """
    figures = {}

    #Iterate through each performance statistic
    for stat, group in summary_df.groupby("Statistic"):

        #Initialize the figure
        fig, ax = plt.subplots(figsize=(10, 6))

        #Iterate through each policy
        box_stats = []
        for _, row in group.iterrows():

            #Skip groups with no valid observations
            if row["Valid_Trials"] == 0:
                continue

            #Define the box plot statistics
            box_stats.append({"label": str(row[legend_col]), "whislo": row["Min"], "q1": row["Q1"], "med": row["Median"], "q3": row["Q3"], "whishi": row["Max"], "mean": row["Mean"], "fliers": []})

        #Generate the box plots
        boxes = ax.bxp(box_stats, showmeans=True, showfliers=False, patch_artist=True)

        #Assign a different colour to each box
        colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]

        for i, box in enumerate(boxes["boxes"]):
            box.set_facecolor(colours[i % len(colours)])
            box.set_alpha(0.4)

        #Define labels and title
        stat_name = stat.replace("_", " ")
        ax.set_xlabel(legend_col)
        ax.set_ylabel(stat_name)
        ax.set_title(f"Comparison of {stat_name} by {legend_col}")

        #Generate grid
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()

        #Export figure
        if out_dir is not None:
            fig.savefig(Path(out_dir) / f"{stat}_boxplot.png", dpi=300, bbox_inches="tight")

        #Store figure
        figures[stat] = (fig, ax)

    return figures