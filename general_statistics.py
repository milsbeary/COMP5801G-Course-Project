"""
Functions for general statistics computed in our simulation 

Functions include 
1) Average amount of messes in the simulation 
2) Average amount of time a mess stays in the mall (response time)
3) Individual mess statistics such as location and amount of time on the board

Note: We will also be looking at what agents clean the mess

#An Idea, statistics baised learning for pathfinding and search algrithms? 

Last modified on November 26th by M. H. Kent 
"""

#Import needed libraries
import numpy as np 
import pandas as pd 

def mess_count_func(timestep, mess_mat, mess_ID, prev_dic):
    """
    Computes the amount of messess in the simulation at each time step 
    returns a dictionary with the time step and the amount of messes

    timestep: An index signifying what timestep we are on 
    mess_mat: The matrix of messes at each timestep 
    mess_ID: The identifier for the mess in the matrix
    prev_dic: The dictionary that we are adding this to. Use an empty dictionary initially
    """
    #Compute the number of messess and add to the he dictionary 
    mat_count = np.count_nonzero(mess_mat == mess_ID)
    prev_dic[timestep] = mat_count
    #Return a mf 
    return prev_dic

def index_adder(df, ind_colname, start_ind):
    """
    Adds a column of sequential integer IDs to a DataFrame.
    Returns:
        df: DataFrame with the new ID column.
        next_start: Next available integer ID.

    df: The DataFrame to add IDs to.
    ind_colname: Name of the new ID column.
    start_ind: Starting ID (integer).
    """
    df = df.reset_index(drop=True)
    df_colamount = df.shape[0] #Number of rows
    next_start = start_ind + df_colamount #Calculate the next available index
    df[ind_colname] = np.arange(start_ind, next_start) #Generate sequential integer IDs
    return df

def avg_mess_age_func(timestep, active_df, avg_age_dict):
    """
    Computes the average age of active messes at a given timestep.

    timestep: Current simulation timestep
    active_df: DataFrame containing active messes
    avg_age_dict: Dictionary storing average mess age over time
    """

    #Check if there are active messes
    if active_df.empty:
        avg_age_dict[timestep] = 0.0
    else:
        #Compute the average age of active messes
        avg_age_dict[timestep] = active_df["Time_In_Mall"].mean()
    return avg_age_dict

def mess_cleanup_stats(mess_stats, policy_col="Policy"):
    """
    Computes summary statistics for each control policy
    Returns a DataFrame containing summary statistics for each policy

    mess_stats: DataFrame containing individual mess statistics
    policy_col: Column identifying the control policy
    """
    results = []

    #Iterate through each control policy
    for policy, group in mess_stats.groupby(policy_col):

        #Separate cleaned and uncleaned messes
        cleaned_messes = group[group["End_Time"].notna()]
        uncleaned_messes = group[group["End_Time"].isna()]

        #Compute the number of messes
        total_messes = len(group)
        num_cleaned = len(cleaned_messes)
        num_uncleaned = len(uncleaned_messes)

        #Compute the average time on the board
        avg_cleanup_time = cleaned_messes["Time_In_Mall"].mean()
        avg_uncleaned_age = uncleaned_messes["Time_In_Mall"].mean()

        #Compute the cleanup percentage
        cleanup_percentage = (100 * num_cleaned / total_messes if total_messes > 0 else np.nan)

        #Store the results for the current policy
        results.append({policy_col: policy, "Total_Messes": total_messes, "Messes_Cleaned": num_cleaned, "Messes_Uncleaned": num_uncleaned, "Average_Cleanup_Time": avg_cleanup_time, "Average_Uncleaned_Age": avg_uncleaned_age, "Cleanup_Percentage": cleanup_percentage})

    #Convert the results into a DataFrame and return it 
    summary_df = pd.DataFrame(results)
    return summary_df

def ind_mess_stats(timestep, mess_mat, mess_ID, active_df, inactive_df):
    """
    Keeps track of the amount of time a mess has been in the mall
    Returns a dataframe of the active messess and a dataframe of the inactive messess

    timestep: An index signifying what timestep we are on 
    mess_mat: The matrix of messes at each timestep 
    mess_ID: The identifier for the mess in the matrix
    active_df: The pandas dataframe of active messess
    inactive_df: The pandas dataframe of inactive messess
    """
    
    #Get current mess locations
    cur_locations = np.argwhere(mess_mat == mess_ID)
    curr_ind_df = pd.DataFrame(cur_locations, columns=["row", "col"])

    #Figure out what messess are active, inactive, and new 
    still_active = pd.merge(active_df, curr_ind_df, on=["row", "col"], how="inner")
    form_active = pd.merge(active_df, curr_ind_df, on=["row", "col"], how="left", indicator=True)
    form_active = form_active[form_active["_merge"] == "left_only"].drop(columns=["_merge"])
    new_messes = pd.merge(curr_ind_df, active_df[["row", "col"]], on=["row", "col"], how="left", indicator=True)
    new_messes = new_messes[new_messes["_merge"] == "left_only"].drop(columns=["_merge"])

    #Add the information to the correct dataframes if there are messes to add
    
    #Add needed to the current messes 
    if still_active.shape[0] != 0:
        still_active["Time_In_Mall"] += 1

    #Send the old messes home
    if form_active.shape[0] != 0:
        form_active["Time_In_Mall"] += 1
        form_active["End_Time"] = timestep
        inactive_df = pd.concat([inactive_df, form_active], ignore_index=True) if any(not df.empty for df in [active_df, new_messes]) else pd.DataFrame() #We do not add if emppty dataframe 
    
    #Adding the new messes to the active dataframe 
    if new_messes.shape[0] != 0: 
        #Adding the correct variables to the new messes dataframe 
        new_messes["Start_Time"] = timestep
        new_messes["Time_In_Mall"] = 0
        new_messes["End_Time"] = np.nan  
        new_messes["Agent"] = np.nan
        #Computing where to start the next index
        if still_active.shape[0] == 0 and form_active.shape[0] == 0:
            curr_ind = 0
        elif still_active.shape[0] != 0:
            curr_ind = (still_active["ID"].max()) + 1
        elif still_active.shape[0] == 0 and form_active.shape[0] != 0:
            curr_ind = (form_active["ID"].max()) + 1
        else:
            raise ValueError(f"Something is going on, check ind_mess_stats function on timestep: {timestep}")
        #Finally, add the index
        new_messes = index_adder(new_messes, "ID", curr_ind)
        #active_df = pd.concat([active_df, new_messes], ignore_index=True) if any(not df.empty for df in [active_df, new_messes]) else pd.DataFrame()

    #Reconstruct
    active_df = pd.concat([still_active, new_messes], ignore_index=True)
    
    #Returning the information of messes 
    return active_df, inactive_df

def add_simulation_parameters(df, timesteps, seed, mess_frequency, mess_count, num_robots, num_drones):
    """
    Adds simulation parameters to a dataframe

    Each row is assigned the parameters used to generate
    the simulation results
    """
    df["Timesteps"] = timesteps
    df["Seed"] = seed
    df["Mess_Frequency"] = mess_frequency
    df["Mess_Count"] = mess_count
    df["Num_Robots"] = num_robots
    df["Num_Drones"] = num_drones
    return df


#Run the script
if __name__ == "__main__":
    new_dic = mess_count_func(timestep, mess_mat, mess_ID, prev_dic)
    active_mess, inactive_mess = ind_mess_stats(timestep, mess_mat, mess_ID, active_df, inactive_df)
    df = add_simulation_parameters(df, timesteps, seed, mess_frequency, mess_count, num_robots, num_drones)
    mess_stats = mess_cleanup_stats(mess_stats, policy_col="Policy")
    

    