"""
#This script builds the enviornment for a mall wing with the entrence being on the left side of the enviornemnt

#Last modified on November 26th, 2026 by M. H. Kent

"""

#Import needed libraries
import numpy as np 
import matplotlib.pyplot as plt

#Import the required functions from other scripts
from robot import CleaningRobot, SurveillanceDrone
from mappo_robot import CleaningRobot as MAPPOCleaningRobot
from mappo_robot import SurveillanceDrone as MAPPOSurveillanceDrone


#Define needed functions

def mall_base(height, width):
    """
    Build the base arrays of our mall
    Returns those arrays

    height: The amount of cells on the y cordinate access our mall has
    width: The amount of cells on the x cordinate access our mall has
    """
    #Define needed arrays

    #Defines if the space is open or of a mall occupies it 
    walls = np.zeros((height, width), dtype=np.int32) #This matrix is labled as walls but contains all objects in the walls as well
    messes = np.zeros((height, width), dtype=np.int32)
    
    #Will hold the locations of our agents
    #cleaning_robots = np.zeros((height, width), dtype=np.int32)
    #surv_drones = np.zeros((height, width), dtype=np.int32)
    #Create the cleaning robots
    #cleaning_robots = [CleaningRobot(35,20),CleaningRobot(35,21),CleaningRobot(35,22)]
    #Create the surveillance drones
    #surv_drones = [SurveillanceDrone(25,25)]
    return walls, messes#, cleaning_robots, surv_drones 

def store_wall_build(wall_mat, center_width, center_height, width, height, entrence):
    """
    Builds the outer walls of a store in the mall grid world
    #NOTE THAT WIDTH AND HEIGHT NEED TO BE ODD. 
    #IF AN EVEN NUMBER IS IMPUTED, WE EXPAND TO THE NEAREST LARGER ODD NUMBER
    #The entrence is currently set to be three cells wide

    #Store walls are inputed as "1"

    wall_mat: The matrix that contains the walls
    width: the width of the store in the mall on the x axis
    height: the height of the store in the mall on the y axis
    center_with: The x cordinate axis center point of the store in the mall 
    center_height: The y cordinate axis center point of the store in the mall
    entrence: What side of the store we want the entrence on, the entrence is 2 cells
              Possible elements for this are "Left, Right, Top, Bottom" 
    """
    #Make sure the store is not really small 
    if width < 5 or height < 5:
        raise ValueError("Select bigger height or width, hight and width must be more then or equal to 5 cells")

    #Make sure entrance direction is valid
    entrence = entrence.capitalize()
    if entrence not in ["Left", "Right", "Top", "Bottom"]:
        raise ValueError("Entrance must be Left, Right, Top, or Bottom")
    
    #Make sure numbers for height and width are odd
    if width % 2 == 0: 
        width = width + 1
    if height % 2 == 0: 
        height = height +1 

    #Computing the indices that need to become walls
    wall_indicies = []
    center_left = center_width - width // 2 #// rounds down to the nearest intiger, its the floor operator
    center_right = center_width + width // 2
    center_top = center_height - height // 2
    center_bottom = center_height + height // 2

    #Make sure store fits within the mall
    rows, cols = wall_mat.shape
    if (center_left < 0 or center_right >= cols or
        center_top < 0 or center_bottom >= rows):
        raise ValueError("Store extends outside the mall grid")

    #Build top and bottom walls
    for x in range(center_left, center_right + 1):
        wall_indicies.append((center_top, x))
        wall_indicies.append((center_bottom, x))

    #Build left and right walls
    for y in range(center_top, center_bottom + 1):
        wall_indicies.append((y, center_left))
        wall_indicies.append((y, center_right))

    #Removing the indices for the door based on the entrance
    if entrence == "Left":
        door_indicies = [(center_height - 1, center_left), (center_height, center_left), (center_height + 1, center_left)]

    elif entrence == "Right":
        door_indicies = [(center_height - 1, center_right), (center_height, center_right), (center_height + 1, center_right)]

    elif entrence == "Top":
        door_indicies = [(center_top, center_width - 1), (center_top, center_width), (center_top, center_width + 1)]

    elif entrence == "Bottom":
        door_indicies = [(center_bottom, center_width - 1), (center_bottom, center_width), (center_bottom, center_width + 1)]

    #Add walls to wall matrix
    for y, x in wall_indicies:
        wall_mat[y, x] = 1

    #Ensure entrance cells are open
    for y, x in door_indicies:
        wall_mat[y, x] = 0

    return wall_mat

def stand_build(wall_mat, center_width, center_height, width, height):
    """
    Builds a stand as a continuous object in the mall
    #NOTE THAT WIDTH AND HEIGHT NEED TO BE ODD. 
    #IF AN EVEN NUMBER IS IMPUTED, WE EXPAND TO THE NEAREST LARGER ODD NUMBER

    #Stands are labled as "2"
    
    wall_mat: The matrix that contains the walls
    width: the width of the stand in the mall
    height: the height of the stand in the mall by location
    center_with: The x cordinate axis center point of the store in the mall 
    center_height: The y cordinate axis center point of the store in the mall
    """
    #Make sure the store is not really small 
    if width < 3 or height < 3:
        raise ValueError("Select bigger height or width, height and width must be more then or equal to 3 cells")
    
    #Make sure numbers for height and width are odd
    if width % 2 == 0: 
        width = width + 1
    if height % 2 == 0: 
        height = height +1 

    #Computing the indices that need to become walls
    wall_indicies = []
    center_left = center_width - width // 2 #// rounds down to the nearest intiger, its the floor operator
    center_right = center_width + width // 2
    center_top = center_height - height // 2
    center_bottom = center_height + height // 2

    #Make sure stand fits within the mall
    rows, cols = wall_mat.shape
    if (center_left < 0 or center_right >= cols or
        center_top < 0 or center_bottom >= rows):
        raise ValueError("Stand extends outside the mall grid")

    #Build top and bottom walls
    for x in range(center_left, center_right + 1):
        for y in range(center_top, center_bottom + 1):
            wall_indicies.append((y, x))

    #Add walls to wall matrix
    for y, x in wall_indicies:
        wall_mat[y, x] = 2

    return wall_mat

def plot_mall_mat(mall_mat):
    """
    Plots the current mall matrix and returns an image of it

    mall_mat: the np matrix of the mall layer we want to view
    """
    plt.imshow(mall_mat, cmap="Greys", interpolation="nearest")
    plt.grid()
    plt.show()

def generate_agents(walls, num_robots, num_drones, rng=None, use_mappo=False):
    """
    Randomly generates cleaning robots and surveillance drones.
    Returns a list of cleaning robots and surveillance drones.

    walls: Matrix containing the mall layout
    num_robots: Number of cleaning robots
    num_drones: Number of surveillance drones
    rng: NumPy random number generator
    """

    #Initialize random number generator if not provided
    if rng is None:
        rng = np.random.default_rng()

    #Ensure the number of agents is not negative 
    if num_robots < 0 or num_drones < 0:
        raise ValueError("The number of agents cannot be negative.")

    #Find all accessible locations in the mall
    valid_locations = np.argwhere(walls == 0)

    #Calculate the total number of agents and make sure their are not too many
    num_agents = num_robots + num_drones
    if num_agents > len(valid_locations):
        raise ValueError("Not enough available cells for all agents.")

    #Randomly select unique starting locations
    indices = rng.choice(len(valid_locations), size=num_agents, replace=False)
    locations = valid_locations[indices]

    if use_mappo:
        cleaning_robot_class = MAPPOCleaningRobot
        surv_drone_class = MAPPOSurveillanceDrone
    else:
        cleaning_robot_class = CleaningRobot
        surv_drone_class = SurveillanceDrone

    #Generate cleaning robots and surveillence drones 
    cleaning_robots = [cleaning_robot_class(int(row), int(col)) for row, col in locations[:num_robots]]
    surv_drones = [surv_drone_class(int(row), int(col)) for row, col in locations[num_robots:]]

    #Return the cleaning robots and drones
    return cleaning_robots, surv_drones

def build_mall_wing_left(num_robots=3, num_drones=1, rng=None, use_mappo=False):
    """
    Build the left wing of the mall

    num_robots: The number of robots we want on the board
    num_drones: The number of survalence drones we want on the board
    rng: The random number generation 
    """

    #Build the empty mall 
    height, width = 51, 50
    #walls, messes, cleaning_robots, surv_drones = mall_base(height, width)
    walls, messes = mall_base(height, width)

    #Build some stores on the top and bottom of the enviornment
    for i in range(4):
        width_ind = 5 + i*10
        walls = store_wall_build(walls, width_ind, 5, 11, 11, "Bottom")
        walls = store_wall_build(walls, width_ind, height - 6, 11, 11, "Top")

    #Build some stores on the right wall
    for i in range(3):
        height_ind = 15 + i*10
        walls = store_wall_build(walls, width - 6, height_ind, 11, 11, "left")

    #Filling in non accessable spaces with walls so messess and other things do not get generated there
    for i in range(40, width):
        for j in range(40, height):
            walls[j,i] = 1
        for k in range(0, 11):
             walls[k,i] = 1

    #Adding some stands
    for i in range(3):
        width_index = 10 + 10*i
        walls = stand_build(walls, width_index, 20, 4, 3)
        walls = stand_build(walls, width_index, 30, 4, 3)

    #Building the final wall and the entrence to the corador 
    for i in range(10, 21):
        walls[i, 0] = 1
    for i in range(30, 40):
        walls[i, 0] = 1

    #Randomly generate agents after constructing the mall
    cleaning_robots, surv_drones = generate_agents(walls, num_robots, num_drones, rng=rng, use_mappo=use_mappo)
    
    #Returning the mall left wing enviornment
    return walls, messes, cleaning_robots, surv_drones


#Run the script
if __name__ == "__main__":
    walls, messes, cleaning_robots, surv_drones = build_mall_wing_left(num_robots, num_drones, rng)
    plot_mall_mat(walls)

