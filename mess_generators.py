"""
This scripts defines all mess generators. 

Last modified on October 26th, 2026 by M. H. Kent

#SOME THINGS TO CONCIDER FOR FUTURE MESS GENERATORS
I will need to concider the following
1) Do I want more then one mess in each cell? 
2) Do I want messes to be veried in sevarity? 

Thoughts: Have messess be generated in randomness by location and sevarity. If a cell already has a mess in it and another one forms, then we can add to the sevarity in the cell. 
"""

#Import needed libraries
import numpy as np 

#Build the random mess generator function
def random_mess_generator(mall, messes, time_step, frequency, rng):
    """
    Generates a mess at a given frequency and return the updated np matricies
    This function also returns wether a new mess was made as a boolian 

    mall: The np array that represents the mall itself without messes or agents
    messes: The np array that represents wether a mess is in a spot 
    timestep: speficies the time step we are on 
    frequency: The frequency in timesteps that we will genetate a mess in
    rng: Sets the seed for the random number generator, this will be defined in main
    """
    
    #If the specified amount of time steps have passes, plot a mess
    if time_step % frequency == 0:

        #Find an open spot
        open_spots = np.argwhere((mall == 0) & (messes == 0))

        #If we have no open spots, we do not imput a mess 
        if open_spots.shape[0] < 1:
            return mall, messes, False 
        
        #Select a random one
        random_index = rng.integers(0, len(open_spots))
        y, x = open_spots[random_index]

        #Add it to the messes
        messes[y, x] = 1

        #Return what is needed 
        return mall, messes, True

    else:
        return mall, messes, False

#Set so functions can be accessable
if __name__ == "__main__":
    mall, messes, new_mess = random_mess_generator(mall, messes, time_step, frequency, rng)
 
            
            

            

        

        
        

