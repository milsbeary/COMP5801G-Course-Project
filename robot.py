
"""
#Define the shared robot class
#last modified by christer henrysson 11/25/2026
#Last modified by on November 27th, 2026 by M. H. Kent
"""

#Import needed libraries
from collections import deque
import numpy as np 

#Import needed functions 
from pathfinding import bfs

class Robot:
    #List the action ids shared by all robots
    ACTIONS = (0, 1, 2, 3, 4)
    #Match each action id to a row and column move
    MOVES = (
        (0, 0),   #wait
        (-1, 0),  #up
        (1, 0),   #down
        (0, -1),  #left
        (0, 1),   #right
    )

    #Keep one id count for every robot
    next_id = 0

    def __init__(self, row, col):
        #Give each robot a new id
        self.robot_id = Robot.next_id
        Robot.next_id += 1
        self.row = row
        self.col = col

    def move(self, row_move, col_move, open_spots):
        #Find the robots next position
        new_row = self.row + row_move
        new_col = self.col + col_move
        #Move only when the next spot is open
        if any((new_row, new_col) == tuple(spot) for spot in open_spots):
            self.row = new_row
            self.col = new_col

    def action(self, action, open_spots):
        #Reject actions that are not shared robot actions
        if action not in self.ACTIONS:
            raise ValueError(f"Invalid robot action: {action}")

        #Use the action id to find the move
        row_move, col_move = self.MOVES[action]
        self.move(row_move, col_move, open_spots)

    def steps(self, open_spots, rng):
        #Choose one action for this step
        action = int(rng.choice(self.ACTIONS))
        self.action(action, open_spots)

    def get_cordinates(self):
        return [self.row, self.col]


#Define the robot that can clean messes
class CleaningRobot(Robot):
    #Add the clean action to the shared actions
    CLEAN = 5
    ACTIONS = Robot.ACTIONS + (CLEAN,)

    def action(self, action, open_spots, messes):
        #Clean the current spot when the clean action is chosen
        if action == self.CLEAN:
            if messes[self.row, self.col] > 0:
                messes[self.row, self.col] = 0
            
            #Remove the mess from the shared spotted messes list
            coordinates = (self.row, self.col)
            if coordinates in self.spotted_messes:
                self.spotted_messes.remove(coordinates)
            
            return

        #Use the shared action for movement
        super().action(action, open_spots)

    def steps(self, open_spots, messes, rng, spotted_messes):
        #Keep the shared list available for the cleaning policy
        self.spotted_messes = spotted_messes

        #Choose one action for this step
        action = int(rng.choice(self.ACTIONS))
        self.action(action, open_spots, messes)

    
    def simp_control_steps(self, open_spots, messes, rng, spotted_messes):
        """
        Defines a simple control policy 
        All cleaning robots find the mess that is closest to them. Once they have reached that mess, they will clean it
        We itterate through the first mess in the list
        """
        #Keep a reference to the shared spotted messes list
        self.spotted_messes = spotted_messes
        
        #Clean if currently located on a mess, even if its not spotted yet
        if messes[self.row, self.col] > 0:
            self.action(self.CLEAN, open_spots, messes) #The action already removes the spotted mess 
            #self.spotted_messes.remove((self.row, self.col)) #Remove from the spotted messes
            return

        #If no messes, stay put
        elif len(spotted_messes) == 0:
            self.action(0, open_spots, messes)
            return 

        #If there are spotted messes
        else:
            #Itterate through each mess to find the shortest distance
            min_pathlen = np.inf
            path_use = None 
            for mess_in_q in spotted_messes:
                path_in_q = bfs(open_spots, (self.row, self.col), mess_in_q) #Find the path 
                if path_in_q is None: #Have this just in case we return nothing 
                    continue
                cur_path_len = len(path_in_q) #Compute the len
                if cur_path_len - 1 < min_pathlen: #We use the length - 1 because the bfs algorithm includes the current action 
                    min_pathlen = cur_path_len - 1
                    path_use = path_in_q

            #Stay if for whatever stupid reason we can not find a usable action
            if path_use is None or len(path_use) < 2:
                self.action(0, open_spots, messes)
                return 

            #Compute the action we to take to get into ths new spot
            next_row, next_col = path_use[1]
            movement = (next_row - self.row, next_col - self.col)
            action = self.MOVES.index(movement)

            #Select the action 
            self.action(action, open_spots, messes)
            return 

    def coord_control_steps(self, open_spots, messes, rng, spotted_messes, robot_targets):
        """
        Defines an optimal control policy 

        Each cleaning robot selects the closest reachable, unreserved mess using BFS
        Robots reevaluate their target each time they act and may switch targets if a closer unreserved mess becomes available
        Robots do not pursue messes reserved by other robots
        """
        #Release the robot's previous target
        robot_targets.pop(self.robot_id, None)
        
        #Keep a reference to the shared spotted messes list
        self.spotted_messes = spotted_messes

        #Remove reservations for messes that no longer exist
        for robot_id, target in list(robot_targets.items()):
            if target not in spotted_messes:
                del robot_targets[robot_id]

        #Get the messes reserved by other robots
        reserved_messes = set(robot_targets.values())
        
        #Clean if currently located on a mess, even if its not spotted yet
        if messes[self.row, self.col] > 0:
            coordinates = (self.row, self.col)
            self.action(self.CLEAN, open_spots, messes) #The action already removes the spotted mess 
            #self.spotted_messes.remove((self.row, self.col)) #Remove from the spotted messes
            #Remove any reservation associated with the cleaned mess
            for robot_id, target in list(robot_targets.items()):
                if target == coordinates:
                    del robot_targets[robot_id] 
            return

        #If no messes, stay put
        elif len(spotted_messes) == 0:
            self.action(0, open_spots, messes)
            return 

        #If there are spotted messes
        else:
            #Itterate through each mess to find the shortest distance
            min_pathlen = np.inf
            path_use = None 
            for mess_in_q in spotted_messes:
                #Skip messes reserved by other robots
                if mess_in_q in reserved_messes:
                    continue
                path_in_q = bfs(open_spots, (self.row, self.col), mess_in_q) #Find the path 
                if path_in_q is None: #Have this just in case we return nothing 
                    continue
                cur_path_len = len(path_in_q) #Compute the len
                if cur_path_len - 1 < min_pathlen: #We use the length - 1 because the bfs algorithm includes the current action 
                    min_pathlen = cur_path_len - 1
                    path_use = path_in_q

            #Stay if for whatever stupid reason we can not find a usable action
            if path_use is None or len(path_use) < 2:
                self.action(0, open_spots, messes)
                return 

            #Reserve the mess
            robot_targets[self.robot_id] = path_use[-1]
            
            #Compute the action we to take to get into ths new spot
            next_row, next_col = path_use[1]
            movement = (next_row - self.row, next_col - self.col)
            action = self.MOVES.index(movement)

            #Select the action 
            self.action(action, open_spots, messes)
            return 
                

#Define the drone that uses shared robot actions
class SurveillanceDrone(Robot):
    ACTIONS = Robot.ACTIONS
    SPOTTING_RADIUS = 3

    def steps(self, open_spots, rng, messes, spotted_messes):
        #Record messes within the drone's spotting radius
        for row in range(max(0, self.row - self.SPOTTING_RADIUS), min(messes.shape[0], self.row + self.SPOTTING_RADIUS + 1)):
            for col in range(max(0, self.col - self.SPOTTING_RADIUS), min(messes.shape[1], self.col + self.SPOTTING_RADIUS + 1)):
                distance_squared = (row - self.row) ** 2 + (col - self.col) ** 2
                if distance_squared <= self.SPOTTING_RADIUS ** 2 and messes[row, col] > 0:
                    coordinates = (row, col)
                    if coordinates not in spotted_messes:
                        spotted_messes.append(coordinates)

        #Choose one random action for this step
        super().steps(open_spots, rng)

    def simp_control_steps(self, open_spots, rng, messes, spotted_messes, seen_cells, unseen_cells):
        """
        Defines a simple control policy 
        This policy searches for every cell that has not been flown over and flies over them. 
        Once every cell has been flown over, then we reset the que 
        
        seen_cells: Cells that have been covered by a servalence drone
        unseen_cells: Cells that have not been covered by a servalence drone
        """
        #If all cells have been seen, we reset the unseen cells 
        if not unseen_cells:
            unseen_cells.update(map(tuple, open_spots))
            seen_cells.clear()
        
        #Record messes within the drone's spotting radius and add unseen cells to the seen cells
        for row in range(max(0, self.row - self.SPOTTING_RADIUS), min(messes.shape[0], self.row + self.SPOTTING_RADIUS + 1)):
            for col in range(max(0, self.col - self.SPOTTING_RADIUS), min(messes.shape[1], self.col + self.SPOTTING_RADIUS + 1)):

                #Adding the messes that are within the spotted distances
                distance_squared = (row - self.row) ** 2 + (col - self.col) ** 2
                if distance_squared <= self.SPOTTING_RADIUS ** 2:
                    coordinates = (row, col)
                    #Adding the cordinates 
                    if (row, col) in unseen_cells:
                        seen_cells.add(coordinates)
                        unseen_cells.discard(coordinates)
                    if messes[row, col] > 0:
                        if coordinates not in spotted_messes:
                            spotted_messes.append(coordinates)
                            
        #Itterate through each mess to find the shortest distance
        min_pathlen = np.inf
        path_use = None 
        for uns_in_q in sorted(unseen_cells):
            path_in_q = bfs(open_spots, (self.row, self.col), uns_in_q) #Find the path 
            if path_in_q is None: #Have this just in case we return nothing 
                continue
            cur_path_len = len(path_in_q) #Compute the len
            if cur_path_len - 1 < min_pathlen: #We use the length - 1 because the bfs algorithm includes the current action 
                min_pathlen = cur_path_len - 1
                path_use = path_in_q

        #Stay if for whatever stupid reason we can not find a usable action
        if path_use is None or len(path_use) < 2:
            self.action(0, open_spots)
            return 

        #Compute the action we to take to get into ths new spot
        next_row, next_col = path_use[1]
        movement = (next_row - self.row, next_col - self.col)
        action = self.MOVES.index(movement)

        #Select the action 
        self.action(action, open_spots)
        
        return 

    def coord_control_steps(self, open_spots, rng, messes, spotted_messes, seen_cells, unseen_cells, drone_targets, penalty_weight=2.0):
        """
        Defines a coordinated control policy

        Drones select unseen cells by minimizing travel distance and a target separation penalty
        Drones reevaluate their targets each time they act

        drone_targets: Where the drones are computed to go 
        penalty_weight: The penalty for drones moving close together
        """
        #Release the drone's previous target
        drone_targets.pop(self.robot_id, None)
        
        #If all cells have been seen, we reset the unseen cells 
        #If all cells have been seen, reset the coverage
        if not unseen_cells:
            unseen_cells.update(map(tuple, open_spots))
            seen_cells.clear()
            drone_targets.clear()

        #Record messes within the drone's spotting radius and add unseen cells to the seen cells
        for row in range(max(0, self.row - self.SPOTTING_RADIUS), min(messes.shape[0], self.row + self.SPOTTING_RADIUS + 1)):
            for col in range(max(0, self.col - self.SPOTTING_RADIUS), min(messes.shape[1], self.col + self.SPOTTING_RADIUS + 1)):

                #Adding the messes that are within the spotted distances
                distance_squared = (row - self.row) ** 2 + (col - self.col) ** 2
                if distance_squared <= self.SPOTTING_RADIUS ** 2:
                    coordinates = (row, col)
                    #Adding the cordinates 
                    if (row, col) in unseen_cells:
                        seen_cells.add(coordinates)
                        unseen_cells.discard(coordinates)  
                    if messes[row, col] > 0:
                        if coordinates not in spotted_messes:
                            spotted_messes.append(coordinates)

        #Remove reservations for cells that have been seen
        for drone_id, target in list(drone_targets.items()):
            if target not in unseen_cells:
                del drone_targets[drone_id]
        
        #Get targets reserved by other drones
        reserved_targets = set(drone_targets.values())
        separation_radius = 2 * self.SPOTTING_RADIUS #Define the seperation between the targets 
                            
        #Itterate through each mess to find the shortest distance
        min_cost = np.inf
        path_use = None
        for uns_in_q in sorted(unseen_cells):
            #Skip targets reserved by other drones
            if uns_in_q in reserved_targets:
                continue
            path_in_q = bfs(open_spots, (self.row, self.col), uns_in_q) #Find the path 
            if path_in_q is None: #Have this just in case we return nothing 
                continue
            cur_path_len = len(path_in_q)-1 #Compute the len
            
            #Compute the penalty for proximity to other targets
            penalty = 0
            for target in reserved_targets:
                distance = np.hypot(uns_in_q[0] - target[0], uns_in_q[1] - target[1])
                penalty += max(0, separation_radius - distance)

            #Compute the total cost and update the minimum cost
            cur_cost = cur_path_len + penalty_weight * penalty
            if cur_cost < min_cost:
                min_cost = cur_cost
                path_use = path_in_q

        #Stay if for whatever stupid reason we can not find a usable action
        if path_use is None or len(path_use) < 2:
            self.action(0, open_spots)
            return 

        #Reserve the selected target
        drone_targets[self.robot_id] = path_use[-1]
        
        #Compute the action we to take to get into ths new spot
        next_row, next_col = path_use[1]
        movement = (next_row - self.row, next_col - self.col)
        action = self.MOVES.index(movement)

        #Select the action 
        self.action(action, open_spots)
        
        return 

